"""Let Whisper transcribe long recordings and keep what the draft model has to learn from.

Two passes. `label` transcribes window by window, with the previous text as the prompt, and writes the tokens.
`features` reads the same tokens again in one step and stores the states the draft model will see.
"""

from __future__ import annotations

import glob
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from whisper_draft.audio import WINDOW_FRAMES, Recording, cut_windows, log_mel
from whisper_draft.errors import InputError
from whisper_draft.model import public_name
from whisper_draft.whisper import Choice, Decoder, Ids, Rules

MAX_NEW_TOKENS = 224
STUCK_TOKENS = 20  # this many text tokens that only repeat a group of 1 to 4 tokens count as a loop
LONGEST_GROUP = 4
MAX_REPEATS = 4
NO_SPEECH = 0.6
LOW_LOGPROB = -1.0

Log = Callable[[str], None]


@dataclass
class Window:
    """One 30-second window: start and length in frames of 10 ms, what went in and what came out."""

    start: int
    frames: int
    prompt: list[int]
    tokens: list[int]


@dataclass
class _Running:
    recording: Recording
    mel: torch.Tensor
    frames: int
    seek: int = 0
    context: list[int] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)


@dataclass
class _Decoded:
    tokens: list[int]
    mean_logprob: float
    no_speech: float


def is_stuck(tokens: Sequence[int], eot: int) -> bool:
    text = [token for token in tokens if token < eot][-STUCK_TOKENS:]
    return len(text) == STUCK_TOKENS and any(
        all(text[i] == text[i - size] for i in range(size, STUCK_TOKENS))
        for size in range(1, LONGEST_GROUP + 1)
    )


def next_repeat(tokens: Sequence[int], eot: int) -> int | None:
    """The token that would make a group of 1 to 4 tokens appear a fifth time in a row."""
    text = [token for token in tokens if token < eot]
    for size in range(1, LONGEST_GROUP + 1):
        tail = text[-MAX_REPEATS * size :]
        if len(tail) == MAX_REPEATS * size and all(tail[i] == tail[i - size] for i in range(size, len(tail))):
            return tail[-size]
    return None


class Teacher:
    """A Whisper checkpoint that transcribes and shows its states. It is never trained."""

    def __init__(
        self, name: str, model: Any, ids: Ids, filters: Any, to_text: Callable[[list[int]], str]
    ) -> None:
        self.name, self.model, self.ids, self.filters, self.to_text = name, model, ids, filters, to_text
        self.decoder = Decoder(model)
        self.device: torch.device = self.decoder.embedding.device
        self.dtype: torch.dtype = self.decoder.embedding.dtype
        self.rules = Rules(ids, self.decoder.embedding.shape[0], self.device)

    @classmethod
    def load(cls, name: str, language: str, device: str) -> Teacher:
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        model = WhisperForConditionalGeneration.from_pretrained(name, dtype=dtype).to(device).eval()
        model.requires_grad_(False)
        processor = WhisperProcessor.from_pretrained(name)

        def to_text(tokens: list[int]) -> str:
            return str(processor.tokenizer.decode(tokens, skip_special_tokens=True))

        return cls(name, model, Ids.of(model, language), processor.feature_extractor.mel_filters, to_text)

    def encode(self, mels: torch.Tensor) -> torch.Tensor:
        """Encode window by window: a batch is not faster and needs more memory."""
        encoder = self.model.model.encoder
        return torch.cat([encoder(mel[None].to(self.device, self.dtype)).last_hidden_state for mel in mels])

    @torch.inference_mode()
    def decode(
        self, audio: torch.Tensor, prompts: Sequence[Sequence[int]], avoid_repeats: bool = False
    ) -> list[_Decoded]:
        """Decode one window per row. Shorter prompts are padded on the left and the padding is masked."""
        ids, rows, longest = self.ids, len(prompts), max(map(len, prompts))
        pads = torch.tensor([longest - len(prompt) for prompt in prompts], device=self.device)
        limits = [min(MAX_NEW_TOKENS, self.decoder.context - len(prompt) + 1) for prompt in prompts]
        room = longest + max(limits)
        real = torch.arange(room, device=self.device)[None] >= pads[:, None]
        square = torch.ones(longest, longest, dtype=torch.bool, device=self.device)
        # A padded slot sees itself, so that no row is masked completely, which would give NaN.
        mask = square.tril()[None, None] & (real[:, None, None, :longest] | square.triu().tril()[None, None])
        padded = [[ids.eot] * (longest - len(prompt)) + list(prompt) for prompt in prompts]
        positions = (torch.arange(longest, device=self.device)[None] - pads[:, None]).clamp(min=0)
        cache = self.decoder.new_cache(audio, room)
        states, _ = self.decoder.forward(torch.tensor(padded, device=self.device), positions, cache, 0, mask)
        # The prompt ends with start of transcript, language and task; the first of them predicts "no speech".
        logits = self.decoder.logits(states[:, [longest - len(ids.start), longest - 1]])
        silence = logits[:, 0].softmax(-1)[:, ids.no_speech].tolist()
        choice = self.rules.choose(logits[:, 1], None)
        tokens: list[list[int]] = [[] for _ in prompts]
        totals = [0.0] * rows
        running, at = set(range(rows)), longest
        while True:
            self._collect(choice, tokens, totals, running, limits)
            if not running or at >= room:
                break
            here = (at - pads)[:, None].clamp(max=self.decoder.context - 1)
            states, _ = self.decoder.forward(
                choice.token[:, None], here, cache, at, real[:, None, None, : at + 1]
            )
            forbidden = next_repeat(tokens[0], ids.eot) if avoid_repeats else None
            choice = self.rules.choose(self.decoder.logits(states)[:, 0], choice, forbidden)
            at += 1
        return [
            _Decoded(row, total / (len(row) + 1), quiet)
            for row, total, quiet in zip(tokens, totals, silence, strict=True)
        ]

    def _collect(
        self,
        choice: Choice,
        tokens: list[list[int]],
        totals: list[float],
        running: set[int],
        limits: Sequence[int],
    ) -> None:
        values, sums = choice.token.tolist(), choice.total.tolist()
        for row in list(running):
            totals[row] = sums[row]
            if values[row] != self.ids.eot:
                tokens[row].append(values[row])
            done = values[row] == self.ids.eot or len(tokens[row]) >= limits[row]
            if done or is_stuck(tokens[row], self.ids.eot):
                running.discard(row)

    def label(self, recordings: Sequence[Recording], out: Path, rows: int = 8, log: Log = print) -> None:
        """Transcribe each recording from start to end and write one JSON file per recording.

        `rows` recordings run side by side. Recordings that already have a file are skipped.
        """
        claim(out, self.name)
        waiting = [recording for recording in recordings if not self._is_labelled(out, recording)]
        log(f"{len(waiting)} of {len(recordings)} recordings to transcribe")
        running: list[_Running] = []
        seconds, begin = 0.0, time.monotonic()
        while waiting or running:
            while waiting and len(running) < rows:
                running.append(self._open(waiting.pop(0)))
            self._step(running)
            for item in [item for item in running if item.seek >= item.frames]:
                running.remove(item)
                _write_label(out, item)
                seconds += item.frames / 100
                speed = seconds / (time.monotonic() - begin)
                log(f"{item.recording.name}: {len(item.windows)} windows, {speed:.0f}x real time so far")

    def _is_labelled(self, out: Path, recording: Recording) -> bool:
        path = label_path(out, recording)
        if not path.exists():
            return False
        known, windows = read_label(path)
        if known.files != recording.files:
            raise InputError(
                f"{path} was made from {known.files[0]} and not from {recording.files[0]}; "
                "rename one of the audio folders or use another --out"
            )
        if windows and tuple(windows[0].prompt[-len(self.ids.start) :]) != self.ids.start:
            raise InputError(f"{path} was made with another --language; delete it or use another --out")
        return True

    def _open(self, recording: Recording) -> _Running:
        mel = log_mel(recording.read(), self.filters, self.device).half().cpu()
        return _Running(recording, mel, mel.shape[1] - WINDOW_FRAMES)

    def _step(self, running: list[_Running]) -> None:
        """Decode the next window of every running recording."""
        limit = self.decoder.context // 2 - 1
        sizes = [min(WINDOW_FRAMES, item.frames - item.seek) for item in running]
        mels = [cut_windows(item.mel, [item.seek], [n])[0] for item, n in zip(running, sizes, strict=True)]
        prompts = [
            ([self.ids.previous, *item.context[-limit:]] if item.context else []) + list(self.ids.start)
            for item in running
        ]
        with torch.inference_mode():
            audio = self.encode(torch.stack(mels))
        decoded = self.decode(audio, prompts)
        for row, (item, size) in enumerate(zip(running, sizes, strict=True)):
            result, prompt = decoded[row], prompts[row]
            if is_stuck(result.tokens, self.ids.eot):
                # A loop feeds itself through the prompt: decode again without the previous text.
                item.context.clear()
                prompt = list(self.ids.start)
                result = self.decode(audio[row : row + 1], [prompt], avoid_repeats=True)[0]
            item.windows.append(Window(item.seek, size, prompt, result.tokens))
            self._advance(item, size, result)

    def _advance(self, item: _Running, size: int, result: _Decoded) -> None:
        """Find where the next window starts and which text it gets as its prompt, as openai-whisper does."""
        if result.no_speech > NO_SPEECH and result.mean_logprob <= LOW_LOGPROB:
            item.seek += size
            return
        tokens, begin = result.tokens, self.ids.timestamps
        stamps = [token >= begin for token in tokens]
        ends_open = stamps[-2:] == [False, True]
        cuts = [i + 1 for i in range(len(tokens) - 1) if stamps[i] and stamps[i + 1]]
        if not cuts or ends_open:
            cuts.append(len(tokens))
            item.seek += size
        else:
            item.seek += (tokens[cuts[-1] - 1] - begin) * 2
        last = 0
        for cut in cuts:
            part = tokens[last:cut]
            empty = len(part) > 1 and part[0] == part[-1]
            if not empty and self.to_text([token for token in part if token < self.ids.eot]).strip():
                item.context.extend(part)
            last = cut

    @torch.inference_mode()
    def features(
        self, labels: Path, out: Path, layers: tuple[int, ...], rows: int = 4, log: Log = print
    ) -> None:
        """Store, for each window, the encoder output and the decoder states at every token Whisper wrote."""
        claim(labels, self.name)
        claim(out, self.name)
        count, begin = 0, time.monotonic()
        for path in sorted(labels.glob("*.json")):
            recording, windows = read_label(path)
            done, version = done_path(out, recording.name), hashlib.sha256(path.read_bytes()).hexdigest()
            if done.exists() and done.read_text() == version:
                continue
            done.unlink(missing_ok=True)
            for old in out.glob(f"{glob.escape(recording.name)}__{'[0-9]' * 5}.safetensors"):
                old.unlink()  # from an interrupted run or from an older label
            mel = log_mel(recording.read(), self.filters, self.device).half().cpu()
            useful = [(index, window) for index, window in enumerate(windows) if window.tokens]
            for first in range(0, len(useful), rows):
                part = useful[first : first + rows]
                mels = cut_windows(mel, [w.start for _, w in part], [w.frames for _, w in part])
                self._store(mels, part, layers, out, recording)
                count += len(part)
            done.write_text(version)
            log(f"{recording.name}: {count} windows in {time.monotonic() - begin:.0f} s")

    def _store(
        self,
        mels: torch.Tensor,
        part: Sequence[tuple[int, Window]],
        layers: tuple[int, ...],
        out: Path,
        recording: Recording,
    ) -> None:
        audio = self.encode(mels)
        texts = [[*window.prompt, *window.tokens] for _, window in part]
        longest = max(map(len, texts))
        tokens = torch.tensor([[*t, *[self.ids.eot] * (longest - len(t))] for t in texts], device=self.device)
        positions = torch.arange(longest, device=self.device).clamp(max=self.decoder.context - 1)
        mask = torch.ones(longest, longest, dtype=torch.bool, device=self.device).tril()[None, None]
        cache = self.decoder.new_cache(audio, longest)
        last, middle = self.decoder.forward(
            tokens, positions[None].expand(len(part), -1), cache, 0, mask, layers
        )
        states = torch.stack([last, *middle], dim=2)
        for row, (index, window) in enumerate(part):
            # The state at the last prompt token chose the first written token, and so on.
            span = slice(len(window.prompt) - 1, len(window.prompt) + len(window.tokens))
            save_file(
                {
                    "audio": audio[row].half().cpu().contiguous(),
                    "states": states[row, span].half().cpu().contiguous(),
                    "tokens": torch.tensor([*window.tokens, self.ids.eot]),
                },
                out / f"{recording.name}__{index:05d}.safetensors",
                metadata={"corpus": recording.corpus, "recording": recording.name},
            )


def claim(folder: Path, model: str) -> None:
    """Note which model the files of a folder belong to, and refuse to mix two models."""
    folder.mkdir(parents=True, exist_ok=True)
    note, name = folder / "made-with.txt", public_name(model)
    if not note.exists():
        note.write_text(name + "\n")
    elif (known := note.read_text().strip()) != name:
        raise InputError(
            f"{folder} was made with {known} and not with {name}; use another folder, "
            f"or delete {note} if the two are the same model"
        )


def done_path(features: Path, recording: str) -> Path:
    """Written when all windows of a recording are stored. It holds the hash of the label they came from."""
    return features / f"{recording}.done"


def label_path(folder: Path, recording: Recording) -> Path:
    return folder / f"{recording.name}.json"


def _write_label(out: Path, item: _Running) -> None:
    content = {"recording": asdict(item.recording), "windows": [asdict(window) for window in item.windows]}
    partial = label_path(out, item.recording).with_suffix(".partial")
    partial.write_text(json.dumps(content, ensure_ascii=False))
    partial.replace(label_path(out, item.recording))


def read_label(path: Path) -> tuple[Recording, list[Window]]:
    content = json.loads(path.read_text())
    recording = content["recording"]
    recording["files"] = tuple(recording["files"])
    return Recording(**recording), [Window(**window) for window in content["windows"]]


def middle_layers(decoder_layers: int, count: int = 3) -> tuple[int, ...]:
    """Spread `count` layers over the decoder: 8, 16 and 24 of 32. Counting starts at 0, so 7, 15 and 23."""
    step = decoder_layers // (count + 1)
    return tuple(step * (i + 1) - 1 for i in range(count)) if step else ()
