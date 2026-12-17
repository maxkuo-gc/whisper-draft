"""Transcribe with and without a draft model and compare text and time, one window at a time."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from whisper_draft.audio import WINDOW_FRAMES, cut_windows, log_mel, read_audio
from whisper_draft.model import Draft
from whisper_draft.teacher import MAX_NEW_TOKENS, Teacher
from whisper_draft.whisper import Cache


@dataclass
class Result:
    tokens: list[list[int]]  # one list per window
    rounds: int
    seconds: float

    @property
    def tokens_per_round(self) -> float:
        return (sum(map(len, self.tokens)) + len(self.tokens)) / max(1, self.rounds)


@torch.inference_mode()
def decode_window(
    teacher: Teacher, audio: torch.Tensor, prompt: Sequence[int], draft: Draft | None = None, guesses: int = 0
) -> tuple[list[int], int]:
    """Greedy decoding without timestamps.

    Returns:
        The tokens, and how many times the decoder ran.
    """
    decoder, eot, words = teacher.decoder, teacher.ids.eot, teacher.decoder.embedding
    cache = decoder.new_cache(audio, len(prompt) + MAX_NEW_TOKENS + guesses + 1)
    seen = draft.encode_audio(audio) if draft else []
    layers = draft.config.decoder_layers if draft else ()
    written: list[int] = []
    unread, guessed, at, rounds = list(prompt), list[int](), 0, 0
    while len(written) < MAX_NEW_TOKENS:
        fed = unread + guessed
        choices, states = _read(teacher, fed, cache, at, layers)
        rounds += 1
        choices = choices[len(unread) - 1 :]  # what Whisper picks after `unread`, after guess 1, ...
        agreed = 0
        while agreed < len(guessed) and guessed[agreed] == choices[agreed]:
            agreed += 1
        new = choices[: agreed + 1]  # the guesses Whisper agrees with, and one token of its own
        if eot in new:
            return (written + new[: new.index(eot)])[:MAX_NEW_TOKENS], rounds
        written += new
        position = len(unread) - 1 + agreed
        at += position + 1  # wrong guesses stay in the cache after this point and are written over
        unread = new[-1:]
        if draft:
            token = torch.tensor(unread, device=words.device)
            guessed = draft.guess(states[position][None], token, guesses, seen, words)[0].tolist()
    return written[:MAX_NEW_TOKENS], rounds


def _read(
    teacher: Teacher, tokens: list[int], cache: Cache, at: int, layers: tuple[int, ...]
) -> tuple[list[int], torch.Tensor]:
    """Read tokens at once. Returns Whisper's choice after each one, and (tokens, layers, width) states."""
    device, n = teacher.device, len(tokens)
    slots = torch.arange(at + n, device=device)
    mask = slots[None] <= slots[at:, None]
    positions = slots[at:].clamp(max=teacher.decoder.context - 1)[None]
    last, middle = teacher.decoder.forward(
        torch.tensor([tokens], device=device), positions, cache, at, mask[None, None], layers
    )
    logits = teacher.decoder.logits(last[0]) + teacher.rules.suppress
    if at == 0:
        logits[-1, list(teacher.ids.begin_suppress)] = -math.inf  # a window does not begin with a blank
    return logits.argmax(-1).tolist(), torch.stack([last[0], *(x[0] for x in middle)], dim=1)


def compare(teacher: Teacher, draft: Draft, path: Path, guesses: int) -> tuple[Result, Result]:
    """Decode a file in fixed 30-second windows, first without and then with the draft model."""
    mel = log_mel(read_audio(path), teacher.filters, teacher.device)
    frames = mel.shape[1] - WINDOW_FRAMES
    starts = list(range(0, max(1, frames), WINDOW_FRAMES))
    mels = cut_windows(mel, starts, [min(WINDOW_FRAMES, max(1, frames - start)) for start in starts])
    with torch.inference_mode():
        audio = [teacher.encode(one[None]) for one in mels]
    prompt = [*teacher.ids.start, teacher.ids.no_timestamps]
    decode_window(teacher, audio[0], prompt, draft, guesses)  # warm up
    results = []
    for helper in (None, draft):
        begin = time.perf_counter()
        out = [decode_window(teacher, one, prompt, helper, guesses if helper else 0) for one in audio]
        results.append(Result([t for t, _ in out], sum(r for _, r in out), time.perf_counter() - begin))
    return results[0], results[1]
