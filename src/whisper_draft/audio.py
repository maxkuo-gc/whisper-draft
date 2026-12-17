"""Read recordings, join short clips into long ones, and compute the log-mel spectrogram Whisper expects."""

from __future__ import annotations

import itertools
import os
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from whisper_draft.errors import InputError

SAMPLE_RATE = 16_000
HOP = 160
WINDOW_FRAMES = 3000  # 30 seconds
SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}
CLIP_SECONDS = 30.0  # files shorter than this are clips, which --join puts together

Samples = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Recording:
    """One long recording: a file, or several clips played one after the other.

    Args:
        name: Unique and usable as a file name.
        corpus: The first folder below the audio root. Held-out recordings are chosen per corpus.
        files: Read in this order.
        gap: Seconds of silence after each clip.
    """

    name: str
    corpus: str
    files: tuple[str, ...]
    gap: float = 0.0

    def read(self) -> Samples:
        parts = [read_audio(Path(file)) for file in self.files]
        if len(parts) == 1:
            return parts[0]
        silence = np.zeros(round(self.gap * SAMPLE_RATE), np.float32)
        return np.concatenate([piece for part in parts for piece in (part, silence)])


def read_audio(path: Path) -> Samples:
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    mono: Samples = samples.mean(axis=1)
    return mono if rate == SAMPLE_RATE else np.asarray(soxr.resample(mono, rate, SAMPLE_RATE), np.float32)


def find_recordings(root: Path, join_minutes: float = 0.0, gap: float = 0.3) -> list[Recording]:
    """List every audio file below root. Hidden files are ignored and unreadable ones skipped with a warning.

    Args:
        join_minutes: Join the clips of each folder, in name order, into recordings of about this length.
            A draft model for long recordings should see windows full of speech, which short clips never give.
    """
    root = root.absolute()  # the paths end up in the labels, which may be read from another folder
    # Path.rglob does not enter linked folders, and corpora are often linked instead of copied.
    walk = os.walk(root, followlinks=True)
    found: list[Recording] = []
    clips: dict[Path, list[tuple[Path, float]]] = {}
    for path in sorted(Path(folder, name) for folder, _, names in walk for name in names):
        if path.suffix.lower() not in SUFFIXES or path.name.startswith("."):
            continue
        try:
            seconds = sf.info(path).duration
        except sf.LibsndfileError:
            warnings.warn(f"skipped, not readable as audio: {path}", stacklevel=2)
            continue
        if join_minutes and seconds < CLIP_SECONDS:
            clips.setdefault(path.parent, []).append((path, seconds + gap))
        else:
            found.append(Recording(_name(root, path), _corpus(root, path), (str(path),)))
    for folder, paths in clips.items():
        for index, group in enumerate(_pack(paths, join_minutes * 60)):
            name = f"{_name(root, folder)}__joined_{index:04d}"
            found.append(Recording(name, _corpus(root, paths[0][0]), tuple(map(str, group)), gap))
    found.sort(key=lambda recording: recording.name)
    for one, two in itertools.pairwise(found):
        if one.name == two.name:
            raise InputError(f"{one.files[0]} and {two.files[0]} would both be called {one.name}; rename one")
    return found


def _pack(paths: Iterable[tuple[Path, float]], limit: float) -> list[list[Path]]:
    """Fill groups up to the limit. A short rest joins the group before it."""
    groups: list[list[Path]] = [[]]
    filled = 0.0
    for path, seconds in paths:
        if groups[-1] and filled + seconds > limit:
            groups.append([])
            filled = 0.0
        groups[-1].append(path)
        filled += seconds
    if len(groups) > 1 and filled < limit / 2:
        rest = groups.pop()
        groups[-1] += rest
    return groups


def _corpus(root: Path, path: Path) -> str:
    parts = path.relative_to(root).parts
    return parts[0] if len(parts) > 1 else "audio"


def _name(root: Path, path: Path) -> str:
    return "__".join(path.relative_to(root).parts) or "audio"


def log_mel(samples: Samples, filters: npt.NDArray[np.float64], device: torch.device) -> torch.Tensor:
    """Compute the same log-mel as openai-whisper: over the whole recording, with 30 seconds of silence added.

    The short-time Fourier transform runs in pieces, so a recording of several hours fits on a small GPU.

    Returns:
        (mel bins, frames), on the given device.
    """
    size = (filters.shape[0] - 1) * 2
    padded = torch.from_numpy(np.concatenate([samples, np.zeros(WINDOW_FRAMES * HOP, np.float32)]))
    padded = F.pad(padded[None], (size // 2, size // 2), mode="reflect")[0]
    window = torch.hann_window(size, device=device)
    bank = torch.from_numpy(filters.T).float().to(device)
    frames = (len(padded) - size) // HOP
    pieces = []
    for start in range(0, frames, 2 * WINDOW_FRAMES):
        stop = min(frames, start + 2 * WINDOW_FRAMES)
        part = padded[start * HOP : (stop - 1) * HOP + size].to(device)
        spectrum = torch.stft(part, size, HOP, window=window, center=False, return_complex=True)
        pieces.append((bank @ spectrum.abs() ** 2).clamp(min=1e-10).log10())
    mel = torch.cat(pieces, dim=1)
    return (torch.maximum(mel, mel.max() - 8) + 4) / 4


def cut_windows(mel: torch.Tensor, starts: Sequence[int], sizes: Sequence[int]) -> torch.Tensor:
    """Stack 30-second windows; a shorter window is filled up with zeros, as openai-whisper does."""
    return torch.stack(
        [F.pad(mel[:, a : a + n], (0, WINDOW_FRAMES - n)) for a, n in zip(starts, sizes, strict=True)]
    )
