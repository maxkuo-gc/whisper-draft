"""Read recordings, join short clips into long ones, and compute the log-mel spectrogram Whisper expects."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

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
    """List every audio file below root.

    Args:
        join_minutes: Join the clips of each folder, in name order, into recordings of about this length.
            A draft model for long recordings should see windows full of speech, which short clips never give.
    """
    # Path.rglob does not enter linked folders, and corpora are often linked instead of copied.
    walk = os.walk(root, followlinks=True)
    files = sorted(Path(folder, name) for folder, _, names in walk for name in names)
    files = [path for path in files if path.suffix.lower() in SUFFIXES]
    found: list[Recording] = []
    clips: dict[Path, list[Path]] = {}
    for path in files:
        if join_minutes and sf.info(path).duration < CLIP_SECONDS:
            clips.setdefault(path.parent, []).append(path)
        else:
            found.append(Recording(_name(root, path.with_suffix("")), _corpus(root, path), (str(path),)))
    for folder, paths in clips.items():
        for index, group in enumerate(_pack(paths, join_minutes * 60, gap)):
            name = f"{_name(root, folder)}__joined_{index:04d}"
            found.append(Recording(name, _corpus(root, paths[0]), tuple(map(str, group)), gap))
    return sorted(found, key=lambda recording: recording.name)


def _pack(paths: Iterable[Path], limit: float, gap: float) -> list[list[Path]]:
    groups: list[list[Path]] = [[]]
    seconds = 0.0
    for path in paths:
        duration = sf.info(path).duration + gap
        if groups[-1] and seconds + duration > limit:
            groups.append([])
            seconds = 0.0
        groups[-1].append(path)
        seconds += duration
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
