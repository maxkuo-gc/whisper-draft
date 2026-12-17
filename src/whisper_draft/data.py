"""Batches for the draft model from the files `whisper-draft features` wrote."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from whisper_draft.teacher import done_path

IGNORE = -100
HELD_OUT_WINDOWS = 40


@dataclass
class Batch:
    audio: torch.Tensor  # (batch, audio positions, width)
    states: torch.Tensor  # (batch, positions, 1 + middle layers, width)
    previous: torch.Tensor  # (batch, positions, k): the token before each prediction
    targets: torch.Tensor  # (batch, positions, k): the token to predict, IGNORE past the end

    def to(self, device: str) -> Batch:
        moved = (
            x.to(device, non_blocking=True) for x in (self.audio, self.states, self.previous, self.targets)
        )
        return Batch(*moved)


def load_batch(files: Sequence[Path], k: int) -> Batch:
    """At position i Whisper has just chosen token i; the draft model predicts tokens i + 1 to i + k."""
    items = [load_file(file) for file in files]
    longest = max(len(item["tokens"]) for item in items)
    states = torch.zeros(len(items), longest, *items[0]["states"].shape[1:])
    tokens = torch.full((len(items), longest + k), IGNORE)
    for row, item in enumerate(items):
        n = len(item["tokens"])
        states[row, :n] = item["states"].float()
        tokens[row, :n] = item["tokens"]
    previous = torch.stack([tokens[:, j : j + longest] for j in range(k)], dim=2).clamp(min=0)
    targets = torch.stack([tokens[:, 1 + j : 1 + j + longest] for j in range(k)], dim=2)
    return Batch(torch.stack([item["audio"].float() for item in items]), states, previous, targets)


def split_files(folder: Path) -> tuple[list[Path], dict[str, list[Path]]]:
    """Hold out the last recording of every corpus that has more than one.

    Windows of one recording share the speakers and the topic, so a split by window would look too good.

    Returns:
        The training files, and up to 40 held-out files per corpus.
    """
    recordings: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, "pt") as file:
            about = file.metadata()
        if done_path(folder, about["recording"]).exists():  # otherwise `features` was interrupted there
            recordings[about["corpus"]][about["recording"]].append(path)
    train: list[Path] = []
    held_out: dict[str, list[Path]] = {}
    for corpus, by_name in recordings.items():
        names = sorted(by_name)
        if len(names) > 1:
            held_out[corpus] = by_name[names.pop()][:HELD_OUT_WINDOWS]
        train += [path for name in names for path in by_name[name]]
    return train, held_out
