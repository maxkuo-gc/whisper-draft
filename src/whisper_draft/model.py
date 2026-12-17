"""The draft model: two small blocks that look at the audio and at Whisper's own states."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from whisper_draft.whisper import split_heads

Audio = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class DraftConfig:
    """Args:
    n_state, n_head: Width and attention heads of the Whisper decoder.
    n_layer: Blocks of the draft model.
    decoder_layers: The decoder layers whose outputs it reads besides the last one, counting from 0.
    trained_guess_length: Tokens it guessed in a row during training.
    base_model: The Whisper checkpoint it belongs to. It is useless with any other.
    """

    n_state: int
    n_head: int
    n_layer: int
    decoder_layers: tuple[int, ...]
    trained_guess_length: int
    base_model: str = ""


def public_name(model: str) -> str:
    """What to call a model in files that may be published: never the path of a local folder."""
    return Path(model).resolve().name if Path(model).is_dir() else model


class Block(nn.Module):
    """Cross-attention to the audio, then a feed-forward layer. No self-attention, so there is no cache."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k = nn.Linear(width, width), nn.Linear(width, width, bias=False)
        self.v, self.o = nn.Linear(width, width), nn.Linear(width, width)
        self.f1, self.f2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return split_heads(x, self.heads)

    def audio(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._split(self.k(features)), self._split(self.v(features))

    def forward(self, x: torch.Tensor, audio: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        seen = F.scaled_dot_product_attention(self._split(self.q(self.n1(x))), *audio)
        x = x + self.o(seen.transpose(1, 2).flatten(2))
        out: torch.Tensor = x + self.f2(F.gelu(self.f1(self.n2(x))))
        return out


class Draft(nn.Module):
    """Guess the next tokens one after the other. The attribute names are the names in the weight file."""

    def __init__(self, config: DraftConfig) -> None:
        super().__init__()
        self.config = config
        width = config.n_state
        self.fuse = nn.Linear((1 + len(config.decoder_layers)) * width, width, bias=False)
        self.blocks = nn.ModuleList(Block(width, config.n_head) for _ in range(config.n_layer))
        self.we, self.out = nn.Linear(width, width, bias=False), nn.LayerNorm(width)

    def encode_audio(self, features: torch.Tensor) -> Audio:
        """Call once per window. features: Whisper's encoder output, (batch, positions, width)."""
        return [block.audio(features) for block in self.blocks]  # type: ignore[operator]

    def join(self, states: torch.Tensor) -> torch.Tensor:
        """Put the states of one position side by side.

        Args:
            states: (..., 1 + middle layers, width), the last layer first. The last layer has been through
                Whisper's final LayerNorm. The others have not, so they are normalized here.
        """
        middle = F.layer_norm(states[..., 1:, :], states.shape[-1:])
        return torch.cat([states[..., :1, :], middle], dim=-2).flatten(-2)

    def forward(
        self, joined: torch.Tensor, previous: torch.Tensor, audio: Audio, words: torch.Tensor
    ) -> list[torch.Tensor]:
        """Training: predict k tokens at every position, each from the true token before it.

        Args:
            joined: (batch, positions, joined width).
            previous: (batch, positions, k), the token before each prediction.
            words: Whisper's token embedding matrix.

        Returns:
            k tensors of (batch, positions, width). Multiply by `words` to get logits.
        """
        state, outputs = self.fuse(joined), []
        for step in range(previous.shape[-1]):
            state = self._step(state, previous[..., step], audio, words)
            outputs.append(self.out(state))
        return outputs

    @torch.inference_mode()
    def guess(
        self, states: torch.Tensor, token: torch.Tensor, k: int, audio: Audio, words: torch.Tensor
    ) -> torch.Tensor:
        """Guess the k tokens after `token`.

        Args:
            states: (batch, 1 + middle layers, width) at the position that chose `token`.
            token: (batch,).

        Returns:
            (batch, k).
        """
        state, guesses = self.fuse(self.join(states))[:, None], []
        for _ in range(k):
            state = self._step(state, token[:, None], audio, words)
            token = (self.out(state)[:, 0] @ words.T).argmax(-1)
            guesses.append(token)
        return torch.stack(guesses, dim=1)

    def _step(
        self, state: torch.Tensor, token: torch.Tensor, audio: Audio, words: torch.Tensor
    ) -> torch.Tensor:
        state = state + self.we(F.embedding(token, words))
        for block, seen in zip(self.blocks, audio, strict=True):
            state = block(state, seen)
        out: torch.Tensor = state
        return out

    def start_from(self, decoder_layers: Sequence[Any]) -> None:
        """Copy the cross-attention and feed-forward weights of Whisper's last decoder layers."""
        for block, layer in zip(self.blocks, decoder_layers[-len(self.blocks) :], strict=True):
            attention = layer.encoder_attn
            pairs = (
                ("q", attention.q_proj),
                ("k", attention.k_proj),
                ("v", attention.v_proj),
                ("o", attention.out_proj),
                ("f1", layer.fc1),
                ("f2", layer.fc2),
                ("n1", layer.encoder_attn_layer_norm),
                ("n2", layer.final_layer_norm),
            )
            for name, source in pairs:
                getattr(block, name).load_state_dict({k: v.float() for k, v in source.state_dict().items()})
        with torch.no_grad():
            # At first the draft model sees only the last layer and the plain token embedding.
            self.fuse.weight.normal_(0, 1e-3)
            self.fuse.weight[:, : self.config.n_state] = torch.eye(self.config.n_state)
            self.we.weight.copy_(torch.eye(self.config.n_state))

    def save(self, folder: Path) -> None:
        """Write model.safetensors in float16 and config.json. PyTorch and MLX read the same two files."""
        folder.mkdir(parents=True, exist_ok=True)
        weights = {name: tensor.half().cpu().contiguous() for name, tensor in self.state_dict().items()}
        save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
        content = {"model_type": "whisper-draft", **asdict(self.config), "dtype": "float16"}
        (folder / "config.json").write_text(json.dumps(content, indent=2) + "\n")

    @classmethod
    def load(cls, folder: str | Path, device: str = "cpu", dtype: torch.dtype = torch.float32) -> Draft:
        folder = Path(folder)
        content = json.loads((folder / "config.json").read_text())
        known = {name: content[name] for name in DraftConfig.__dataclass_fields__ if name in content}
        known["decoder_layers"] = tuple(known["decoder_layers"])
        draft = cls(DraftConfig(**known))
        draft.load_state_dict(load_file(folder / "model.safetensors"))
        return draft.to(device, dtype).eval().requires_grad_(False)
