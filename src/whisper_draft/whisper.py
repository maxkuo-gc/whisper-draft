"""Whisper's decoder, rewritten so that several windows decode together and the hidden states can be read."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from whisper_draft.errors import InputError

TIMESTAMP_SECONDS = 0.02
MAX_FIRST_TIMESTAMP = 50  # 1 second; the first segment of a window may not start later


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """(batch, positions, width) to (batch, heads, positions, width per head)."""
    return x.view(*x.shape[:2], heads, -1).transpose(1, 2)


@dataclass(frozen=True)
class Ids:
    """Special tokens of one Whisper checkpoint."""

    eot: int
    previous: int
    no_speech: int
    no_timestamps: int
    start: tuple[int, ...]  # start of transcript, language, transcribe
    suppress: tuple[int, ...]
    begin_suppress: tuple[int, ...]

    @property
    def timestamps(self) -> int:
        return self.no_timestamps + 1

    @classmethod
    def of(cls, model: Any, language: str) -> Ids:
        config = model.generation_config
        no_timestamps = getattr(config, "no_timestamps_token_id", None)
        if no_timestamps is None:
            raise InputError(
                "this model has no Whisper generation_config.json; "
                "copy the file from the model it was fine-tuned from"
            )
        languages = getattr(config, "lang_to_id", None)
        if not languages:
            raise InputError("this is an English-only Whisper model; only multilingual models are supported")
        if f"<|{language}|>" not in languages:
            raise InputError(f"{language!r} is not a language code this model knows")
        tasks = config.task_to_id
        specials = {config.decoder_start_token_id, config.prev_sot_token_id, *tasks.values()}
        specials |= {no_timestamps - 1, no_timestamps - 3}  # no-speech, start of language model
        return cls(
            eot=config.eos_token_id,
            previous=config.prev_sot_token_id,
            no_speech=no_timestamps - 1,
            no_timestamps=no_timestamps,
            start=(config.decoder_start_token_id, languages[f"<|{language}|>"], tasks["transcribe"]),
            suppress=tuple(sorted(specials | set(config.suppress_tokens or ()))),
            begin_suppress=tuple(config.begin_suppress_tokens or ()),
        )


@dataclass
class Cache:
    """Self-attention keys and values of every layer, and the audio keys and values, which never change."""

    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    audio: list[tuple[torch.Tensor, torch.Tensor]]


class Decoder:
    """Run the decoder of a Hugging Face Whisper model on a batch, with an explicit cache."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.layers = model.model.decoder.layers
        self.heads: int = model.config.decoder_attention_heads
        self.context: int = model.config.max_target_positions
        self.embedding: torch.Tensor = model.get_output_embeddings().weight

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return split_heads(x, self.heads)

    def new_cache(self, audio: torch.Tensor, room: int) -> Cache:
        shape = (audio.shape[0], self.heads, room, audio.shape[-1] // self.heads)
        return Cache(
            keys=[audio.new_zeros(shape) for _ in self.layers],
            values=[audio.new_zeros(shape) for _ in self.layers],
            audio=[
                (
                    self._split(layer.encoder_attn.k_proj(audio)),
                    self._split(layer.encoder_attn.v_proj(audio)),
                )
                for layer in self.layers
            ],
        )

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cache: Cache,
        at: int,
        mask: torch.Tensor | None,
        keep: tuple[int, ...] = (),
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Read tokens into the cache from slot `at` on.

        Returns:
            The states after the final LayerNorm, and the outputs of the layers in `keep` without it.
        """
        decoder = self.model.model.decoder
        end = at + tokens.shape[1]
        x = decoder.embed_tokens(tokens) + decoder.embed_positions.weight[positions]
        kept = []
        for index, layer in enumerate(self.layers):
            h, attention = layer.self_attn_layer_norm(x), layer.self_attn
            cache.keys[index][:, :, at:end] = self._split(attention.k_proj(h))
            cache.values[index][:, :, at:end] = self._split(attention.v_proj(h))
            past = cache.keys[index][:, :, :end], cache.values[index][:, :, :end]
            y = F.scaled_dot_product_attention(self._split(attention.q_proj(h)), *past, attn_mask=mask)
            x = x + attention.out_proj(y.transpose(1, 2).flatten(2))
            h, attention = layer.encoder_attn_layer_norm(x), layer.encoder_attn
            y = F.scaled_dot_product_attention(self._split(attention.q_proj(h)), *cache.audio[index])
            x = x + attention.out_proj(y.transpose(1, 2).flatten(2))
            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))
            if index in keep:
                kept.append(x)
        return decoder.layer_norm(x), kept

    def logits(self, states: torch.Tensor) -> torch.Tensor:
        return (states @ self.embedding.T).float()


@dataclass
class Choice:
    """What each row of a batch chose last, and what that allows next."""

    token: torch.Tensor
    is_stamp: torch.Tensor
    was_stamp: torch.Tensor  # the token before; true when there is none
    stamp: torch.Tensor  # the last timestamp, 0 when there is none
    total: torch.Tensor  # sum of log probabilities


class Rules:
    """Greedy choice with openai-whisper's timestamp rules: stamps come in pairs and never go back."""

    def __init__(self, ids: Ids, vocabulary: int, device: torch.device) -> None:
        self.ids = ids
        self.positions = torch.arange(vocabulary, device=device)
        self.suppress = torch.zeros(vocabulary, device=device)
        self.suppress[list(ids.suppress)] = -math.inf
        self.opening = torch.full((vocabulary,), -math.inf, device=device)
        self.opening[ids.timestamps : ids.timestamps + MAX_FIRST_TIMESTAMP + 1] = 0
        self.opening[[i for i in ids.begin_suppress if i < vocabulary]] = -math.inf

    def choose(self, logits: torch.Tensor, last: Choice | None, forbidden: int | None = None) -> Choice:
        logits = logits + self.suppress
        if last is None:
            logits = logits + self.opening
        else:
            logits = logits.masked_fill(self._blocked(logits, last), -math.inf)
        if forbidden is not None:
            logits[:, forbidden] = -math.inf
        token = logits.argmax(-1)
        gain = logits.log_softmax(-1).gather(1, token[:, None])[:, 0]
        if last is None:
            ended = torch.zeros_like(token, dtype=torch.bool)
            was_stamp, stamp, total = ~ended, torch.zeros_like(token), torch.zeros_like(gain)
        else:
            ended = last.token == self.ids.eot
            was_stamp, stamp, total = last.is_stamp, last.stamp, last.total
        token = torch.where(ended, self.ids.eot, token)
        is_stamp = token >= self.ids.timestamps
        total = total + torch.where(ended, 0.0, gain)
        return Choice(token, is_stamp, was_stamp, torch.where(is_stamp, token, stamp), total)

    def _blocked(self, logits: torch.Tensor, last: Choice) -> torch.Tensor:
        begin = self.ids.timestamps
        is_text = self.positions < begin
        ended = last.is_stamp & ~last.was_stamp  # a segment just ended: next comes a stamp or the end
        began = last.is_stamp & last.was_stamp  # a segment just began: next comes text
        # The next segment may begin where the last one ended; any other stamp has to be later.
        lowest = torch.where(ended, last.stamp, last.stamp + 1)
        lowest = torch.where(last.stamp == 0, 0, lowest)
        blocked = ended[:, None] & (self.positions < self.ids.eot)
        blocked = blocked | (~is_text & (began[:, None] | (self.positions < lowest[:, None])))
        blocked[:, self.ids.no_timestamps] = True
        # Only the stamps that are still allowed count here. With all of them, a row could lose every token.
        scores = logits.masked_fill(blocked, -math.inf).log_softmax(-1)
        stamps, text = scores[:, begin:].logsumexp(-1), scores[:, :begin].amax(-1)
        return blocked | ((stamps > text)[:, None] & is_text)
