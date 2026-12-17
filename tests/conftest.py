"""A Whisper model with random weights, small enough to run every step on a CPU in seconds."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.audio_utils import mel_filter_bank

from whisper_draft.audio import SAMPLE_RATE
from whisper_draft.teacher import Teacher
from whisper_draft.whisper import Ids

EOT, TIMESTAMPS, VOCABULARY = 100, 110, 110 + 1501
IDS = Ids(
    eot=EOT,
    previous=106,
    no_speech=107,
    no_timestamps=109,
    start=(101, 102, 104),
    suppress=(101, 103, 104, 105, 106, 107),
    begin_suppress=(5, EOT),
)


@pytest.fixture(scope="session")
def model() -> WhisperForConditionalGeneration:
    torch.manual_seed(0)
    config = WhisperConfig(
        vocab_size=VOCABULARY,
        num_mel_bins=80,
        d_model=32,
        encoder_layers=1,
        decoder_layers=4,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        decoder_start_token_id=101,
        eos_token_id=EOT,
        pad_token_id=EOT,
        bos_token_id=EOT,
    )
    model = WhisperForConditionalGeneration(config).eval().requires_grad_(False)
    model.model.decoder.embed_tokens.weight.mul_(10)  # clear winners instead of almost equal scores
    for layer in model.model.decoder.layers:  # make the output depend on the audio and on the text
        layer.encoder_attn.out_proj.weight.mul_(20)
        layer.self_attn.out_proj.weight.mul_(20)
    return model


@pytest.fixture(scope="session")
def teacher(model: WhisperForConditionalGeneration) -> Teacher:
    filters = mel_filter_bank(201, 80, 0.0, 8000.0, SAMPLE_RATE, norm="slaney", mel_scale="slaney")
    return Teacher(
        "tiny", model, IDS, filters, lambda tokens: "".join(chr(0x4E00 + token) for token in tokens)
    )


@pytest.fixture
def write_wav(tmp_path) -> Callable[[str, float], None]:
    def write(name: str, seconds: float) -> None:
        path = tmp_path / "audio" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        noise = np.random.default_rng(len(name)).normal(0, 0.1, int(seconds * SAMPLE_RATE))
        sf.write(path, noise.astype(np.float32), SAMPLE_RATE)

    return write
