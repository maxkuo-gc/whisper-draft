"""Train the draft model on stored states. Whisper is not in memory, so 8 GB of GPU memory is enough."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration

from whisper_draft.data import IGNORE, Batch, load_batch, split_files
from whisper_draft.errors import InputError
from whisper_draft.evaluate import report
from whisper_draft.model import Draft, DraftConfig, public_name
from whisper_draft.teacher import claim, middle_layers


@dataclass(frozen=True)
class TrainConfig:
    """The defaults trained Breeze-ASR-25-draft.

    Args:
        warmup_steps: At most a tenth of all steps, so that a short run also reaches the full learning rate.
        guesses: Tokens to guess in a row. Train more than you will use; the first guesses do not suffer.
        decay: The loss of each further guess counts this much of the one before.
    """

    epochs: int = 10
    batch_size: int = 6
    learning_rate: float = 3e-4
    warmup_steps: int = 200
    guesses: int = 5
    decay: float = 0.9
    blocks: int = 2
    seed: int = 0
    log_every: int = 100
    readers: int = 4


def new_draft(base_model: str, blocks: int, guesses: int) -> tuple[Draft, torch.Tensor]:
    """A draft model that starts from Whisper's last decoder layers, and Whisper's token embedding."""
    model = WhisperForConditionalGeneration.from_pretrained(base_model, dtype=torch.float32)
    config = DraftConfig(
        n_state=model.config.d_model,
        n_head=model.config.decoder_attention_heads,
        n_layer=blocks,
        decoder_layers=middle_layers(model.config.decoder_layers),
        trained_guess_length=guesses,
        base_model=public_name(base_model),
    )
    draft = Draft(config)
    draft.start_from(model.model.decoder.layers)
    return draft, model.get_output_embeddings().weight.detach().clone()


def loss_of(draft: Draft, batch: Batch, words: torch.Tensor, decay: float) -> torch.Tensor:
    outputs = draft(draft.join(batch.states), batch.previous, draft.encode_audio(batch.audio), words)
    weights = [decay**step for step in range(len(outputs))]
    total = torch.zeros((), device=words.device)
    for step, (output, weight) in enumerate(zip(outputs, weights, strict=True)):
        target = batch.targets[:, :, step]
        wanted = target != IGNORE
        if wanted.any():
            total = total + weight * F.cross_entropy((output[wanted] @ words.T).float(), target[wanted])
    return total / sum(weights)


def train(
    features: Path,
    out: Path,
    base_model: str,
    config: TrainConfig,
    device: str = "cuda",
    log: Callable[[str], None] = print,
) -> Draft:
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    claim(features, base_model)
    files, held_out = split_files(features)
    if len(files) < config.batch_size:
        raise InputError(
            f"{features} has only {len(files)} windows to train on; the last recording of each corpus is "
            "held out. Add recordings or lower the batch size."
        )
    draft, words = new_draft(base_model, config.blocks, config.guesses)
    draft, words = draft.to(device), words.to(device)
    steps = config.epochs * (len(files) // config.batch_size)
    optimizer = torch.optim.AdamW(
        draft.parameters(), config.learning_rate, betas=(0.9, 0.98), weight_decay=0.01
    )

    warmup = min(config.warmup_steps, max(1, steps // 10))

    def rate(step: int) -> float:
        decay = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        return min(1.0, (step + 1) / warmup) * decay

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    log(f"{len(files)} windows, {steps} steps, held out: { {name: len(v) for name, v in held_out.items()} }")
    begin, recent = time.monotonic(), list[float]()
    for step, batch in enumerate(_batches(files, config), start=1):
        with torch.autocast(torch.device(device).type, torch.bfloat16):
            loss = loss_of(draft, batch.to(device), words, config.decay)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        recent.append(loss.item())
        if step % config.log_every == 0 or step == steps:
            mean = sum(recent) / len(recent)
            log(f"step {step}/{steps}  loss {mean:.3f}  {time.monotonic() - begin:.0f} s")
            recent.clear()
    draft.eval()
    draft.save(out)
    if held_out:
        log(report(draft, words, held_out))
    return draft


def _batches(files: Sequence[Path], config: TrainConfig) -> Iterator[Batch]:
    """Shuffled batches, read ahead in a few threads: the files are large and the GPU should not wait."""
    with ThreadPoolExecutor(config.readers) as pool:
        waiting: list[Future[Batch]] = []
        for _ in range(config.epochs):
            order = list(files)
            random.shuffle(order)
            for first in range(0, len(order) - config.batch_size + 1, config.batch_size):
                waiting.append(
                    pool.submit(load_batch, order[first : first + config.batch_size], config.guesses)
                )
                if len(waiting) > config.readers + 2:
                    yield waiting.pop(0).result()
        while waiting:
            yield waiting.pop(0).result()
