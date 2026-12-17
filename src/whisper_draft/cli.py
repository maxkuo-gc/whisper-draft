"""Train a small draft model that makes a Whisper model decode faster."""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from whisper_draft import __version__
from whisper_draft.errors import InputError


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # show progress at once, also in a log file
    try:
        args.run(args)
    except InputError as error:
        raise SystemExit(f"error: {error}") from None


def _label(args: argparse.Namespace) -> None:
    from whisper_draft.audio import find_recordings
    from whisper_draft.teacher import Teacher

    recordings = find_recordings(args.audio, args.join)
    if not recordings:
        raise InputError(f"no audio files below {args.audio}")
    Teacher.load(args.model, args.language, args.device).label(recordings, args.out, args.rows)


def _features(args: argparse.Namespace) -> None:
    from whisper_draft.teacher import Teacher, middle_layers

    teacher = Teacher.load(args.model, "en", args.device)  # the language is already in the stored prompts
    layers = middle_layers(teacher.model.config.decoder_layers)
    teacher.features(args.labels, args.out, layers, args.rows)


def _train(args: argparse.Namespace) -> None:
    from whisper_draft.train import TrainConfig, train

    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, guesses=args.guesses, seed=args.seed)
    train(args.features, args.out, args.model, config, args.device)


def _evaluate(args: argparse.Namespace) -> None:
    from transformers import WhisperForConditionalGeneration

    from whisper_draft.data import split_files
    from whisper_draft.evaluate import report
    from whisper_draft.model import Draft
    from whisper_draft.teacher import claim

    claim(args.features, args.model)
    train_files, held_out = split_files(args.features)
    groups = (
        {"all files": [*train_files, *(f for v in held_out.values() for f in v)]} if args.all else held_out
    )
    if not groups:
        raise InputError("nothing is held out: every corpus has one recording. Use --all for unseen audio.")
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32)
    words = model.get_output_embeddings().weight.detach().to(args.device)
    print(report(Draft.load(args.draft, args.device), words, groups))


def _try(args: argparse.Namespace) -> None:
    from whisper_draft.model import Draft
    from whisper_draft.speculate import compare
    from whisper_draft.teacher import Teacher

    teacher = Teacher.load(args.model, args.language, args.device)
    draft = Draft.load(args.draft, args.device, teacher.dtype)
    plain, fast = compare(teacher, draft, args.audio, args.guesses or draft.config.trained_guess_length)
    for name, result in (("without draft", plain), ("with draft", fast)):
        print(f"{name:>13}: {result.seconds:6.2f} s, {result.tokens_per_round:.2f} tokens per round")
    same = sum(a == b for a, b in zip(plain.tokens, fast.tokens, strict=True))
    print(f"windows with identical tokens: {same} of {len(plain.tokens)}")
    print("\n".join(teacher.to_text(tokens).strip() for tokens in fast.tokens))


def _positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("has to be 1 or more")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="whisper-draft", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name: str, run: object, text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        command.add_argument(
            "--model", required=True, help="the Whisper model, a Hugging Face name or a folder"
        )
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        return command

    label = add("label", _label, "1. Transcribe recordings; the output is what the draft model learns from.")
    label.add_argument("--audio", type=Path, required=True, help="a folder with one subfolder per corpus")
    label.add_argument("--out", type=Path, required=True)
    label.add_argument("--language", required=True, help="a Whisper language code such as zh or en")
    label.add_argument("--join", type=float, default=0.0, metavar="MINUTES", help="join short clips")
    label.add_argument("--rows", type=_positive, default=8, help="recordings to transcribe side by side")

    features = add("features", _features, "2. Store Whisper's states for every window.")
    features.add_argument("--labels", type=Path, required=True)
    features.add_argument(
        "--out", type=Path, required=True, help="needs about 6 MB per window for a large model"
    )
    features.add_argument("--rows", type=_positive, default=4)

    train = add("train", _train, "3. Train the draft model.")
    train.add_argument("--features", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--epochs", type=_positive, default=10)
    train.add_argument("--batch-size", type=_positive, default=6)
    train.add_argument("--guesses", type=_positive, default=5)
    train.add_argument("--seed", type=int, default=0)

    evaluate = add("evaluate", _evaluate, "4. Count how many tokens Whisper advances per round.")
    evaluate.add_argument("--draft", type=Path, required=True)
    evaluate.add_argument("--features", type=Path, required=True)
    evaluate.add_argument(
        "--all", action="store_true", help="use every window, for audio not used in training"
    )

    attempt = add("try", _try, "5. Transcribe a file with and without the draft model.")
    attempt.add_argument("audio", type=Path)
    attempt.add_argument("--draft", type=Path, required=True)
    attempt.add_argument("--language", required=True)
    attempt.add_argument("--guesses", type=_positive, help="per round; as many as in training by default")
    return parser
