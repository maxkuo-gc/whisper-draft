import pytest
import torch
from conftest import EOT, IDS
from safetensors.torch import save_file

from whisper_draft.data import IGNORE, load_batch, split_files
from whisper_draft.evaluate import rounds_needed, tokens_per_round
from whisper_draft.model import Draft, DraftConfig
from whisper_draft.speculate import compare, decode_window
from whisper_draft.train import TrainConfig, loss_of, train

CONFIG = DraftConfig(32, 2, 2, (0, 1, 2), 3, "tiny")


@pytest.fixture
def draft(model):
    torch.manual_seed(0)
    draft = Draft(CONFIG)
    draft.start_from(model.model.decoder.layers)
    return draft.eval()


@pytest.fixture
def features(tmp_path):
    """Windows whose text counts up, which the draft model can learn."""
    torch.manual_seed(0)
    folder = tmp_path / "features"
    folder.mkdir()
    for corpus in ("a", "b"):
        for recording in range(3):
            for index in range(4):
                first, n = int(torch.randint(0, 50, ())), 10 + index
                item = {
                    "audio": torch.zeros(1500, 32).half(),
                    "states": torch.randn(n + 1, 4, 32).half(),
                    "tokens": torch.tensor([*range(first, first + n), EOT]),
                }
                (folder / f"{corpus}{recording}.done").touch()
                name = f"{corpus}{recording}__{index:05d}.safetensors"
                save_file(
                    item, folder / name, metadata={"corpus": corpus, "recording": f"{corpus}{recording}"}
                )
    return folder


def test_start_from_copies_whisper(model, draft):
    last = model.model.decoder.layers[-1]
    assert torch.equal(draft.blocks[-1].q.weight, last.encoder_attn.q_proj.weight)
    assert torch.equal(draft.blocks[-1].n2.weight, last.final_layer_norm.weight)


def test_save_and_load(draft, tmp_path):
    draft.save(tmp_path)
    again = Draft.load(tmp_path)
    assert again.config == draft.config
    for name, tensor in again.state_dict().items():
        torch.testing.assert_close(tensor, draft.state_dict()[name], atol=1e-3, rtol=1e-3)


def test_guess_agrees_with_the_training_pass(draft, teacher):
    """In training each guess sees the true token before it. Fed with its own guesses, it gives the same."""
    words, states, audio = teacher.decoder.embedding, torch.randn(1, 4, 32), torch.randn(1, 1500, 32)
    seen, token = draft.encode_audio(audio), torch.tensor([3])
    guesses = draft.guess(states, token, 3, seen, words)
    previous = torch.cat([token[None], guesses[:, :2]], dim=1)[:, None]
    outputs = draft(draft.join(states[:, None]), previous, seen, words)
    assert [(output @ words.T).argmax(-1).item() for output in outputs] == guesses[0].tolist()


def test_targets_are_the_following_tokens(features):
    batch = load_batch([features / "a0__00000.safetensors", features / "a0__00003.safetensors"], 2)
    tokens = batch.previous[0, :, 0].tolist()
    assert batch.targets[0, 0].tolist() == tokens[1:3]
    assert batch.targets[0, 9].tolist() == [EOT, IGNORE]
    assert (batch.targets[0, 10:] == IGNORE).all()


def test_the_held_out_recording_is_not_trained_on(features):
    files, held_out = split_files(features)
    assert {path.name[:2] for path in files} == {"a0", "a1", "b0", "b1"}
    assert {name: {path.name[:2] for path in paths} for name, paths in held_out.items()} == {
        "a": {"a2"},
        "b": {"b2"},
    }


def test_recordings_that_are_not_finished_are_left_out(features):
    (features / "a0.done").unlink()
    files, _ = split_files(features)
    assert {path.name[:2] for path in files} == {"a1", "b0", "b1"}


def test_rounds_needed():
    right = torch.tensor([[1, 1], [0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=torch.bool)
    assert rounds_needed(right, 7, 2) == 2, "two guesses and one token of Whisper's own, twice"
    assert rounds_needed(right, 7, 1) == 4
    assert rounds_needed(torch.zeros(6, 2, dtype=torch.bool), 7, 2) == 6, (
        "useless guesses cost rounds, not text"
    )


def test_training_lowers_the_loss(features, tmp_path, model, monkeypatch):
    class Source:
        @staticmethod
        def from_pretrained(name, dtype):
            return model

    monkeypatch.setattr("whisper_draft.train.WhisperForConditionalGeneration", Source)
    config = TrainConfig(epochs=60, batch_size=4, guesses=3, warmup_steps=5, log_every=10, learning_rate=3e-3)
    files, held_out = split_files(features)
    batch, words = load_batch(files[:8], 3), model.get_output_embeddings().weight
    start = Draft(CONFIG)
    start.start_from(model.model.decoder.layers)
    before = loss_of(start, batch, words, 0.9).item()
    lines: list[str] = []
    trained = train(features, tmp_path / "out", "tiny", config, "cpu", lines.append)
    assert loss_of(trained, batch, words, 0.9).item() < before / 2
    assert (tmp_path / "out" / "model.safetensors").exists()
    assert "| a | 4 |" in lines[-1]
    result = tokens_per_round(trained, words, held_out["a"])
    assert 1 <= result[1] <= result[2] <= result[3] <= 4


@pytest.mark.parametrize("guesses", [1, 2, 4])
def test_the_text_does_not_change(teacher, draft, guesses):
    for seed in range(4):
        torch.manual_seed(seed)
        audio, prompt = torch.randn(1, 1500, 32), [*IDS.start, IDS.no_timestamps]
        plain, plain_rounds = decode_window(teacher, audio, prompt)
        fast, rounds = decode_window(teacher, audio, prompt, draft, guesses)
        assert fast == plain
        assert rounds <= plain_rounds


def test_compare_covers_the_whole_file(teacher, draft, write_wav, tmp_path):
    write_wav("x.wav", 35)
    plain, fast = compare(teacher, draft, tmp_path / "audio" / "x.wav", 2)
    assert len(plain.tokens) == 2
    assert plain.tokens == fast.tokens
    assert plain.tokens_per_round == pytest.approx(1, abs=0.05)
