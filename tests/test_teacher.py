import json
from dataclasses import replace

import pytest
import torch
from conftest import EOT, IDS, TIMESTAMPS
from safetensors.torch import load_file

from whisper_draft.audio import find_recordings
from whisper_draft.errors import InputError
from whisper_draft.teacher import (
    Teacher,
    _Decoded,
    _Running,
    is_stuck,
    middle_layers,
    next_repeat,
    read_label,
)
from whisper_draft.whisper import Ids, Rules


def test_the_decoder_matches_transformers(teacher, model):
    tokens = torch.randint(0, 90, (2, 12))
    audio = torch.randn(2, 1500, 32)
    cache = teacher.decoder.new_cache(audio, 12)
    mask = torch.ones(12, 12, dtype=torch.bool).tril()[None, None]
    last, middle = teacher.decoder.forward(tokens, torch.arange(12)[None], cache, 0, mask, (0, 1, 2))
    expected = model.model.decoder(input_ids=tokens, encoder_hidden_states=audio, output_hidden_states=True)
    torch.testing.assert_close(last, expected.last_hidden_state, atol=1e-4, rtol=0)
    for index, states in enumerate(middle):
        torch.testing.assert_close(states, expected.hidden_states[index + 1], atol=1e-4, rtol=0)


def test_rows_of_a_batch_do_not_affect_each_other(teacher):
    torch.manual_seed(1)
    audio = torch.randn(3, 1500, 32)
    prompts = [list(IDS.start), [106, 7, 8, 9, 10, *IDS.start], [106, *range(40), *IDS.start]]
    together = teacher.decode(audio, prompts)
    alone = [teacher.decode(audio[i : i + 1], [prompt])[0] for i, prompt in enumerate(prompts)]
    assert [row.tokens for row in together] == [row.tokens for row in alone]
    assert [row.mean_logprob for row in together] == pytest.approx(
        [row.mean_logprob for row in alone], abs=1e-3
    )


def test_timestamps_come_in_pairs_and_never_go_back():
    rules = Rules(IDS, TIMESTAMPS + 1501, torch.device("cpu"))
    wish = torch.zeros(1, TIMESTAMPS + 1501)
    wish[0, TIMESTAMPS + 400] = 9.0
    first = rules.choose(wish.clone(), None)
    assert TIMESTAMPS <= first.token.item() <= TIMESTAMPS + 50, "the first timestamp is within one second"
    text = rules.choose(wish.clone(), first)
    assert text.token.item() < EOT, "a segment that has just begun needs text"
    assert text.total.isfinite().all(), "the rules may not exclude every token"
    end = rules.choose(wish.clone(), text)
    assert end.token.item() == TIMESTAMPS + 400
    back = torch.zeros(1, TIMESTAMPS + 1501)
    back[0, TIMESTAMPS + 300] = 9.0
    assert rules.choose(back, end).token.item() not in range(TIMESTAMPS, TIMESTAMPS + 400)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_loops_are_found(size):
    group = list(range(size))
    assert is_stuck([50, *group * 20], EOT)
    assert not is_stuck(list(range(30)), EOT)
    assert next_repeat([50, *group * 4], EOT) == group[0]
    assert next_repeat([50, *group * 3], EOT) is None


def test_the_next_window_starts_at_the_last_full_segment(teacher):
    t = TIMESTAMPS
    running = _Running(None, torch.zeros(80, 1), 9000)
    teacher._advance(running, 3000, _Decoded([t, 1, 2, t + 500, t + 500, 3, t + 1000, t + 1000, 4], 0.0, 0.0))
    assert running.seek == 2000, "10 s and 20 s are complete; the text after 20 s belongs to the next window"
    assert running.context == [t, 1, 2, t + 500, t + 500, 3, t + 1000]
    teacher._advance(running, 3000, _Decoded([t, 5, t + 900], 0.0, 0.0))
    assert running.seek == 5000
    teacher._advance(running, 3000, _Decoded([t, 6], -2.0, 0.9))
    assert running.seek == 8000
    assert 6 not in running.context, "a window without speech leaves no text behind"


def test_labels_and_features_belong_together(teacher, write_wav, tmp_path):
    write_wav("a/1.wav", 45)
    write_wav("b/2.wav", 8)
    recordings = find_recordings(tmp_path / "audio")
    teacher.label(recordings, tmp_path / "labels", rows=2, log=lambda line: None)
    files = sorted((tmp_path / "labels").glob("*.json"))
    assert [path.stem for path in files] == ["a__1.wav", "b__2.wav"]
    before = files[0].stat().st_mtime_ns
    teacher.label(recordings, tmp_path / "labels", rows=2, log=lambda line: None)
    assert files[0].stat().st_mtime_ns == before, "a finished recording is not transcribed again"
    layers = middle_layers(4)
    teacher.features(tmp_path / "labels", tmp_path / "features", layers, rows=2, log=lambda line: None)
    _, windows = read_label(files[0])
    item = load_file(tmp_path / "features" / "a__1.wav__00000.safetensors")
    assert item["tokens"].tolist() == [*windows[0].tokens, EOT]
    assert item["states"].shape == (len(windows[0].tokens) + 1, 1 + len(layers), 32)
    assert item["audio"].shape == (1500, 32)
    # Among the text tokens, the stored state has to lead to the token Whisper wrote next.
    written = windows[0].tokens
    choices = (teacher.decoder.logits(item["states"][:, 0].float()) + teacher.rules.suppress)[:, :EOT].argmax(
        -1
    )
    # A loop is decoded again with the repeated token forbidden, so it differs there.
    plain = [i for i, t in enumerate(written) if t < EOT and choices[i] != next_repeat(written[:i], EOT)]
    assert len(plain) > 5
    assert [choices[i].item() for i in plain] == [written[i] for i in plain]
    assert json.loads(files[0].read_text())["recording"]["corpus"] == "a"


def test_middle_layers():
    assert middle_layers(32) == (7, 15, 23)
    assert middle_layers(4) == (0, 1, 2)
    assert middle_layers(2) == ()


def test_ids_come_from_the_generation_config():
    class Config:
        eos_token_id, decoder_start_token_id, prev_sot_token_id, no_timestamps_token_id = 100, 101, 106, 109
        lang_to_id = {"<|zh|>": 102}  # noqa: RUF012
        task_to_id = {"transcribe": 104, "translate": 103}  # noqa: RUF012
        suppress_tokens, begin_suppress_tokens = [1, 2], [5, 100]

    class Model:
        generation_config = Config()

    ids = Ids.of(Model(), "zh")
    assert ids.start == (101, 102, 104)
    assert (ids.no_speech, ids.timestamps) == (108, 110)
    assert {1, 2, 101, 103, 104, 106, 108} <= set(ids.suppress)
    with pytest.raises(InputError, match="not a language code"):
        Ids.of(Model(), "xx")
    Model.generation_config.lang_to_id = None
    with pytest.raises(InputError, match="English-only"):
        Ids.of(Model(), "zh")
    Model.generation_config.no_timestamps_token_id = None
    with pytest.raises(InputError, match=r"generation_config\.json"):
        Ids.of(Model(), "zh")


def test_labels_of_another_run_are_not_reused(teacher, model, write_wav, tmp_path):
    write_wav("talks/1.wav", 3)
    recordings, out = find_recordings(tmp_path / "audio"), tmp_path / "labels"
    teacher.label(recordings, out, log=lambda line: None)
    elsewhere = [replace(recordings[0], files=("/elsewhere/talks/1.wav",))]
    with pytest.raises(InputError, match="rename one of the audio folders"):
        teacher.label(elsewhere, out)
    english = Teacher("tiny", model, replace(IDS, start=(101, 103, 104)), teacher.filters, teacher.to_text)
    with pytest.raises(InputError, match="another --language"):
        english.label(recordings, out)
    other = Teacher("other", model, IDS, teacher.filters, teacher.to_text)
    with pytest.raises(InputError, match="made with tiny and not with other"):
        other.label(recordings, out)


def test_interrupted_features_are_replaced(teacher, write_wav, tmp_path):
    write_wav("talks/1.wav", 3)
    labels, out = tmp_path / "labels", tmp_path / "features"
    teacher.label(find_recordings(tmp_path / "audio"), labels, log=lambda line: None)
    teacher.features(labels, out, (0,), log=lambda line: None)
    (first,) = out.glob("*.safetensors")
    stale = out / "talks__1.wav__00007.safetensors"
    stale.write_bytes(first.read_bytes())
    teacher.features(labels, out, (0,), log=lambda line: None)
    assert stale.exists(), "nothing changed, so nothing is done again"
    label = labels / "talks__1.wav.json"
    label.write_text(label.read_text() + "\n")
    teacher.features(labels, out, (0,), log=lambda line: None)
    assert list(out.glob("*.safetensors")) == [first]
