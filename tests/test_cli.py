"""The commands of the README, one after the other."""

import pytest

from whisper_draft import teacher as teacher_module
from whisper_draft.cli import main


@pytest.fixture
def tiny(model, teacher, monkeypatch):
    class Source:
        @staticmethod
        def from_pretrained(name, dtype):
            return model

    monkeypatch.setattr(teacher_module.Teacher, "load", lambda name, language, device: teacher)
    monkeypatch.setattr("whisper_draft.train.WhisperForConditionalGeneration", Source)
    monkeypatch.setattr("transformers.WhisperForConditionalGeneration", Source)


def test_all_steps(tiny, write_wav, tmp_path, capsys):
    write_wav("talks/1.wav", 70)
    write_wav("talks/2.wav", 40)
    for index in range(6):
        write_wav(f"clips/{index}.wav", 12)
    folders = {name: str(tmp_path / name) for name in ("audio", "labels", "features", "draft")}
    common = ["--model", "tiny", "--device", "cpu"]
    main(
        [
            "label",
            *common,
            "--audio",
            folders["audio"],
            "--out",
            folders["labels"],
            "--language",
            "zh",
            "--join",
            "0.5",
        ]
    )
    main(["features", *common, "--labels", folders["labels"], "--out", folders["features"]])
    train = [
        "--features",
        folders["features"],
        "--out",
        folders["draft"],
        "--epochs",
        "2",
        "--batch-size",
        "2",
    ]
    main(["train", *common, *train])
    main(["evaluate", *common, "--draft", folders["draft"], "--features", folders["features"], "--all"])
    assert "| all files |" in capsys.readouterr().out
    audio = str(tmp_path / "audio" / "talks" / "2.wav")
    main(["try", *common, audio, "--draft", folders["draft"], "--language", "zh"])
    assert "identical tokens: 2 of 2" in capsys.readouterr().out


def test_an_empty_folder_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no audio files"):
        main(["label", "--model", "x", "--audio", str(tmp_path), "--out", str(tmp_path), "--language", "zh"])
