import numpy as np
import pytest
import torch
from transformers import WhisperFeatureExtractor

from whisper_draft.audio import SAMPLE_RATE, WINDOW_FRAMES, cut_windows, find_recordings, log_mel
from whisper_draft.errors import InputError


def test_log_mel_matches_the_feature_extractor():
    extractor = WhisperFeatureExtractor()
    samples = np.random.default_rng(0).normal(0, 0.1, 70 * SAMPLE_RATE).astype(np.float32)
    padded = np.concatenate([samples, np.zeros(30 * SAMPLE_RATE, np.float32)])
    expected = extractor(padded, sampling_rate=SAMPLE_RATE, truncation=False, return_tensors="pt")[
        "input_features"
    ]
    mel = log_mel(samples, extractor.mel_filters, torch.device("cpu"))
    assert mel.shape == (80, 7000 + WINDOW_FRAMES)
    torch.testing.assert_close(mel, expected[0], atol=2e-3, rtol=0)


def test_a_short_window_is_filled_with_zeros():
    windows = cut_windows(torch.ones(80, 5000), [0, 4900], [3000, 100])
    assert windows.shape == (2, 80, 3000)
    assert windows[1, :, :100].all()
    assert not windows[1, :, 100:].any()


def test_recordings_keep_their_corpus_and_clips_are_joined(write_wav, tmp_path):
    write_wav("meetings/a.wav", 40)
    for index in range(5):
        write_wav(f"clips/speaker/{index}.wav", 20)
    found = {recording.name: recording for recording in find_recordings(tmp_path / "audio", join_minutes=1)}
    assert found["meetings__a.wav"].corpus == "meetings"
    joined = [recording for name, recording in found.items() if "joined" in name]
    assert [len(recording.files) for recording in joined] == [2, 3], (
        "a short rest joins the recording before it"
    )
    assert {recording.corpus for recording in joined} == {"clips"}
    assert len(joined[0].read()) == pytest.approx(2 * 20.3 * SAMPLE_RATE, abs=2)


def test_clips_stay_separate_without_join(write_wav, tmp_path):
    write_wav("clips/1.wav", 2)
    write_wav("clips/2.wav", 2)
    assert len(find_recordings(tmp_path / "audio")) == 2


def test_linked_folders_are_searched(write_wav, tmp_path):
    write_wav("talks/1.wav", 2)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "linked").symlink_to(tmp_path / "audio" / "talks")
    assert [recording.corpus for recording in find_recordings(tmp_path / "other")] == ["linked"]


def test_files_that_are_not_audio_are_skipped(write_wav, tmp_path):
    write_wav("talks/1.wav", 2)
    (tmp_path / "audio" / "talks" / "._1.wav").write_bytes(b"macOS metadata")
    (tmp_path / "audio" / "talks" / "broken.wav").write_bytes(b"not audio")
    with pytest.warns(UserWarning, match=r"broken\.wav"):
        assert [recording.name for recording in find_recordings(tmp_path / "audio")] == ["talks__1.wav"]


def test_two_recordings_cannot_share_a_name(write_wav, tmp_path):
    write_wav("talks/1.wav", 2)
    write_wav("talks__1.wav", 2)
    with pytest.raises(InputError, match="rename one"):
        find_recordings(tmp_path / "audio")
