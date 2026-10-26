"""
Video/audio emotion inference (mtkd4ser.inference + predict_video.py), offline: the speech
segmenter on synthetic signals, then a tiny random model on a generated MP4 end to end.
"""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from test_smoke import _make_tiny_backbone

from mtkd4ser.constants import LABELS
from mtkd4ser.inference import fixed_segments, speech_segments

SR = 16000


def _tone(seconds, freq=220.0, amp=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(seconds):
    return np.random.default_rng(0).normal(0, 1e-4, int(SR * seconds)).astype(np.float32)


def test_speech_segments_finds_bursts_and_drops_blips():
    x = np.concatenate([_silence(0.5), _tone(1.0), _silence(1.0), _tone(2.0), _silence(1.0), _tone(0.2), _silence(0.5)])
    segs = speech_segments(x)
    assert len(segs) == 2                                   # the 0.2 s blip is dropped
    assert abs(segs[0][0] - 0.5) < 0.1 and abs(segs[0][1] - 1.5) < 0.1
    assert abs(segs[1][0] - 2.5) < 0.1 and abs(segs[1][1] - 4.5) < 0.1


def test_speech_segments_bridges_short_gaps_and_splits_long_speech():
    bridged = speech_segments(np.concatenate([_tone(1.0), _silence(0.2), _tone(1.0)]))
    assert len(bridged) == 1
    long = speech_segments(_tone(20.0), max_len_s=8.0)
    assert len(long) == 3 and all(e - s <= 8.0 + 1e-6 for s, e in long)


def test_fixed_segments_cover_the_file():
    segs = fixed_segments(np.zeros(int(SR * 9.0), dtype=np.float32), window_s=4.0)
    assert segs == [(0.0, 4.0), (4.0, 8.0), (8.0, 9.0)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_predict_video_end_to_end(tmp_path):
    import soundfile as sf
    import torch

    from mtkd4ser.models import build_model
    import predict_video

    backbone = str(tmp_path / "tiny")
    _make_tiny_backbone(backbone)
    m = build_model(backbone, None, "cpu")
    ckpt = str(tmp_path / "model.pth")
    torch.save({"model_state_dict": m.model.state_dict(), "model_config": m.model_config}, ckpt)

    wav = str(tmp_path / "talk.wav")
    sf.write(wav, np.concatenate([_silence(0.5), _tone(1.5), _silence(1.0), _tone(2.0, 330.0), _silence(0.5)]), SR)
    mp4 = str(tmp_path / "talk.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=5.5", "-i", wav,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", mp4], check=True)

    out = str(tmp_path / "out.json")
    r = predict_video.main([mp4, "--model", ckpt, "--device", "cpu", "--json", out, "--csv", str(tmp_path / "out.csv")])
    assert len(r["segments"]) == 2 and r["overall"]["emotion"] in LABELS
    for s in r["segments"]:
        assert abs(sum(s["probs"].values()) - 1.0) < 0.01 and s["emotion"] in LABELS
    assert json.load(open(out))["segments"][0]["start"] == r["segments"][0]["start"]
    assert open(tmp_path / "out.csv").read().splitlines()[0] == "start,end,emotion,confidence," + ",".join(LABELS)
