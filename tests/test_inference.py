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


def _silence(seconds, amp=1e-4):
    return np.random.default_rng(0).normal(0, amp, int(SR * seconds)).astype(np.float32)


def test_speech_segments_finds_bursts_and_drops_blips():
    # longer than max_len_s (8 s), so speech is detected rather than the file taken whole
    x = np.concatenate([_silence(0.5), _tone(1.0), _silence(1.0), _tone(2.0), _silence(1.0), _tone(0.2), _silence(4.5)])
    segs = speech_segments(x)
    assert len(segs) == 2                                   # the 0.2 s blip is dropped
    assert abs(segs[0][0] - 0.25) < 0.1 and abs(segs[0][1] - 1.75) < 0.1     # 0.25 s padding each side
    assert abs(segs[1][0] - 2.25) < 0.1 and abs(segs[1][1] - 4.75) < 0.1


def test_short_clip_with_a_short_word_is_one_utterance():
    """Regression: a 1.9 s IEMOCAP clip whose only loud part is a 0.33 s word gave 'No speech found'."""
    x = np.concatenate([_silence(0.6, 0.02), _tone(0.33), _silence(1.0, 0.02)])
    assert speech_segments(x) == [(0.0, len(x) / SR)]


def test_silence_is_not_speech():
    assert speech_segments(np.zeros(2 * SR, dtype=np.float32)) == []
    assert speech_segments(_silence(2.0)) == []             # -80 dBFS noise


def test_speech_segments_bridges_short_gaps_and_splits_long_speech():
    bridged = speech_segments(np.concatenate([_silence(5.0), _tone(1.0), _silence(0.2), _tone(1.0), _silence(3.0)]))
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
    sf.write(wav, np.concatenate([_silence(0.5), _tone(1.5), _silence(1.0), _tone(2.0, 330.0), _silence(4.5)]), SR)
    mp4 = str(tmp_path / "talk.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=9.5", "-i", wav,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", mp4], check=True)

    out = str(tmp_path / "out.json")
    r = predict_video.main([mp4, "--model", ckpt, "--device", "cpu", "--json", out, "--csv", str(tmp_path / "out.csv")])
    assert len(r["segments"]) == 2 and r["overall"]["emotion"] in LABELS
    for s in r["segments"]:
        assert abs(sum(s["probs"].values()) - 1.0) < 0.01 and s["emotion"] in LABELS
    assert json.load(open(out))["segments"][0]["start"] == r["segments"][0]["start"]
    assert open(tmp_path / "out.csv").read().splitlines()[0] == "start,end,emotion,confidence," + ",".join(LABELS)


def test_srt_cues_have_timestamps_and_emotions():
    from mtkd4ser.inference import to_srt
    segs = [{"start": 0.03, "end": 5.52, "emotion": "anger", "confidence": 0.997},
            {"start": 66.7, "end": 72.42, "emotion": "neutral", "confidence": 0.98}]
    srt = to_srt(segs).split("\n")
    assert srt[:3] == ["1", "00:00:00,030 --> 00:00:05,520", '0:00.0–0:05.5  <font color="#FF6B5B">Anger</font> (100%)']
    assert srt[5] == "00:01:06,700 --> 00:01:12,420"
    assert to_srt(segs, show_time=False, colour=False).split("\n")[2] == "Anger (100%)"


def _streams(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return sorted(set(r.stdout.split()))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_subtitled_outputs(tmp_path):
    import soundfile as sf
    import torch

    from mtkd4ser.inference import write_subtitled_video
    from mtkd4ser.models import build_model
    import predict_video

    backbone = str(tmp_path / "tiny")
    _make_tiny_backbone(backbone)
    m = build_model(backbone, None, "cpu")
    ckpt = str(tmp_path / "model.pth")
    torch.save({"model_state_dict": m.model.state_dict(), "model_config": m.model_config}, ckpt)
    wav = str(tmp_path / "talk.wav")
    sf.write(wav, np.concatenate([_silence(0.5), _tone(1.5), _silence(1.0), _tone(2.0, 330.0), _silence(4.5)]), SR)
    mp4 = str(tmp_path / "talk.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=9.5", "-i", wav,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", mp4], check=True)

    # video input, --subtitles shortcut: .srt with one cue per segment + an MP4, both in --out-dir
    outs = tmp_path / "outputs"
    r = predict_video.main([mp4, "--model", ckpt, "--device", "cpu", "--subtitles", "--out-dir", str(outs),
                            "--json", "talk.json"])
    srt = open(outs / "talk_emotions.srt", encoding="utf-8").read()
    assert srt.count(" --> ") == len(r["segments"]) == 2 and "(" in srt and "–" in srt
    assert _streams(str(outs / "talk_emotions.mp4")) == ["audio", "video"]
    assert (outs / "talk.json").is_file()                   # a bare name lands in --out-dir
    assert not (tmp_path / "talk_emotions.srt").exists()    # nothing next to the input

    # audio-only input still gets a video (plain picture); a path with a folder is used as given
    out = str(tmp_path / "elsewhere" / "from_audio.mp4")
    predict_video.main([wav, "--model", ckpt, "--device", "cpu", "--video-out", out, "--out-dir", str(outs)])
    assert _streams(out) == ["audio", "video"]

    # no libass: a soft subtitle track instead of burned-in text
    soft = str(tmp_path / "soft.mp4")
    assert write_subtitled_video(mp4, srt, soft, burn=False) == "soft"
    assert _streams(soft) == ["audio", "subtitle", "video"]


def test_short_clip_with_a_one_word_reply_is_kept_but_a_click_is_not():
    """28 of 1085 IEMOCAP test clips ("yeah", "okay") have a 0.21 s loud core."""
    word = np.concatenate([_silence(0.6, 0.02), _tone(0.21), _silence(0.6, 0.02)])
    assert speech_segments(word) == [(0.0, len(word) / SR)]
    click = np.concatenate([_silence(0.6, 0.02), _tone(0.03), _silence(0.6, 0.02)])
    assert speech_segments(click) == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_audio_with_cover_art_becomes_a_still_picture_video(tmp_path):
    """Regression: an MP3 whose album/thumbnail art shows up as an attached_pic 'video' stream
    made ffmpeg fail ("Could not find tag for codec h264 ... not supported in container")."""
    import soundfile as sf

    from mtkd4ser.inference import video_streams, write_subtitled_video
    wav, png, mp3 = str(tmp_path / "a.wav"), str(tmp_path / "cover.png"), str(tmp_path / "song.mp3")
    sf.write(wav, np.concatenate([_tone(1.5), _silence(0.5)]), SR)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=480x360", "-frames:v", "1", png], check=True)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav, "-i", png, "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame",
                        "-c:v", "mjpeg", "-disposition:v:0", "attached_pic", mp3], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"this ffmpeg cannot write MP3 with cover art: {r.stderr[-200:]}")
    assert video_streams(mp3) == ([], [1])                  # cover art is not a real video stream
    out = str(tmp_path / "song_emotions.mp4")
    srt = "1\n00:00:00,000 --> 00:00:01,500\nHappiness (90%)\n"
    write_subtitled_video(mp3, srt, out)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,height", "-of", "csv=p=0", out],
                           capture_output=True, text=True).stdout
    assert "h264,video,720" in probe and "aac,audio" in probe
