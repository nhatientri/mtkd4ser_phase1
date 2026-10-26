"""
inference.py – emotion recognition on any video or audio file with a trained checkpoint.

    audio = load_audio("talk.mp4")                      # ffmpeg → 16 kHz mono float32
    segs = speech_segments(audio)                       # [(start_s, end_s), ...]
    pred = EmotionPredictor("checkpoints/…/cv_f1_MTKD.pth")
    result = pred.predict(audio, segs)                  # timeline + overall emotion
    srt = to_srt(result["segments"])                    # subtitles: "0:06.7–0:12.4  Neutral (98%)"
    write_subtitled_video("talk.mp4", srt, "talk_emotions.mp4")   # subtitles burned into the picture

The models are speech-only: they hear the voice, not the picture. They were trained on
utterances of a few seconds (IEMOCAP, CaFE), so long speech is cut into pieces of at most
`max_len` seconds, and the overall emotion is the duration-weighted mean of the pieces.
"""

import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from .constants import LABELS, SAMPLING_RATE
from .models import load_model_from_checkpoint


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def load_audio(path: str, sr: int = SAMPLING_RATE) -> np.ndarray:
    """Decode the first audio stream of any ffmpeg-readable file to mono float32 at `sr`."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found: install it (macOS: brew install ffmpeg; Ubuntu: apt install ffmpeg)")
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read {path!r}: {r.stderr.decode(errors='replace').strip()}")
    audio = np.frombuffer(r.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"{path!r} has no audio stream")
    return audio.copy()


def speech_segments(audio: np.ndarray, sr: int = SAMPLING_RATE, *, frame_s: float = 0.03,
                    min_speech_s: float = 0.25, min_silence_s: float = 0.4, pad_s: float = 0.25,
                    max_len_s: float = 8.0, floor_db: float = 12.0, peak_db: float = 45.0,
                    silence_dbfs: float = -60.0, min_short_s: float = 0.08) -> list[tuple[float, float]]:
    """
    Energy-based speech detection. A frame is speech when its level is `floor_db` above the
    quiet floor (10th percentile) and within `peak_db` of the loudest frame; frames within 10 dB
    of the loudest always count, so audio with no pauses (the floor is speech too) still yields
    speech. Gaps shorter than `min_silence_s` are bridged and loud cores shorter than
    `min_speech_s` dropped (clicks); each kept piece is padded by `pad_s` on both sides, because
    word onsets and endings are quieter than their peak.

    A file no longer than `max_len_s` is one utterance: if any sound lasts `min_short_s` (a short
    word such as "yeah" has a 0.2 s loud core), the whole file is returned, as the models were
    trained and tested (whole IEMOCAP / CaFE clips, quiet edges included).
    Longer speech is split into equal parts of at most `max_len_s`. Nothing above
    `silence_dbfs` = no speech.
    """
    hop = max(int(frame_s * sr), 1)
    n = len(audio) // hop
    if n == 0:
        return []
    frames = audio[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-8)
    if db.max() < silence_dbfs:
        return []
    thr = min(max(np.percentile(db, 10) + floor_db, db.max() - peak_db), db.max() - 10.0)
    active = db > thr

    runs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, n])

    merged = []
    for s, e in runs:
        if merged and (s - merged[-1][1]) * frame_s < min_silence_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    dur = len(audio) / sr
    if dur <= max_len_s:
        return [(0.0, float(dur))] if any((e - s) * hop / sr >= min_short_s for s, e in merged) else []
    kept = [(s * hop / sr, e * hop / sr) for s, e in merged if (e - s) * hop / sr >= min_speech_s]
    if not kept:
        return []

    padded = []
    for t0, t1 in kept:
        t0, t1 = max(0.0, t0 - pad_s), min(dur, t1 + pad_s)
        if padded and t0 <= padded[-1][1]:
            padded[-1][1] = t1
        else:
            padded.append([t0, t1])

    out = []
    for t0, t1 in padded:
        parts = int(np.ceil((t1 - t0) / max_len_s))
        edges = np.linspace(t0, t1, parts + 1)
        out += [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]
    return out


def fixed_segments(audio: np.ndarray, sr: int = SAMPLING_RATE, window_s: float = 4.0,
                   hop_s: float | None = None) -> list[tuple[float, float]]:
    """Back-to-back (or overlapping, with hop_s < window_s) windows over the whole file."""
    dur, hop_s = len(audio) / sr, hop_s or window_s
    starts = np.arange(0.0, max(dur - 0.5, 0.0) + 1e-9, hop_s)
    return [(float(s), float(min(s + window_s, dur))) for s in starts if min(s + window_s, dur) - s >= 0.5]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EmotionPredictor:
    def __init__(self, checkpoint: str, device: str = "auto", batch_size: int = 8):
        self.device = pick_device(device)
        self.model, ckpt = load_model_from_checkpoint(checkpoint, self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.model_config = self.model.model_config
        self.trained_on = {k: (ckpt.get("config") or {}).get(k) for k in ("PARADIGM", "LINGUALITY", "SESSION", "CAFE_FOLD")}

    @torch.no_grad()
    def probabilities(self, clips: list[np.ndarray]) -> np.ndarray:
        """(N, 4) softmax probabilities, in constants.LABELS order."""
        out = []
        for i in range(0, len(clips), self.batch_size):
            batch = clips[i:i + self.batch_size]
            lengths = torch.tensor([len(c) for c in batch])
            x = torch.zeros(len(batch), int(lengths.max()))
            for j, c in enumerate(batch):
                x[j, : len(c)] = torch.as_tensor(c)
            mask = (torch.arange(x.shape[1])[None, :] < lengths[:, None]).long()
            logits = self.model(x.to(self.device), mask.to(self.device))
            out.append(logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def predict(self, audio: np.ndarray, segments: list[tuple[float, float]], sr: int = SAMPLING_RATE) -> dict:
        clips = [audio[int(s * sr): int(e * sr)] for s, e in segments]
        probs = self.probabilities(clips)
        timeline = [{"start": round(s, 2), "end": round(e, 2), "emotion": LABELS[int(p.argmax())],
                     "confidence": round(float(p.max()), 3), "probs": {l: round(float(v), 3) for l, v in zip(LABELS, p)}}
                    for (s, e), p in zip(segments, probs)]
        durations = np.array([e - s for s, e in segments])
        if len(timeline):
            mean = (probs * durations[:, None]).sum(0) / durations.sum()
            share = {l: round(float(durations[probs.argmax(1) == i].sum() / durations.sum()), 3) for i, l in enumerate(LABELS)}
            overall = {"emotion": LABELS[int(mean.argmax())], "probs": {l: round(float(v), 3) for l, v in zip(LABELS, mean)},
                       "share_of_speech": share}
        else:
            overall = {"emotion": None, "probs": {}, "share_of_speech": {}}
        return {"duration_s": round(len(audio) / sr, 2), "speech_s": round(float(durations.sum()), 2) if len(timeline) else 0.0,
                "segments": timeline, "overall": overall,
                "model": {"checkpoint_config": self.trained_on, **self.model_config}}


# ---------------------------------------------------------------------------
# Subtitles
# ---------------------------------------------------------------------------

# One colour per emotion in the subtitles; the emotion word is always written too.
EMOTION_COLOURS = {"anger": "#FF6B5B", "happiness": "#FFD166", "neutral": "#E6E8EB", "sadness": "#8AB4FF"}


def clock(t: float) -> str:
    """Seconds → m:ss.s (the timeline's format)."""
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def subtitle_text(seg: dict, show_time: bool = True, colour: bool = True) -> str:
    """'0:06.7–0:12.4  Neutral (98%)' for one timeline segment."""
    word = seg["emotion"].capitalize()
    if colour:
        word = f'<font color="{EMOTION_COLOURS.get(seg["emotion"], "#FFFFFF")}">{word}</font>'
    text = f"{word} ({seg['confidence']:.0%})"
    return f"{clock(seg['start'])}–{clock(seg['end'])}  {text}" if show_time else text


def to_srt(segments: list[dict], show_time: bool = True, colour: bool = True) -> str:
    """SubRip subtitles: one cue per speech segment, shown while that segment plays."""
    cues = [f"{i}\n{_srt_time(s['start'])} --> {_srt_time(s['end'])}\n{subtitle_text(s, show_time, colour)}\n"
            for i, s in enumerate(segments, 1)]
    return "\n".join(cues)


def _ffmpeg(*names):
    tools = [shutil.which(n) for n in names]
    if not all(tools):
        raise RuntimeError("ffmpeg/ffprobe not found: install ffmpeg (macOS: brew install ffmpeg)")
    return tools


def video_streams(path: str) -> tuple[list[int], list[int]]:
    """(real video stream indices, cover-art stream indices). An MP3/M4A's album or thumbnail art
    shows up as a 'video' stream flagged attached_pic: it is one still image, not a picture track."""
    (ffprobe,) = _ffmpeg("ffprobe")
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v", "-show_entries",
                        "stream=index:stream_disposition=attached_pic", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    real, cover = [], []
    for line in r.stdout.split():
        idx, attached = (line.split(",") + ["0"])[:2]
        (cover if attached.strip() == "1" else real).append(int(idx))
    return real, cover


def has_video_stream(path: str) -> bool:
    """True when the file has a real video track (cover art does not count)."""
    return bool(video_streams(path)[0])


def can_burn_subtitles() -> bool:
    """True when this ffmpeg has the libass `subtitles` filter."""
    (ffmpeg,) = _ffmpeg("ffmpeg")
    r = subprocess.run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True)
    return " subtitles " in r.stdout


def write_subtitled_video(input_path: str, srt_text: str, output_path: str, burn: bool | None = None) -> str:
    """
    Write `output_path` (MP4): the input's picture and sound with the subtitles. `burn=None` burns
    them into the picture when ffmpeg has libass, else adds a soft subtitle track (players can
    toggle it). Audio with cover art (MP3/M4A) gets that image as a still picture, scaled to 720p;
    audio without any gets a plain dark picture. Returns "burned" or "soft".
    """
    (ffmpeg,) = _ffmpeg("ffmpeg")
    burn = can_burn_subtitles() if burn is None else burn
    real, cover = video_streams(input_path)
    src, out = os.path.abspath(input_path), os.path.abspath(output_path)
    base = [ffmpeg, "-nostdin", "-y", "-v", "error"]
    with tempfile.TemporaryDirectory() as tmp:          # the filter reads subs.srt from cwd: no path escaping
        with open(os.path.join(tmp, "subs.srt"), "w", encoding="utf-8") as f:
            f.write(srt_text)
        scale = []                                       # filters before the subtitles
        if real:
            cmd = [*base, "-i", src]
            maps = ["-map", f"0:{real[0]}", "-map", "0:a:0?"]
        elif cover:
            grab = subprocess.run([*base, "-i", src, "-map", f"0:{cover[0]}", "-frames:v", "1", "cover.png"],
                                  cwd=tmp, capture_output=True, text=True)
            if grab.returncode != 0:
                cover = []
        if not real and cover:
            cmd = [*base, "-loop", "1", "-framerate", "25", "-i", "cover.png", "-i", src]
            maps = ["-map", "0:v:0", "-map", "1:a:0", "-shortest"]
            scale = ["scale=-2:720"]                     # keep the aspect ratio, even width
        elif not real:
            cmd = [*base, "-f", "lavfi", "-i", "color=c=0x1B2433:s=1280x720:r=25", "-i", src]
            maps = ["-map", "0:v:0", "-map", "1:a:0", "-shortest"]
        encode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
        if burn:
            style = "FontName=Arial,FontSize=20,Bold=1,Outline=2,Shadow=0,MarginV=36"
            cmd += [*maps, "-vf", ",".join([*scale, f"subtitles=subs.srt:force_style='{style}'"]),
                    *encode, "-c:a", "aac", "-b:a", "160k"]
        else:
            cmd += ["-i", "subs.srt", *maps, "-map", f"{1 if real else 2}:0",
                    *(["-c:v", "copy"] if real else ([*(["-vf", scale[0]] if scale else []), *encode])),
                    "-c:a", "aac", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "title=Emotion"]
        cmd += ["-disposition:v:0", "default", "-movflags", "+faststart", out]
        r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg could not write {output_path!r}: {r.stderr.strip()[-2000:]}")
    return "burned" if burn else "soft"
