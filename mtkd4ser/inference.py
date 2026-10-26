"""
inference.py – emotion recognition on any video or audio file with a trained checkpoint.

    audio = load_audio("talk.mp4")                      # ffmpeg → 16 kHz mono float32
    segs = speech_segments(audio)                       # [(start_s, end_s), ...]
    pred = EmotionPredictor("checkpoints/…/cv_f1_MTKD.pth")
    result = pred.predict(audio, segs)                  # timeline + overall emotion

The models are speech-only: they hear the voice, not the picture. They were trained on
utterances of a few seconds (IEMOCAP, CaFE), so long speech is cut into pieces of at most
`max_len` seconds, and the overall emotion is the duration-weighted mean of the pieces.
"""

import shutil
import subprocess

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
                    min_speech_s: float = 0.5, min_silence_s: float = 0.4, max_len_s: float = 8.0,
                    floor_db: float = 12.0, peak_db: float = 45.0) -> list[tuple[float, float]]:
    """
    Energy-based speech detection: a frame is speech when its level is `floor_db` above the
    quiet floor (10th percentile) and within `peak_db` of the loudest frame; frames within 10 dB
    of the loudest always count, so audio with no pauses (the floor is speech too) still
    yields speech. Gaps shorter than
    `min_silence_s` are bridged, pieces shorter than `min_speech_s` dropped, and pieces longer
    than `max_len_s` split into equal parts.
    """
    hop = max(int(frame_s * sr), 1)
    n = len(audio) // hop
    if n == 0:
        return []
    frames = audio[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-8)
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

    out = []
    for s, e in merged:
        t0, t1 = s * hop / sr, e * hop / sr
        if t1 - t0 < min_speech_s:
            continue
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
