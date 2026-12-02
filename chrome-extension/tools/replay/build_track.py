"""
Build a labelled replay track for the extension's Phase 4 evaluation (chrome-extension/EVALUATION.md).

Each speech clip is its own segment, followed by silence. Optional non-speech segments (synthetic
music-like audio) measure false speech detections. Writes, to --out:
  track.wav     16 kHz mono, played in a Chrome tab by replay.mjs
  truth.json    segments: start/end (s), kind (speech | music | silence), label, language, clip id
  offline.json  the same checkpoint's probabilities for every speech clip, computed offline the way
                the extension feeds the model (centre-cropped to <= 6 s, never padded), for the
                like-for-like comparison in score.py
  index.html    the page replay.mjs opens

Sources:
  --split dev|test   clips from the checkpoint's own fold (balanced per class and language).
                     Use dev while developing; test only for the final, frozen run.
  --clips list.csv   your own labelled audio (columns: path,label,language[,start,end]), e.g. web clips.

Run from the repo root:
  python chrome-extension/tools/replay/build_track.py --split dev --per-class 5 --out /tmp/replay_dev
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import export_extension_model as ex  # noqa: E402
from mtkd4ser.constants import LABELS, SAMPLING_RATE  # noqa: E402

LANG_NAME = {0: "EN", 2: "FR"}


def synthetic_music(seconds: float, rng) -> np.ndarray:
    """Chords with harmonics plus a drum-like pulse: steady, loud, not speech. A crude proxy only;
    real music beds should come from --clips."""
    t = np.arange(int(seconds * SAMPLING_RATE)) / SAMPLING_RATE
    out = np.zeros_like(t)
    roots = rng.choice([110.0, 130.8, 146.8, 164.8, 196.0], size=int(np.ceil(seconds / 2)))
    for k, root in enumerate(roots):
        m = (t >= 2 * k) & (t < 2 * k + 2)
        for ratio in (1, 1.25, 1.5, 2):
            for h in (1, 2, 3):
                out[m] += np.sin(2 * np.pi * root * ratio * h * t[m]) / (h * 4)
    beat = (np.sin(2 * np.pi * 2 * t) > 0.95).astype(float) * rng.standard_normal(len(t)) * 0.5
    out = out + beat
    return (0.5 * out / np.abs(out).max()).astype(np.float32)


def clips_from_split(split: str, per_class: int, min_s: float, max_s: float, seed: int, checkpoint: Path):
    from mtkd4ser.checkpoints import load_checkpoint
    from mtkd4ser.data import load_task_dataset, prepare_features
    cfg = load_checkpoint(str(checkpoint), "cpu").get("config") or {}
    raw = load_task_dataset(cfg.get("LINGUALITY", "Multilingual"), cfg.get("LANGUAGE", "EN"),
                            int(cfg.get("SESSION", 1)), int(cfg.get("CAFE_FOLD", 1)), cfg.get("HF_DATASET_REPO"))
    ds = prepare_features({split: raw[split]}, max_duration=20.0)[split]
    audio = [np.asarray(x, dtype=np.float32) for x in ds["input_values"]]
    labels, langs = np.asarray(ds["label"]), np.asarray(ds["language_id"])
    rng = np.random.default_rng(seed)
    picked = []
    for lang in sorted(set(langs.tolist())):
        for lab in range(len(LABELS)):
            idx = [i for i in np.where((labels == lab) & (langs == lang))[0]
                   if min_s <= len(audio[i]) / SAMPLING_RATE <= max_s]
            for i in rng.choice(idx, size=min(per_class, len(idx)), replace=False):
                picked.append({"audio": audio[i], "label": LABELS[lab], "language": LANG_NAME[int(lang)],
                               "source": f"{split}:{int(i)}"})
    rng.shuffle(picked)
    return picked


def clips_from_csv(path: Path):
    from mtkd4ser.inference import load_audio
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] not in LABELS:
                raise ValueError(f"{row['path']}: label must be one of {LABELS}")
            audio = load_audio(row["path"])
            if row.get("start") or row.get("end"):
                a = int(float(row.get("start") or 0) * SAMPLING_RATE)
                b = int(float(row["end"]) * SAMPLING_RATE) if row.get("end") else len(audio)
                audio = audio[a:b]
            out.append({"audio": audio, "label": row["label"], "language": row.get("language", "?"),
                        "source": row["path"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", choices=["dev", "test"])
    src.add_argument("--clips", type=Path)
    ap.add_argument("--model", type=Path, default=ex.DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=5, help="clips per class and language (--split)")
    ap.add_argument("--min-s", type=float, default=2.5)
    ap.add_argument("--max-s", type=float, default=8.0)
    ap.add_argument("--gap", type=float, default=4.0, help="silence after each segment (s)")
    ap.add_argument("--music", type=int, default=4, help="synthetic music-like segments (0 = none)")
    ap.add_argument("--music-s", type=float, default=16.0,
                    help="long enough for several 6 s windows to lie entirely inside music")
    ap.add_argument("--long-gap", type=float, default=10.0,
                    help="silence after each music segment, long enough for windows entirely inside silence")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import soundfile as sf
    import torch
    from mtkd4ser.models import load_model_from_checkpoint

    clips = (clips_from_split(args.split, args.per_class, args.min_s, args.max_s, args.seed, args.model)
             if args.split else clips_from_csv(args.clips))
    rng = np.random.default_rng(args.seed + 1)
    segments = [{"kind": "speech", **c} for c in clips]
    for k in range(args.music):  # spread the music segments through the track
        segments.insert(int((k + 0.5) * len(segments) / max(args.music, 1)) + k,
                        {"kind": "music", "audio": synthetic_music(args.music_s, rng), "label": None,
                         "language": None, "source": "synthetic"})

    model, _ = load_model_from_checkpoint(str(args.model), "cpu")
    model.eval()
    meta_path = args.model.with_name(f"{args.model.stem}_meta.json")
    temperature = json.loads(meta_path.read_text())["temperature"] if meta_path.is_file() else 1.0

    parts, truth, offline, t = [], [], [], 0.0
    lead = np.zeros(2 * SAMPLING_RATE, np.float32)  # 2 s of silence first
    parts.append(lead)
    truth.append({"kind": "silence", "start": 0.0, "end": 2.0})
    t = 2.0
    for n, seg in enumerate(segments):
        dur = len(seg["audio"]) / SAMPLING_RATE
        entry = {"id": n, "kind": seg["kind"], "start": round(t, 3), "end": round(t + dur, 3),
                 "label": seg["label"], "language": seg["language"], "source": seg["source"]}
        truth.append(entry)
        seg_gap = args.long_gap if seg["kind"] == "music" else args.gap
        parts += [seg["audio"], np.zeros(int(seg_gap * SAMPLING_RATE), np.float32)]
        if seg["kind"] == "speech":
            logits = ex.torch_logits(model, [ex.to_window(seg["audio"])])
            offline.append({"id": n, "label": seg["label"], "language": seg["language"],
                            "probs": ex.softmax(logits, temperature)[0].round(5).tolist()})
        t += dur
        truth.append({"kind": "silence", "start": round(t, 3), "end": round(t + seg_gap, 3)})
        t += seg_gap

    track = np.concatenate(parts)
    peak = np.abs(track).max()
    track = 0.9 * track / peak if peak > 0 else track
    args.out.mkdir(parents=True, exist_ok=True)
    sf.write(args.out / "track.wav", track, SAMPLING_RATE)
    (args.out / "truth.json").write_text(json.dumps(
        {"duration": round(t, 3), "checkpoint": args.model.name, "temperature": temperature,
         "source": args.split or str(args.clips), "segments": truth}, indent=1))
    (args.out / "offline.json").write_text(json.dumps(offline, indent=1))
    (args.out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>replay</title><audio id="a" src="track.wav" controls></audio>')
    n_speech = sum(s["kind"] == "speech" for s in segments)
    print(f"{args.out}/track.wav: {t:.1f} s, {n_speech} speech clips, {args.music} music segments")


if __name__ == "__main__":
    main()
