"""
predict_video.py – which emotion does the speech in a video (or audio file) carry?

    python predict_video.py talk.mp4
    python predict_video.py talk.mp4 --json talk_emotions.json --csv talk_emotions.csv
    python predict_video.py clip.wav --segment fixed --window 4
    python predict_video.py talk.mp4 --model checkpoints/models/ckpt/cv_f1_MTKD.pth --device cpu

Prints a timeline (one row per speech segment) and the overall emotion: the duration-weighted
mean of the segment probabilities. 4 classes: anger, happiness, neutral, sadness. The model
hears the voice only, and was trained on English (IEMOCAP) and French (CaFE) speech.

Default model: $MTKD_MODEL, else checkpoints/models/ckpt/cv_f1_MTKD.pth (the multilingual
DistilHuBERT student). Get it from Kaggle with
    kaggle kernels output ngnghung/mtkd4ser-cv-f1 -p checkpoints/models --file-pattern 'cv_f1_MTKD\\.pth$'
Any checkpoint written by main.py works (a teacher too), or a W&B artifact reference.
"""

import argparse
import csv
import json
import os
import sys

from mtkd4ser.checkpoints import resolve_checkpoint
from mtkd4ser.constants import LABELS
from mtkd4ser.inference import EmotionPredictor, fixed_segments, load_audio, speech_segments

DEFAULT_MODEL = os.environ.get("MTKD_MODEL", os.path.join("checkpoints", "models", "ckpt", "cv_f1_MTKD.pth"))


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main(argv=None):
    p = argparse.ArgumentParser(description="Speech emotion recognition on a video or audio file.")
    p.add_argument("input", help="video or audio file (anything ffmpeg reads)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="checkpoint path or W&B artifact")
    p.add_argument("--segment", choices=["vad", "fixed"], default="vad", help="speech detection or fixed windows")
    p.add_argument("--window", type=float, default=4.0, help="window length in seconds (--segment fixed)")
    p.add_argument("--max_len", type=float, default=8.0, help="longest speech segment in seconds (--segment vad)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--json", help="write the full result (timeline + overall) to this JSON file")
    p.add_argument("--csv", help="write the timeline to this CSV file")
    a = p.parse_args(argv)
    # HF prints a load report (the classifier "newly initialized") before the checkpoint replaces those weights
    import transformers
    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()

    model = a.model
    if not os.path.isfile(model):            # not a local file: maybe a W&B artifact reference
        try:
            model = resolve_checkpoint(a.model, save_dir=os.path.dirname(a.model) or ".")
        except Exception as e:
            print(f"[warn] W&B lookup failed: {e}")
            model = None
    if not model or not os.path.isfile(model):
        sys.exit(f"Model checkpoint not found: {a.model}\n" + __doc__.split("Default model:")[1])

    audio = load_audio(a.input)
    segs = (fixed_segments(audio, window_s=a.window) if a.segment == "fixed"
            else speech_segments(audio, max_len_s=a.max_len))
    if not segs:
        sys.exit(f"No speech found in {a.input} ({len(audio) / 16000:.1f} s of audio).")

    pred = EmotionPredictor(model, device=a.device)
    r = pred.predict(audio, segs)
    r["input"] = a.input

    print(f"{a.input}: {_clock(r['duration_s'])} of audio, {_clock(r['speech_s'])} of speech in "
          f"{len(r['segments'])} segments · model {pred.model_config['backbone']} on {pred.device}")
    head = f"{'start':>7} {'end':>7}  {'emotion':<10} {'conf':>5}  " + " ".join(f"{l[:5]:>5}" for l in LABELS)
    print(head)
    for s in r["segments"]:
        print(f"{_clock(s['start']):>7} {_clock(s['end']):>7}  {s['emotion']:<10} {s['confidence']:>5.2f}  "
              + " ".join(f"{s['probs'][l]:>5.2f}" for l in LABELS))
    o = r["overall"]
    mix = ", ".join(f"{l} {o['share_of_speech'][l]:.0%}" for l in sorted(LABELS, key=lambda l: -o["share_of_speech"][l]))
    print(f"\nOverall: {o['emotion']} (mean probability {o['probs'][o['emotion']]:.2f}) · share of speech: {mix}")

    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=2)
        print(f"[json] {a.json}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start", "end", "emotion", "confidence", *LABELS])
            for s in r["segments"]:
                w.writerow([s["start"], s["end"], s["emotion"], s["confidence"], *(s["probs"][l] for l in LABELS)])
        print(f"[csv] {a.csv}")
    return r


if __name__ == "__main__":
    main()
