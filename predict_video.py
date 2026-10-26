"""
predict_video.py – which emotion does the speech in a video (or audio file) carry?

    python predict_video.py talk.mp4
    python predict_video.py talk.mp4 --json talk_emotions.json --csv talk_emotions.csv
    python predict_video.py talk.mp4 --subtitles      # outputs/talk_emotions.srt + outputs/talk_emotions.mp4
    python predict_video.py talk.mp4 --srt talk.srt --video-out talk_subtitled.mp4
    python predict_video.py talk.mp4 --subtitles --out-dir ~/Desktop/emotions
    python predict_video.py clip.wav --segment fixed --window 4
    python predict_video.py talk.mp4 --model checkpoints/models/ckpt/cv_f1_MTKD.pth --device cpu

Prints a timeline (one row per speech segment) and the overall emotion: the duration-weighted
mean of the segment probabilities. 4 classes: anger, happiness, neutral, sadness. The model
hears the voice only, and was trained on English (IEMOCAP) and French (CaFE) speech.

Output files go to the outputs/ folder at the repo root (--out-dir or $MTKD_OUT_DIR to change it;
it is created when needed). A bare file name given to --json/--csv/--srt/--video-out lands there; a
path that names a folder (./x.json, ~/Desktop/x.mp4) is used as given.

Subtitles: one cue per speech segment, "0:06.7–0:12.4  Neutral (98%)", the emotion word in its
own colour. `--srt` writes a SubRip file; `--video-out` writes an MP4 with them burned into the
picture (a soft, toggleable track when ffmpeg lacks libass; audio-only input gets a plain picture).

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
from mtkd4ser.inference import (EmotionPredictor, clock, fixed_segments, load_audio, speech_segments, to_srt,
                                write_subtitled_video)

DEFAULT_MODEL = os.environ.get("MTKD_MODEL", os.path.join("checkpoints", "models", "ckpt", "cv_f1_MTKD.pth"))
DEFAULT_OUT_DIR = os.environ.get("MTKD_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))


def _output_path(path: str, out_dir: str) -> str:
    """A bare file name goes into out_dir; a path that names a folder is used as given."""
    path = os.path.expanduser(path)
    final = os.path.join(out_dir, path) if not os.path.dirname(path) else path
    os.makedirs(os.path.dirname(os.path.abspath(final)), exist_ok=True)
    return final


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
    p.add_argument("--srt", help="write emotion subtitles (with timestamps) to this .srt file")
    p.add_argument("--video-out", help="write an MP4 with the emotion subtitles burned into the picture")
    p.add_argument("--subtitles", action="store_true",
                   help="shortcut: <input name>_emotions.srt and <input name>_emotions.mp4 in --out-dir")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                   help="folder for output files given as bare names (default: outputs/ at the repo root)")
    p.add_argument("--no-time-in-subtitles", action="store_true", help="subtitle text without the time range")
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

    print(f"{a.input}: {clock(r['duration_s'])} of audio, {clock(r['speech_s'])} of speech in "
          f"{len(r['segments'])} segments · model {pred.model_config['backbone']} on {pred.device}")
    head = f"{'start':>7} {'end':>7}  {'emotion':<10} {'conf':>5}  " + " ".join(f"{l[:5]:>5}" for l in LABELS)
    print(head)
    for s in r["segments"]:
        print(f"{clock(s['start']):>7} {clock(s['end']):>7}  {s['emotion']:<10} {s['confidence']:>5.2f}  "
              + " ".join(f"{s['probs'][l]:>5.2f}" for l in LABELS))
    o = r["overall"]
    mix = ", ".join(f"{l} {o['share_of_speech'][l]:.0%}" for l in sorted(LABELS, key=lambda l: -o["share_of_speech"][l]))
    print(f"\nOverall: {o['emotion']} (mean probability {o['probs'][o['emotion']]:.2f}) · share of speech: {mix}")

    out_dir = os.path.expanduser(a.out_dir)
    if a.subtitles:
        stem = os.path.splitext(os.path.basename(a.input))[0] + "_emotions"
        a.srt, a.video_out = a.srt or stem + ".srt", a.video_out or stem + ".mp4"
    for name in ("json", "csv", "srt", "video_out"):
        if getattr(a, name):
            setattr(a, name, _output_path(getattr(a, name), out_dir))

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
    if a.srt or a.video_out:
        show_time = not a.no_time_in_subtitles
        if a.srt:
            with open(a.srt, "w", encoding="utf-8") as f:
                f.write(to_srt(r["segments"], show_time=show_time))
            print(f"[srt] {a.srt}")
        if a.video_out:
            if os.path.abspath(a.video_out) == os.path.abspath(a.input):
                sys.exit("--video-out must differ from the input file")
            try:
                how = write_subtitled_video(a.input, to_srt(r["segments"], show_time=show_time), a.video_out)
            except RuntimeError as e:
                sys.exit(f"[video] could not write {a.video_out}: the timeline above (and any .srt/.json/.csv) "
                         f"was saved.\n{e}")
            print(f"[video] {a.video_out} (subtitles {'burned into the picture' if how == 'burned' else 'as a soft track'})")
    return r


if __name__ == "__main__":
    main()
