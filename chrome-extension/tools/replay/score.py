"""
Score a replay run (EVALUATION.md). Reads truth.json, offline.json and entries.json from --track.

Scoring rules, the same for every run:
- A window is assigned to the segment it overlaps most (track time = session time - offset).
- Clip prediction (replay) = argmax of the mean calibrated per-window probabilities of the windows
  assigned to that clip that ran the model. Clip prediction (offline) = argmax of the same
  checkpoint on the same clip, cropped to <= 6 s. Both give UR over the same clips.
- Coverage = share of the speech windows the panel labelled (state "emotion"); displayed accuracy
  is measured on those.
- False speech = windows that lie entirely inside a music or silence segment but were sent to the
  model (any state other than "no-speech" or "skipped").
- Label delay = time from a clip's start until the panel first shows its true label (clips where
  that happens); "never" counts clips where it doesn't.
- Skipped = windows dropped because the model was still busy.
- Parity verdict (`within_target`) needs ALL clips to have produced model output, and the checkpoint
  Chrome actually ran (entries.json) to be the one the track was built for (truth.json). Otherwise it
  is false, whatever the UR gap on the clips that were scored.

  python chrome-extension/tools/replay/score.py --track /tmp/replay_dev
"""

import argparse
import json
from pathlib import Path

import numpy as np

LABELS = ["anger", "happiness", "neutral", "sadness"]
TARGET_PP = 2.0


def macro_recall(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    classes = np.unique(true)
    return float(np.mean([(pred[true == c] == c).mean() for c in classes])) if len(classes) else float("nan")


def score(track: Path) -> dict:
    truth = json.loads((track / "truth.json").read_text())
    offline = {o["id"]: o for o in json.loads((track / "offline.json").read_text())}
    run = json.loads((track / "entries.json").read_text())
    segs, offset = truth["segments"], run["offset"]

    def assign(e):
        a, b = e["start"] - offset, e["end"] - offset
        overlaps = [max(0.0, min(b, s["end"]) - max(a, s["start"])) for s in segs]
        k = int(np.argmax(overlaps))
        inside = overlaps[k] >= (b - a) - 1e-6
        return segs[k], overlaps[k], inside

    per_clip = {i: [] for i in offline}
    speech_windows = labelled = labelled_ok = 0
    false_speech = {"music": [0, 0], "silence": [0, 0]}  # [false, total] over windows fully inside
    first_correct = {}
    skipped = sum(e["state"] == "skipped" for e in run["entries"])
    for e in run["entries"]:
        seg, overlap, inside = assign(e)
        if seg["kind"] in false_speech and inside:
            false_speech[seg["kind"]][1] += 1
            false_speech[seg["kind"]][0] += e["state"] not in ("no-speech", "skipped")
        if seg["kind"] != "speech" or overlap < 1.0:
            continue
        speech_windows += 1
        if e["raw"]:
            per_clip[seg["id"]].append(e["raw"])
        if e["state"] == "emotion":
            labelled += 1
            labelled_ok += e["label"] == seg["label"]
            if e["label"] == seg["label"] and seg["id"] not in first_correct:
                first_correct[seg["id"]] = (e["end"] - offset) - seg["start"]

    ids = sorted(offline)
    true = [LABELS.index(offline[i]["label"]) for i in ids]
    off_pred = [int(np.argmax(offline[i]["probs"])) for i in ids]
    scored = [i for i in ids if per_clip[i]]
    rep_pred = {i: int(np.argmax(np.mean(per_clip[i], axis=0))) for i in scored}
    t_sc = [LABELS.index(offline[i]["label"]) for i in scored]
    langs = sorted({offline[i]["language"] for i in ids})
    ur_off_all = macro_recall(off_pred, true)
    ur_off = macro_recall([off_pred[ids.index(i)] for i in scored], t_sc)
    ur_rep = macro_recall([rep_pred[i] for i in scored], t_sc)
    delays = sorted(first_correct.values())
    expected = truth.get("checkpoint")
    ran = ((run.get("model") or {}).get("model") or {}).get("checkpoint")
    checkpoint_ok = ran is not None and ran == expected
    all_scored = len(scored) == len(ids) > 0
    gap_ok = abs(100 * (ur_off - ur_rep)) <= TARGET_PP if scored else False
    return {
        "run": {"backend": run.get("backend"), "chrome": run.get("chrome"), "checkpoint_expected": expected,
                "checkpoint_ran": ran, "checkpoint_match": checkpoint_ok,
                "source": truth.get("source"), "panel_errors": len(run.get("panelErrors", []))},
        "clips": len(ids), "clips_with_model_windows": len(scored), "clips_missing": len(ids) - len(scored),
        "UR_offline_all_clips": round(ur_off_all, 4),
        "UR_offline_same_clips": round(ur_off, 4), "UR_replay": round(ur_rep, 4),
        "UR_gap_pp": round(100 * (ur_off - ur_rep), 2), "UR_gap_within_2pp": gap_ok,
        "within_target": gap_ok and all_scored and checkpoint_ok,
        "UR_replay_by_language": {l: round(macro_recall(
            [rep_pred[i] for i in scored if offline[i]["language"] == l],
            [LABELS.index(offline[i]["label"]) for i in scored if offline[i]["language"] == l]), 4) for l in langs},
        "replay_offline_agreement": round(float(np.mean([rep_pred[i] == off_pred[ids.index(i)] for i in scored])), 4)
        if scored else None,
        "speech_windows": speech_windows, "coverage": round(labelled / speech_windows, 4) if speech_windows else None,
        "displayed_accuracy": round(labelled_ok / labelled, 4) if labelled else None,
        "false_speech": {k: {"rate": round(v[0] / v[1], 4) if v[1] else None, "windows": v[1]}
                         for k, v in false_speech.items()},
        "label_delay_s": {"median": round(float(np.median(delays)), 2) if delays else None,
                          "p90": round(float(np.percentile(delays, 90)), 2) if delays else None,
                          "clips_never_shown": len(ids) - len(delays)},
        "skipped_windows": skipped, "windows": len(run["entries"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", type=Path, required=True)
    args = ap.parse_args(argv)
    report = score(args.track)
    (args.track / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
