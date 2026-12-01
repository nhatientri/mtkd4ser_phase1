"""Screen inference changes on previously saved label-only development runs.

Run python -m autoresearch.student_decoding from the repository root.
"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from autoresearch.rigor import compare, select_metric
from mtkd4ser.constants import LANG_IDS, NUM_CLASSES

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "autoresearch" / "runs"
DATA = ROOT / "data"


def load_fold(fold):
    batches = ("D002_FT3f", "D002s43") if fold <= 3 else ("B014b_f45", "B015_f45s43")
    records = [
        json.loads((RUNS / batch / "ckpt" / "results" / f"{batch}_FTF{fold}.json").read_text())
        for batch in batches
    ]
    first = records[0]["dev_predictions"]
    truth, lang = np.asarray(first["y_true"]), np.asarray(first["language_id"])
    assert [r["config"]["SEED"] for r in records] == [42, 43]
    assert all(r["config"]["SESSION"] == r["config"]["CAFE_FOLD"] == fold for r in records)
    assert all(
        r["dev_predictions"]["y_true"] == first["y_true"]
        and r["dev_predictions"]["language_id"] == first["language_id"]
        for r in records
    )
    probs = np.asarray([r["dev_predictions"]["probs"] for r in records])
    # The archive rounds probabilities to four decimals. Confirm they still recover
    # the saved argmax, then restore per-utterance normalization before averaging.
    np.testing.assert_array_equal(probs.argmax(axis=-1), [r["dev_predictions"]["y_pred"] for r in records])
    probs /= probs.sum(axis=-1, keepdims=True)
    return records[0]["config"], truth, lang, probs


def train_prior(fold, truth, lang):
    directories = {
        LANG_IDS["en"]: DATA / "en" / "iemocap" / f"session{fold}",
        LANG_IDS["fr"]: DATA / "fr" / "cafe" / "CaFE_splits" / f"fold{fold}",
    }
    counts = np.zeros(NUM_CLASSES, dtype=int)
    for language, directory in directories.items():
        with (directory / "train.csv").open() as source:
            train = list(csv.DictReader(source))
        with (directory / "dev.csv").open() as source:
            dev = list(csv.DictReader(source))
        assert not ({row["speaker_id"] for row in train} & {row["speaker_id"] for row in dev})
        np.testing.assert_array_equal(truth[lang == language], [int(row["label"]) for row in dev])
        counts += np.bincount([int(row["label"]) for row in train], minlength=NUM_CLASSES)
    assert np.all(counts > 0)
    return counts / counts.sum()


def main():
    with TemporaryDirectory(prefix="student-decoding-") as directory:
        outputs = {}
        point = {}
        print("Dev-only inference screen. Five folds, paired seeds 42 and 43.")
        print("Priors use training speakers only. No language metadata is needed at inference.")
        print("Fold  Clips  Train class prior (anger, happiness, neutral, sadness)")
        for fold in range(1, 6):
            cfg, truth, lang, probs = load_fold(fold)
            prior = train_prior(fold, truth, lang)
            print(f"{fold:>4}  {len(truth):>5}  " + ", ".join(f"{x:.2%}" for x in prior))
            ensemble = probs.mean(axis=0)
            arms = {
                "Single model": probs,
                "Single, half prior": probs / np.sqrt(prior),
                "Single, full prior": probs / prior,
                "Two-seed ensemble": ensemble[None, ...],
                "Ensemble, half prior": (ensemble / np.sqrt(prior))[None, ...],
            }
            for name, scores in arms.items():
                metrics = []
                for seed_index, pred in enumerate(scores.argmax(axis=-1)):
                    path = Path(directory) / f"{name}-{fold}-{seed_index}.json"
                    path.write_text(json.dumps({
                        "config": cfg,
                        "dev_predictions": {
                            "y_true": truth.tolist(), "language_id": lang.tolist(), "y_pred": pred.tolist(),
                        },
                    }))
                    outputs.setdefault(name, []).append(path)
                    metrics.append([select_metric(truth, pred, lang)] + [
                        select_metric(truth[lang == lid], pred[lang == lid], lang[lang == lid])
                        for lid in LANG_IDS.values()
                    ] + [np.mean(truth == pred)])
                point.setdefault(name, []).append(np.mean(metrics, axis=0))

        print("\nFold-mean performance and delta against the seed-averaged single-model control")
        print("Arm                      UR     EN UR   FR UR   Accuracy     UR gain [95% CI]       Fold gains")
        for name, values in point.items():
            ur, en, fr, acc = 100 * np.mean(values, axis=0)
            prefix = f"{name:<22} {ur:6.2f}  {en:6.2f}  {fr:6.2f}  {acc:8.2f}"
            if name == "Single model":
                print(prefix)
                continue
            # Condition on both fitted models. The same clips are sampled on both
            # sides, and the ensemble shares its constituent models with the control.
            result = compare(outputs["Single model"], outputs[name], seed_resample=False)
            effect = ", ".join(f"{100 * x:+.2f}" for x in result["folds"].values())
            print(f"{prefix}    {100 * result['gain']:+.2f} "
                  f"[{100 * result['lo']:+.2f}, {100 * result['hi']:+.2f}]     {effect}")


if __name__ == "__main__":
    main()
