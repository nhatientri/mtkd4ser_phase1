"""Compare fixed probability mixtures on the five saved A011 development folds."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from autoresearch.rigor import compare

RUNS = Path(__file__).resolve().parent / "runs"


def load(run, tag, fold):
    if fold >= 4:
        run += "_f45"
    path = RUNS / run / "ckpt" / "results" / f"{run}_{tag}F{fold}.json"
    record = json.loads(path.read_text())
    pred = record["dev_predictions"]
    probs = np.asarray(pred["probs"])
    np.testing.assert_array_equal(probs.argmax(axis=1), pred["y_pred"])
    return path, record, probs / probs.sum(axis=1, keepdims=True)


def screen(language, partner_run, partner_label):
    base_run = "A011_whisperProbe" + language
    with TemporaryDirectory(prefix="frozen-ensemble-") as folder:
        baselines = []
        weights = (0.25, 0.50)
        blends = {weight: [] for weight in weights}
        accuracy = {weight: [] for weight in (0.0, *weights)}
        base_ur = []
        partner_ur = []
        for fold in range(1, 6):
            path, base, whisper = load(base_run, "Whisper", fold)
            _, partner, other = load(partner_run, "Control", fold)
            dev = base["dev_predictions"]
            for key in ("y_true", "language_id"):
                assert dev[key] == partner["dev_predictions"][key], (language, fold, key)
            baselines.append(path)
            truth = np.asarray(dev["y_true"])
            base_ur.append(base["dev"]["UR"])
            partner_ur.append(partner["dev"]["UR"])
            accuracy[0.0].append(np.mean(whisper.argmax(axis=1) == truth))
            for weight in weights:
                preds = ((1 - weight) * whisper + weight * other).argmax(axis=1)
                output = Path(folder) / f"{language}-{weight}-{fold}.json"
                output.write_text(json.dumps({
                    "config": base["config"],
                    "dev_predictions": {**dev, "y_pred": preds.tolist()},
                }))
                blends[weight].append(output)
                accuracy[weight].append(np.mean(preds == truth))
        print(f"{language}: Whisper {np.mean(base_ur):.2%} UR, "
              f"{partner_label} {np.mean(partner_ur):.2%} UR. "
              f"Whisper accuracy {np.mean(accuracy[0.0]):.2%}.")
        for weight in weights:
            result = compare(baselines, blends[weight], seed_resample=False)
            positive = sum(x > 0 for x in result["folds"].values())
            print(f"  {weight:.0%} {partner_label:<16}  "
                  f"UR {np.mean(base_ur) + result['gain']:.2%}, "
                  f"delta {100 * result['gain']:+.2f} pp "
                  f"[{100 * result['lo']:+.2f}, {100 * result['hi']:+.2f}], "
                  f"accuracy {np.mean(accuracy[weight]):.2%}, "
                  f"UR wins {positive}/5.")


if __name__ == "__main__":
    print("Dev-only frozen model mixtures. Fixed weights, five folds, seed 42.")
    print("Intervals are paired fold/clip bootstrap 95% intervals.")
    screen("EN", "A011_block6EN", "wav2vec2 block 6")
    screen("FR", "A011_whisperProbeFR", "WavLM Base Plus")
