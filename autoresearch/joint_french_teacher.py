"""A013: screen the CaFE-only and joint CaFE–Oréau Whisper emotion heads."""

import argparse
import json
from pathlib import Path

from autoresearch import oreau_control as b025
from autoresearch import whisper_distillation as b024

ark = b024.ark
RUN = "a013-french-head"
ARMS = ("CaFE only", "Joint unweighted", "Joint equal corpus weight")


def speaker_partitions(labels, speakers):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    partitions = list(splitter.split(np.zeros(len(labels)), labels, speakers))
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in partitions])),
                                  np.arange(len(labels)))
    for train, test in partitions:
        assert set(speakers[train]).isdisjoint(speakers[test])
        assert set(labels[train]) == set(labels[test]) == set(range(4))
    return partitions


def run_screen(device_name="cuda"):
    import argparse
    import json
    from pathlib import Path

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from mtkd4ser.data import cafe
    from mtkd4ser.utils import compute_metrics
    from whisper_train_cache import frozen_whisper_embedder, load_oreau, speaker_partitions, split_digest

    parser = argparse.ArgumentParser()
    parser.add_argument("--SAVE_DIR", type=Path, required=True)
    parser.add_argument("--RUN_NAME", required=True)
    parser.add_argument("--SKIP_TEST", choices=("1",), required=True)
    parser.add_argument("--classifier-c", type=float, required=True)
    args = parser.parse_args()

    def fit(x, y, weights=None):
        scaler = StandardScaler().fit(x)
        head = LogisticRegression(C=args.classifier_c, max_iter=1000, tol=1e-4)
        head.fit(scaler.transform(x), y, sample_weight=weights)
        assert np.max(head.n_iter_) < head.max_iter
        return lambda matrix: head.predict(scaler.transform(matrix))

    torch.manual_seed(42)
    embed = frozen_whisper_embedder(torch.device(device_name))
    oreau = load_oreau()
    x_o = embed(oreau)
    y_o = np.asarray(oreau["label"])
    groups_o = np.asarray(oreau["speaker_id"])
    partitions = speaker_partitions(y_o, groups_o)
    out = args.SAVE_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for fold in range(1, 6):
        splits = cafe(fold)
        train, dev = splits["train"], splits["dev"]
        assert set(train["speaker_id"]).isdisjoint(dev["speaker_id"])
        assert set(train["speaker_id"]).isdisjoint(splits["test"]["speaker_id"])
        x_c, x_d = embed(train), embed(dev)
        y_c, y_d = np.asarray(train["label"]), np.asarray(dev["label"])
        np.savez_compressed(out / f"whisper_french_features_F{fold}.npz",
                            train_digest=split_digest([train]), features=x_c, labels=y_c)
        cafe_head = fit(x_c, y_c)
        cafe_pred = [[cafe_head(x_d).tolist()], [], []]
        oreau_pred = np.empty((3, len(y_o)), dtype=int)
        oreau_pred[0] = cafe_head(x_o)
        for o_train, o_test in partitions:
            x = np.concatenate((x_c, x_o[o_train]))
            y = np.concatenate((y_c, y_o[o_train]))
            # Keep the total sample weight constant across the two joint arms.
            weights = np.repeat(len(y) / (2 * np.array([len(y_c), len(o_train)])),
                                [len(y_c), len(o_train)])
            for arm, w in enumerate((None, weights), 1):
                predict = fit(x, y, w)
                cafe_pred[arm].append(predict(x_d).tolist())
                oreau_pred[arm, o_test] = predict(x_o[o_test])
        records.append(dict(fold=fold, cafe_dev_truth=y_d.tolist(), cafe_dev_predictions=cafe_pred,
                            cafe_dev_speakers=list(dev["speaker_id"]),
                            oreau_predictions=oreau_pred.tolist(),
                            cafe_dev_digest=split_digest([dev])))
        print(f"Fold {fold}: CaFE-only dev UR {compute_metrics(y_d, np.asarray(cafe_pred[0][0]))['UR']:.4f}",
              flush=True)
    (out / f"{args.RUN_NAME}.json").write_text(json.dumps(
        dict(device=device_name, precision=embed.precision, oreau_truth=y_o.tolist(), oreau_speakers=groups_o.tolist(),
             oreau_digest=split_digest([oreau]),
             oreau_held_out_indices=[test.tolist() for _, test in partitions], folds=records)))


def build():
    b024.build_kernel(RUN, ["--classifier-c", "0.1"], "b305262", run_screen,
                      extra_helpers=(b025.load_oreau, b025.frozen_whisper_embedder, speaker_partitions))


def report():
    root = Path(ark.RUNS, RUN)
    summary = json.loads((root / "ark_summary.json").read_text())
    assert summary["commit"] == "b305262" and summary["returncode"][RUN] == 0
    report_screen(b024.b022.results(RUN, RUN))


def report_screen(data):
    import numpy as np
    from mtkd4ser.utils import compute_metrics

    strict = data["device"] == "cuda"
    assert len(set(data["oreau_speakers"])) == 32 and len(data["oreau_truth"]) == 286
    rows = []
    print(f"A013 frozen Whisper-medium heads on {data['device'].upper()} "
          f"({data.get('precision', 'fp16 autocast')}). No student training.")
    print("Each entry is CaFE dev / Oréau speaker-out-of-fold UR (%).")
    print("Fold   CaFE only      Joint           Joint equal corpus weight")
    for record in data["folds"]:
        old = b024.b022.results("b025-oreau-targets", f"oreau_diagnostic_F{record['fold']}")
        cafe_y = np.asarray(record["cafe_dev_truth"])
        oreau_y = np.asarray(data["oreau_truth"])
        assert len(cafe_y) == 84 and len(set(record["cafe_dev_speakers"])) == 2
        cafe = [np.mean([compute_metrics(cafe_y, np.asarray(p))["UR"] for p in variants])
                for variants in record["cafe_dev_predictions"]]
        oreau = [compute_metrics(oreau_y, np.asarray(p))["UR"] for p in record["oreau_predictions"]]
        if strict:
            assert abs(cafe[0] - old["dev_ur"]) < 1e-12, "CaFE-only dev benchmark did not reproduce"
        print(str(record["fold"]) + "      " + "      ".join(f"{a:.2%} / {b:.2%}" for a, b in zip(cafe, oreau)))
        rows.append(np.stack((cafe, oreau), axis=-1) * 100)
    values = np.asarray(rows)
    fold_draws = np.random.default_rng(0).integers(len(values), size=(20_000, len(values)))
    for i, (arm, scores) in enumerate(zip(ARMS, values.mean(axis=0))):
        print(f"{arm}: CaFE {scores[0]:.2f}%, Oréau {scores[1]:.2f}%")
        if i:
            gaps = values[:, i] - values[:, 0]
            lo, hi = np.percentile(gaps[:, 0][fold_draws].mean(axis=1), (2.5, 97.5))
            print("  CaFE fold contrasts (pp): " + ", ".join(f"{x:+.2f}" for x in gaps[:, 0]))
            print(f"  Mean vs CaFE-only (pp): CaFE {gaps[:, 0].mean():+.2f} [{lo:+.2f}, {hi:+.2f}], "
                  f"Oréau {gaps[:, 1].mean():+.2f}")
    print("CaFE intervals use a descriptive paired bootstrap over five development folds.")
    print("Oréau recalls by class (anger / happiness / neutral / sadness):")
    for i, arm in enumerate(ARMS):
        predictions = np.asarray([rec["oreau_predictions"][i] for rec in data["folds"]])
        by_class = [(predictions[:, oreau_y == label] == label).mean() for label in range(4)]
        print(f"  {arm}: " + " / ".join(f"{score:.2%}" for score in by_class))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    {"build": build, "report": report}[parser.parse_args().command]()
