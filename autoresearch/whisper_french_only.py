"""B028: complete the English/French Whisper logit KD factorial."""

import argparse
import json
from pathlib import Path

from autoresearch import whisper_distillation as b024
from autoresearch import whisper_english_only as b027

b022 = b024.b022
ark = b024.ark
PREFIX = "b028-whisper-fr"
ARMS = ("Human labels", "English only", "French only", "Both languages")


def report():
    import numpy as np

    metrics = (*b022.METRICS, "acc", "F1")
    metric_names = ("EN UR", "FR UR", "Mean UR", "Accuracy", "Macro-F1")
    folds = []
    print("B028 held-out test. EN UR / FR UR / bilingual mean UR / accuracy / macro-F1 (%).")
    print("Each row averages two seeds, in this arm order: " + " / ".join(ARMS))
    for fold in b022.FOLDS:
        batch = next(name for name, members in b024.BATCHES.items() if fold in members)
        run = f"{PREFIX}-{batch}"
        summary = json.loads((Path(ark.RUNS) / run / "ark_summary.json").read_text())
        assert summary["commit"] == "72cb095"
        _, steps, _, _ = b022.student_row(fold)
        seeds = []
        for seed in b022.SEEDS:
            tag = f"F{fold}s{seed}"
            fr_name = f"{run}_{tag}"
            assert summary["returncode"][fr_name] == 0
            ft = b022.results(f"b022-f{fold}", f"b022-f{fold}_FTs{seed}")
            en_run = f"{b027.PREFIX}-{batch}"
            en = b022.results(en_run, f"{en_run}_{tag}")
            fr = b022.results(run, fr_name)
            both_run = f"b024-{batch}"
            both = b022.results(both_run, f"{both_run}_{tag}")

            ignore = {"RUN_NAME", "KD_TEACHERS"}
            expected = {key: value for key, value in both["config"].items() if key not in ignore}
            for student, mask in ((en, "en"), (fr, "fr"), (both, "")):
                assert (student["config"]["KD_TEACHERS"] or "") == mask
                assert {key: value for key, value in student["config"].items() if key not in ignore} == expected
                assert student["whisper_cache"] == both["whisper_cache"]
            results = (ft, en, fr, both)
            for student in results:
                config = student["config"]
                assert config["SESSION"] == config["CAFE_FOLD"] == fold and config["SEED"] == seed
                assert student["params_total"] == b022.STUDENT_PARAMS
                assert all(student["test"][key] == both["test"][key] for key in ("n_en", "n_fr"))
                counts = [epoch["train"]["n_samples"] for epoch in student["history"]]
                assert len(counts) == 10 and sum((n + 7) // 8 for n in counts) == steps
            seeds.append([[100 * student["test"][key] for key in metrics] for student in results])
        folds.append(seeds)
        print(f"S{fold}F{fold}  " + "    ".join(
            " / ".join(f"{value:.2f}" for value in arm) for arm in np.mean(seeds, axis=0)))

    values = np.asarray(folds)
    print("\nMeans across five folds and two seeds")
    for arm, scores in zip(ARMS, values.mean(axis=(0, 1))):
        print(f"{arm:<17}  " + " / ".join(f"{value:.2f}" for value in scores))
    ft, en, fr, both = values.transpose(2, 0, 1, 3)
    contrasts = (
        ("French only minus labels", fr - ft),
        ("Both minus English only", both - en),
        ("Both minus French only", both - fr),
        ("English only minus labels", en - ft),
        ("Interaction (French KD effect with EN KD minus without EN KD)", (both - en) - (fr - ft)),
    )
    rng = np.random.default_rng(0)
    fold_draws = rng.integers(len(folds), size=(20_000, len(folds), 1))
    seed_draws = rng.integers(len(b022.SEEDS), size=(20_000, len(folds), len(b022.SEEDS)))
    print("\nPaired contrasts (pp, 95% fold/seed bootstrap intervals)")
    for name, deltas in contrasts:
        lo, hi = np.percentile(deltas[fold_draws, seed_draws].mean(axis=(1, 2)), (2.5, 97.5), axis=0)
        print(name + "  " + " | ".join(f"{metric} {delta:+.2f} [{low:+.2f}, {high:+.2f}]"
                                         for metric, delta, low, high in
                                         zip(metric_names, deltas.mean(axis=(0, 1)), lo, hi)))
        print("  French fold differences: " +
              ", ".join(f"{value:+.2f}" for value in deltas.mean(axis=1)[:, 1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    command = parser.parse_args().command
    if command == "build":
        b027.build(prefix=PREFIX, language="fr")
    else:
        report()
