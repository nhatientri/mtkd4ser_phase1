"""B027: retain B024's English Whisper KD and use labels alone on French clips."""

import argparse
import json
from pathlib import Path

from autoresearch import whisper_distillation as b024

b022 = b024.b022
ark = b024.ark
PREFIX = "b027-whisper-en"


def build(prefix=PREFIX, language="en"):
    for batch, folds in b024.BATCHES.items():
        spec = json.loads(Path(ark.BUILD, f"b024-{batch}", "ark.json").read_text())
        assert spec["commit"] == "72cb095"
        jobs = []
        for fold in folds:
            for seed in b022.SEEDS:
                (args,) = [args for name, args in spec["jobs"] if name.endswith(f"_F{fold}s{seed}")]
                jobs += [f"@@F{fold}s{seed}", *b022.crossfold.setv(args, KD_TEACHERS=language)]
        b024.build_kernel(f"{prefix}-{batch}", jobs, "72cb095", b024.run_student,
                         attach=[f"mtkd4ser-{b024.TEACHERS}"], test=True)


def report():
    import numpy as np

    folds = []
    metrics = (*b022.METRICS, "acc")
    print("B027 held-out test. Rows average both seeds. EN / FR / mean UR / clip accuracy (%).")
    for fold in b022.FOLDS:
        batch = next(key for key, value in b024.BATCHES.items() if fold in value)
        run = f"{PREFIX}-{batch}"
        summary = json.loads(Path(ark.RUNS, run, "ark_summary.json").read_text())
        assert summary["commit"] == "72cb095"
        _, steps, _, _ = b022.student_row(fold)
        seeds = []
        for seed in b022.SEEDS:
            tag = f"F{fold}s{seed}"
            name = f"{run}_{tag}"
            assert summary["returncode"][name] == 0
            old = b022.results(f"b024-{batch}", f"b024-{batch}_{tag}")
            new = b022.results(run, name)
            ft = b022.results(f"b022-f{fold}", f"b022-f{fold}_FTs{seed}")
            assert new["config"]["KD_TEACHERS"] == "en" and not old["config"]["KD_TEACHERS"]
            ignore = {"RUN_NAME", "KD_TEACHERS"}
            assert {k: v for k, v in new["config"].items() if k not in ignore} == {
                k: v for k, v in old["config"].items() if k not in ignore}
            assert new["whisper_cache"] == old["whisper_cache"]
            assert new["params_total"] == old["params_total"] == ft["params_total"]
            counts = [epoch["train"]["n_samples"] for epoch in new["history"]]
            assert len(counts) == 10 and sum((n + 7) // 8 for n in counts) == steps
            assert all(new["test"][k] == old["test"][k] == ft["test"][k] for k in ("n_en", "n_fr"))
            seeds.append([[result["test"][metric] * 100 for metric in metrics]
                          for result in (ft, old, new)])
        folds.append(seeds)
        row = np.mean(seeds, axis=0)
        print(f"S{fold}F{fold}  " + "    ".join(" / ".join(f"{v:.2f}" for v in arm) for arm in row))

    values = np.asarray(folds)
    for name, row in zip(("Human labels", "Whisper both languages", "Whisper English only"),
                         values.mean(axis=(0, 1))):
        print(f"{name:<25}  " + " / ".join(f"{v:.2f}" for v in row))
    rng = np.random.default_rng(0)
    fold_draws = rng.integers(5, size=(20_000, 5, 1))
    seed_draws = rng.integers(2, size=(20_000, 5, 2))
    print("\nEnglish-only KD minus each control (pp; paired fold/seed 95% intervals)")
    for i, name in enumerate(("Human labels", "Whisper both languages")):
        diffs = values[:, :, 2] - values[:, :, i]
        lo, hi = np.percentile(diffs[fold_draws, seed_draws].mean(axis=(1, 2)), (2.5, 97.5), axis=0)
        print(name + "  " + " | ".join(
            f"{metric} {v:+.2f} [{a:+.2f}, {b:+.2f}]"
            for metric, v, a, b in zip(("EN", "FR", "Mean", "Accuracy"), diffs.mean(axis=(0, 1)), lo, hi)))
        print("French fold differences: " + ", ".join(f"{v:+.2f}" for v in diffs.mean(axis=1)[:, 1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    {"build": build, "report": report}[parser.parse_args().command]()
