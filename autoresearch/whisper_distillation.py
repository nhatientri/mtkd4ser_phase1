"""B024: distill the A012 Whisper specialists using the B022 student recipe."""

import argparse
import inspect
import json
from pathlib import Path

from autoresearch import bilingual_control as b022
from autoresearch.shared_whisper import run_shared_whisper

ark = b022.ark
TEACHERS = "b024-whisper-targets"
BATCHES = {"a": (1, 2), "b": (3, 4, 5)}


def split_digest(splits):
    """Identify the ordered audio rows and labels shared by teacher and student."""
    import hashlib
    import json
    from datasets import Audio

    digest = hashlib.sha256()
    for split in splits:
        for row in split.cast_column("audio", Audio(decode=False)):
            audio = row["audio"]["bytes"]
            if audio is None:
                raise ValueError("Missing packaged audio bytes")
            digest.update(hashlib.sha256(audio).digest())
            digest.update(json.dumps([row["label"], row["language_id"], row["speaker_id"]]).encode())
    return digest.hexdigest()


def run_student(trainer_factory=None):
    import hashlib
    from pathlib import Path

    import numpy as np
    import torch

    import main
    from whisper_train_cache import split_digest

    original_prepare = main.prepare_features
    active = {}

    def cached_teachers(cfg):
        assert cfg.PARADIGM == "MTKD" and cfg.ROUTING == "language"
        assert cfg.SESSION == cfg.CAFE_FOLD and cfg.MAX_DURATION == 20
        assert not (cfg.SKIP_TEST or cfg.MIXUP or cfg.OOF_K or cfg.TRANSFER_FR or cfg.TEACHER_DEV_DIAG)
        paths = list(Path("/kaggle/input").rglob(f"whisper_train_F{cfg.SESSION}.npz"))
        if len(paths) != 1:
            raise FileNotFoundError(f"Expected one attached Whisper cache for fold {cfg.SESSION}: {paths}")
        active["path"] = paths[0]
        with np.load(paths[0], allow_pickle=False) as data:
            active.update({key: data[key] for key in data.files})
        assert active["fold"].item() == cfg.SESSION
        return {"en": [cfg.TEACHER_EN_CKPT], "fr": [cfg.TEACHER_FR_CKPT]}

    def verified_prepare(raw, *args, **kwargs):
        for split in ("train", "test"):
            assert split_digest([raw[split]]) == active[f"{split}_digest"].item(), split
        # French train rows, for trainer factories that check per-fold French features against it
        fr_rows = np.flatnonzero(active["languages"] == 2)
        active["fr_train_digest"] = split_digest([raw["train"].select(fr_rows.tolist())])
        return original_prepare(raw, *args, **kwargs)

    def cache_logits(_paths, dataset, _device, _cfg):
        np.testing.assert_array_equal(dataset["idx"], np.arange(len(dataset)))
        np.testing.assert_array_equal(dataset["label"], active["labels"])
        np.testing.assert_array_equal(dataset["language_id"], active["languages"])
        assert active["logits"].shape == (len(dataset), 2, 4)
        assert np.isfinite(active["logits"]).all()
        return torch.from_numpy(active["logits"]), 0.0

    class RecordedTrainer(main.Trainer):
        def _write_results(self, results):
            results["whisper_cache"] = {
                "sha256": hashlib.sha256(active["path"].read_bytes()).hexdigest(),
                "train_digest": active["train_digest"].item(),
                "test_digest": active["test_digest"].item(),
            }
            super()._write_results(results)

    main.teacher_checkpoints = cached_teachers
    main.prepare_features = verified_prepare
    main.stack_teacher_logits = cache_logits
    main.Trainer = RecordedTrainer if trainer_factory is None else trainer_factory(RecordedTrainer, active)
    main.main()


def build_kernel(run, args, archive, entrypoint, attach=(), test=False, extra_helpers=()):
    ark.build(argparse.Namespace(run=run, main_args=args, budget=0, lock=False, lane=1,
                                 slug=f"mtkd4ser-{run}", phase="A", attach=attach), ref=archive)
    path = Path(ark.BUILD, run, "run.py")
    script = path.read_text()
    wrapper = inspect.getsource(entrypoint) + f'\nif __name__ == "__main__":\n    {entrypoint.__name__}()\n'
    helpers = "\n\n".join(inspect.getsource(fn) for fn in (split_digest, *extra_helpers))
    marker = 'if not os.environ.get("ARK_SKIP_PIP"):'
    assert script.count(marker) == 1 and script.count('"main.py"') == 1
    script = script.replace(marker,
                            f'with open(f"{{CODE}}/whisper_train_cache.py", "w") as f:\n'
                            f'    f.write({helpers!r})\n'
                            f'with open(f"{{CODE}}/experiment.py", "w") as f:\n'
                            f'    f.write({wrapper!r})\n' + marker)
    script = script.replace('"main.py"', '"experiment.py"')
    if test:
        assert script.count('"0" if LOCK else "1"') == 1
        script = script.replace('"0" if LOCK else "1"', '"0"')
    compile(script, str(path), "exec")
    path.write_text(script)


def build():
    build_kernel(TEACHERS, ["--classifier-c", "0.1", "--export-kd-train"],
                 "b305262", run_shared_whisper)
    for batch, folds in BATCHES.items():
        jobs = []
        for fold in folds:
            spec = json.loads(Path(ark.BUILD, f"b022-f{fold}", "ark.json").read_text())
            assert spec["commit"] == "72cb095"
            for seed in b022.SEEDS:
                (args,) = [args for name, args in spec["jobs"] if name.endswith(f"_MTKDs{seed}")]
                args = b022.crossfold.setv(args, TEACHER_EN_CKPT="whisper-medium-en",
                                          TEACHER_FR_CKPT="whisper-medium-fr")
                jobs += [f"@@F{fold}s{seed}", *args]
        build_kernel(f"b024-{batch}", jobs, "72cb095", run_student,
                     attach=[f"mtkd4ser-{TEACHERS}"], test=True)


def report():
    import numpy as np

    scores, accuracy = [], []
    diagnostics = []
    target_root = Path(ark.RUNS, TEACHERS)
    target_summary = json.loads((target_root / "ark_summary.json").read_text())
    assert target_summary["commit"] == "b305262" and target_summary["returncode"][TEACHERS] == 0
    print("B024 held-out test. Same B022 folds, seeds and optimizer steps. EN / FR / mean UR (%).")
    print("Fold   FT                        Existing MTKD              Whisper MTKD")
    for fold in b022.FOLDS:
        batch = next(key for key, folds in BATCHES.items() if fold in folds)
        run = f"b024-{batch}"
        summary = json.loads(Path(ark.RUNS, run, "ark_summary.json").read_text())
        assert summary["commit"] == "72cb095"
        old, steps, _, _ = b022.student_row(fold)
        target = json.loads((target_root / "ckpt" / "results" / f"whisper_diagnostic_F{fold}.json").read_text())
        assert target["fold"] == fold
        diagnostics.append([target["dev_ur"][key] for key in ("0", "2")])
        candidates, acc = [], []
        cache_hashes = set()
        for seed in b022.SEEDS:
            name = f"{run}_F{fold}s{seed}"
            assert summary["returncode"][name] == 0
            cand = b022.results(run, name)
            old_run = f"b022-f{fold}"
            references = [b022.results(old_run, f"{old_run}_{arm}s{seed}") for arm in ("FT", "MTKD")]
            reference = references[1]
            ignore = {"RUN_NAME", "TEACHER_EN_CKPT", "TEACHER_FR_CKPT"}
            assert {k: v for k, v in cand["config"].items() if k not in ignore} == {
                k: v for k, v in reference["config"].items() if k not in ignore}
            assert cand["params_total"] == reference["params_total"] == b022.STUDENT_PARAMS
            assert [h["train"]["n_samples"] for h in cand["history"]] == [
                h["train"]["n_samples"] for h in reference["history"]] == [target["train_n"]] * 10
            assert sum((h["train"]["n_samples"] + 7) // 8 for h in cand["history"]) == steps
            assert all(cand["test"][k] == reference["test"][k] for k in ("n_en", "n_fr"))
            cache_hashes.add(cand["whisper_cache"]["sha256"])
            candidates.append([cand["test"][key] for key in b022.METRICS])
            acc.append([row["test"]["acc"] for row in (*references, cand)])
        assert len(cache_hashes) == 1
        row = np.stack([old[:, 0], old[:, 2], candidates], axis=1) * 100
        scores.append(row)
        accuracy.append(acc)
        print(f"S{fold}F{fold}   " + "    ".join(" / ".join(f"{v:.2f}" for v in arm)
                                                for arm in row.mean(axis=0)))
    scores = np.stack(scores)
    accuracy = np.asarray(accuracy) * 100
    print("\nFold- and seed-averaged scores and clip accuracy (%):")
    for arm, vals, acc in zip(("Labels only", "Existing MTKD", "Whisper MTKD"),
                              scores.mean(axis=(0, 1)), accuracy.mean(axis=(0, 1))):
        print(f"{arm:<15} " + " / ".join(f"{v:.2f}" for v in vals) + f"   accuracy {acc:.2f}")
    rng = np.random.default_rng(0)
    folds = rng.integers(5, size=(20_000, 5, 1))
    seeds = rng.integers(2, size=(20_000, 5, 2))
    print("\nWhisper MTKD paired differences (pp, 95% fold/seed bootstrap intervals):")
    for index, label in enumerate(("Labels only", "Existing MTKD")):
        delta = np.concatenate(
            [scores[:, :, 2] - scores[:, :, index],
             (accuracy[:, :, 2] - accuracy[:, :, index])[..., None]], axis=-1)
        lo, hi = np.percentile(delta[folds, seeds].mean(axis=(1, 2)), [2.5, 97.5], axis=0)
        print(f"vs {label}: " + " | ".join(
            f"{name} {gain:+.2f} [{low:+.2f}, {high:+.2f}]"
            for name, gain, low, high in zip(("EN", "FR", "Mean", "Accuracy"), delta.mean(axis=(0, 1)), lo, hi)))
    print("\nWhisper teacher dev UR (%), EN / FR:")
    for fold, values in zip(b022.FOLDS, diagnostics):
        print(f"S{fold}F{fold}   " + " / ".join(f"{100 * v:.2f}" for v in values))
    print("Mean     " + " / ".join(f"{100 * v:.2f}" for v in np.mean(diagnostics, axis=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    {"build": build, "report": report}[parser.parse_args().command]()
