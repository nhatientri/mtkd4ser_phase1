"""B025 four-way Oréau extension of B024. Run with build, audit, or report."""

import argparse
import json
from pathlib import Path

from autoresearch import bilingual_control as b022
from autoresearch import whisper_distillation as b024

ark = b024.ark
TARGETS = "b025-oreau-targets"
BATCHES = {"a": (1, 2), "b": (3, 4, 5)}


def load_oreau():
    import hashlib
    import io
    import urllib.request
    from collections import Counter, defaultdict

    import pyarrow.parquet as pq
    import soundfile
    from datasets import Audio, Dataset

    url = "https://huggingface.co/datasets/amu-cai/CAMEO/resolve/main/data/oreau-00000-of-00001.parquet"
    with urllib.request.urlopen(url, timeout=90) as response:
        payload = response.read()
    assert hashlib.sha256(payload).hexdigest() == "949ad6d6ec74ce2a95e8cba857dcadc98f374366f3b4a0ad719bf067780734e1"
    table = pq.read_table(io.BytesIO(payload), columns=["audio", "emotion", "speaker_id", "license"])
    encode = {"anger": 0, "happiness": 1, "neutral": 2, "sadness": 3}
    by_waveform = defaultdict(list)
    for row in table.to_pylist():
        if row["emotion"] not in encode:
            continue
        assert row["license"] == "CC BY 4.0" and row["speaker_id"]
        audio = row["audio"]
        values, rate = soundfile.read(io.BytesIO(audio["bytes"]), dtype="float32")
        assert rate == 16000 and values.ndim == 1 and len(values) >= 400
        key = hashlib.sha256(values.tobytes()).digest()
        by_waveform[key].append({"audio": audio, "label": encode[row["emotion"]], "language_id": 2,
                                 "speaker_id": "oreau:" + row["speaker_id"]})
    # One waveform is labeled both anger and sadness with different speaker IDs.
    # Drop both rows so the experiment never chooses an arbitrary target.
    conflicting = [group for group in by_waveform.values() if len(group) > 1]
    assert len(conflicting) == 1 and sorted(r["label"] for r in conflicting[0]) == [0, 3]
    rows = [group[0] for group in by_waveform.values() if len(group) == 1]
    assert Counter(r["label"] for r in rows) == {0: 72, 1: 72, 2: 71, 3: 71}
    assert len({r["speaker_id"] for r in rows}) == 32
    return Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=16000))


def frozen_whisper_embedder(device):
    """
    Return a cached A012-style Whisper-medium feature extractor. fp16 autocast only on CUDA (what
    B025 used); CPU and MPS run fp32. embed.precision records which one ran.
    """
    import contextlib
    import io

    import numpy as np
    import soundfile
    import torch
    from datasets import Audio

    from mtkd4ser.models import build_model
    from mtkd4ser.utils import collate_fn

    model = build_model("probe:openai/whisper-medium", device=device).eval()
    model.model.classifier = torch.nn.Identity()
    model.requires_grad_(False)
    cache = {}
    cuda = device.type == "cuda"
    precision_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if cuda else contextlib.nullcontext

    @torch.inference_mode()
    def embed(split):
        keys, pending = [], {}

        def flush():
            batch = collate_fn(list(pending.values()))
            with precision_ctx():
                pooled = model(batch["input_values"].to(device), batch["attention_mask"].to(device))
            assert tuple(pooled.shape) == (len(pending), 2048)
            cache.update(zip(pending, pooled.float().cpu().numpy()))
            pending.clear()

        for row in split.cast_column("audio", Audio(decode=False)):
            blob = row["audio"]["bytes"]
            # Audio content is stable across the CaFE folds. Oréau has separate source IDs.
            key = row["speaker_id"], row["audio"]["path"], blob
            keys.append(key)
            if key in cache or key in pending:
                continue
            values, rate = soundfile.read(io.BytesIO(blob), dtype="float32")
            assert rate == 16000 and values.ndim == 1
            pending[key] = {"input_values": values[:320000], "label": row["label"], "language_id": 2}
            if len(pending) == 8:
                flush()
        if pending:
            flush()
        return np.stack([cache[key] for key in keys])

    embed.precision = "fp16" if cuda else "fp32"
    return embed


def build_targets():
    import argparse
    import json
    from pathlib import Path

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from mtkd4ser.data import cafe, iemocap
    from mtkd4ser.utils import compute_metrics
    from whisper_train_cache import frozen_whisper_embedder, load_oreau, split_digest

    parser = argparse.ArgumentParser()
    parser.add_argument("--SAVE_DIR", type=Path, required=True)
    parser.add_argument("--RUN_NAME", required=True)
    parser.add_argument("--SKIP_TEST", type=int, choices=(1,), required=True)
    parser.add_argument("--classifier-c", type=float, required=True)
    cfg = parser.parse_args()
    torch.manual_seed(42)
    embed = frozen_whisper_embedder(torch.device("cuda"))

    out = cfg.SAVE_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    extra = load_oreau()
    extra_x = embed(extra)
    for fold in range(1, 6):
        en, fr = iemocap(fold), cafe(fold)
        (old_path,) = Path("/kaggle/input").rglob(f"whisper_train_F{fold}.npz")
        with np.load(old_path, allow_pickle=False) as source:
            old = {key: source[key] for key in source.files}
        assert old["fold"].item() == fold
        assert old["train_digest"].item() == split_digest([en["train"], fr["train"]])
        assert old["test_digest"].item() == split_digest([en["test"], fr["test"]])
        train, dev = fr["train"], fr["dev"]
        assert not (set(train["speaker_id"]) & (set(dev["speaker_id"]) | set(fr["test"]["speaker_id"])))
        x = embed(train)
        scaler = StandardScaler().fit(x)
        model_head = LogisticRegression(C=cfg.classifier_c, max_iter=1000, tol=1e-4)
        model_head.fit(scaler.transform(x), train["label"])
        assert list(model_head.classes_) == list(range(4))
        assert np.max(model_head.n_iter_) < model_head.max_iter
        scores = model_head.decision_function(scaler.transform(extra_x)).astype(np.float32)
        assert np.isfinite(scores).all()
        train_scores = model_head.decision_function(scaler.transform(x))
        old_scores = old["logits"][-len(x):, 1]
        agree = float(np.mean(train_scores.argmax(axis=1) == old_scores.argmax(axis=1)))
        assert agree >= 0.99, f"Reconstructed CaFE teacher differs on fold {fold}: {agree:.2%} agreement"
        dev_ur = compute_metrics(dev["label"], model_head.predict(scaler.transform(embed(dev))))["UR"]
        np.savez_compressed(out / f"oreau_targets_F{fold}.npz", fold=fold,
                            oreau_digest=split_digest([extra]), oreau_logits=scores)
        (out / f"oreau_diagnostic_F{fold}.json").write_text(
            json.dumps({"dev_ur": dev_ur, "n": len(extra), "original_train_agreement": agree}))
        print(f"[Oréau] F{fold}: {len(scores)} scores, reconstructed CaFE teacher dev UR {dev_ur:.4f}", flush=True)


def run_augmented_student():
    import math
    from pathlib import Path

    import numpy as np
    import torch
    from datasets import concatenate_datasets
    from torch.utils.data import DataLoader, RandomSampler
    from transformers import get_linear_schedule_with_warmup

    import main
    from whisper_train_cache import load_oreau, split_digest

    active = {}
    original_prepare = main.prepare_features
    extra = load_oreau()

    def read_cache(name):
        (path,) = Path("/kaggle/input").rglob(name)
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def cached_teachers(cfg):
        assert cfg.PARADIGM in {"FT", "MTKD"} and cfg.ROUTING == "language"
        assert cfg.SESSION == cfg.CAFE_FOLD and cfg.MAX_DURATION == 20
        assert not (cfg.SKIP_TEST or cfg.MIXUP or cfg.OOF_K or cfg.TRANSFER_FR or cfg.TEACHER_DEV_DIAG)
        active.update(read_cache(f"whisper_train_F{cfg.SESSION}.npz"))
        added = read_cache(f"oreau_targets_F{cfg.SESSION}.npz")
        assert active["fold"].item() == added["fold"].item() == cfg.SESSION
        assert added["oreau_digest"].item() == split_digest([extra])
        extra_logits = np.zeros((len(extra), 2, 4), dtype=np.float32)
        extra_logits[:, 1] = added["oreau_logits"]
        active["all_logits"] = np.concatenate([active["logits"], extra_logits])
        return {"en": [cfg.TEACHER_EN_CKPT], "fr": [cfg.TEACHER_FR_CKPT]} if cfg.PARADIGM == "MTKD" else {}

    def augmented_prepare(raw, *args, **kwargs):
        for split in ("train", "test"):
            assert split_digest([raw[split]]) == active[f"{split}_digest"].item()
        active["n_original"] = len(raw["train"])
        raw["train"] = concatenate_datasets([raw["train"], extra])
        return original_prepare(raw, *args, **kwargs)

    def cache_logits(_paths, dataset, _device, _cfg):
        np.testing.assert_array_equal(dataset["idx"], np.arange(len(dataset)))
        np.testing.assert_array_equal(dataset["label"], np.concatenate([active["labels"], extra["label"]]))
        np.testing.assert_array_equal(dataset["language_id"], np.concatenate([active["languages"], extra["language_id"]]))
        assert active["all_logits"].shape == (len(dataset), 2, 4)
        assert np.isfinite(active["all_logits"]).all()
        return torch.from_numpy(active["all_logits"]), 0.0

    class MatchedStepsTrainer(main.Trainer):
        def __init__(self, cfg, *args, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            assert not cfg.TIME_BUDGET_MIN and not cfg.BALANCE_LANG and cfg.ACCUM_STEPS == 1
            loader = self.train_loader
            sampler = RandomSampler(loader.dataset, replacement=False, num_samples=active["n_original"],
                                    generator=loader.generator)
            self.train_loader = DataLoader(loader.dataset, batch_size=loader.batch_size, sampler=sampler,
                                           generator=loader.generator, collate_fn=loader.collate_fn,
                                           num_workers=loader.num_workers, pin_memory=loader.pin_memory)
            assert len(self.train_loader) == math.ceil(active["n_original"] / cfg.BATCH_SIZE)
            steps = len(self.train_loader) * cfg.N_EPOCHS
            self.scheduler = get_linear_schedule_with_warmup(self.optimizer, int(cfg.WARMUP_RATIO * steps), steps)
            self.optimizer_steps = steps
            self.extra_seen = set()

        def _batch_to(self, batch):
            if self.model.training:
                self.extra_seen.update(i for i in batch["idx"].tolist() if i >= active["n_original"])
            return super()._batch_to(batch)

        def _write_results(self, results):
            # an early stop can leave a few Oréau clips unsampled; record it instead of losing the run
            if len(self.extra_seen) < len(extra):
                print(f"[warn] only {len(self.extra_seen)}/{len(extra)} Oréau clips were sampled in training")
            results["oreau"] = {"n": len(extra), "n_seen": len(self.extra_seen), "n_original": active["n_original"],
                                "optimizer_steps": self.optimizer_steps,
                                "digest": split_digest([extra])}
            super()._write_results(results)

    main.teacher_checkpoints = cached_teachers
    main.prepare_features = augmented_prepare
    main.stack_teacher_logits = cache_logits
    main.Trainer = MatchedStepsTrainer
    main.main()


def build():
    original = [f"mtkd4ser-{b024.TEACHERS}"]
    b024.build_kernel(TARGETS, ["--classifier-c", "0.1"], "b305262", build_targets,
                      attach=original, extra_helpers=(load_oreau, frozen_whisper_embedder))
    # One batch per seed and fold group distributes the 20 jobs across four sessions.
    for group, folds in BATCHES.items():
        for seed in b022.SEEDS:
            jobs = []
            for fold in folds:
                spec = json.loads(Path(ark.BUILD, f"b022-f{fold}", "ark.json").read_text())
                assert spec["commit"] == "72cb095"
                for arm in ("FT", "MTKD"):
                    (args,) = [args for name, args in spec["jobs"] if name.endswith(f"_{arm}s{seed}")]
                    if arm == "MTKD":
                        args = b022.crossfold.setv(args, TEACHER_EN_CKPT="whisper-medium-en",
                                                  TEACHER_FR_CKPT="whisper-medium-fr")
                    jobs += [f"@@{arm}F{fold}", *args]
            b024.build_kernel(f"b025-{group}{seed}", jobs, "72cb095", run_augmented_student,
                              attach=[*original, f"mtkd4ser-{TARGETS}"], test=True, extra_helpers=(load_oreau,))


def audit():
    import hashlib
    import io
    from collections import Counter
    import soundfile
    from datasets import Audio, load_from_disk

    def fingerprint(blob):
        values, rate = soundfile.read(io.BytesIO(blob), dtype="float32")
        assert rate == 16000 and values.ndim == 1
        return hashlib.sha256(values.tobytes()).digest()

    extra = load_oreau()
    keys = {fingerprint(row["audio"]["bytes"]) for row in extra.cast_column("audio", Audio(decode=False))}
    assert len(keys) == len(extra), "duplicate Oréau waveforms"
    root = Path(ark.REPO) / "data" / "hf_datasets"
    cafe = load_from_disk(str(root / "cafe"))
    reference = {fingerprint(row["audio"]["bytes"]) for split in cafe.values()
                 for row in split.cast_column("audio", Audio(decode=False))}
    assert not (keys & reference), "Oréau overlaps CaFE"
    print(f"Verified {len(extra)} mono 16 kHz Oréau clips, "
          f"{len(set(extra['speaker_id']))} speakers and no exact decoded-waveform matches in CaFE.")
    print("Per-label counts:", dict(sorted(Counter(extra["label"]).items())))


def report():
    import numpy as np

    print("B025 Oréau held-out test. Four arms, same B022/B024 folds, seeds and update counts.")
    print("Arm order: Labels / Whisper / Labels+Oréau / Whisper+Oréau.")
    print("Fold    French UR (%)                  Equal-language UR (%)")
    table = []
    extra_digests = set()
    ignore = {"RUN_NAME"}
    for fold in b022.FOLDS:
        rows = []
        for seed in b022.SEEDS:
            original = f"b022-f{fold}"
            k = next(k for k, folds in b024.BATCHES.items() if fold in folds)
            base = [b022.results(original, f"{original}_FTs{seed}"),
                    b022.results(f"b024-{k}", f"b024-{k}_F{fold}s{seed}")]
            group = next(k for k, folds in BATCHES.items() if fold in folds)
            run = f"b025-{group}{seed}"
            summary = json.loads(Path(ark.RUNS, run, "ark_summary.json").read_text())
            added = []
            for arm, old in zip(("FT", "MTKD"), base):
                name = f"{run}_{arm}F{fold}"
                assert summary["returncode"][name] == 0 and summary["commit"] == "72cb095"
                record = b022.results(run, name)
                assert {k: v for k, v in record["config"].items() if k not in ignore} == {
                    k: v for k, v in old["config"].items() if k not in ignore}
                assert record["oreau"]["n"] == 286
                extra_digests.add(record["oreau"]["digest"])
                new_counts = [epoch["train"]["n_samples"] for epoch in record["history"]]
                assert new_counts == [epoch["train"]["n_samples"] for epoch in old["history"]]
                assert record["oreau"]["optimizer_steps"] == sum((n + 7) // 8 for n in new_counts)
                assert all(record["test"][key] == old["test"][key] for key in ("n_en", "n_fr"))
                added.append(record)
            rows.append([[r["test"][key] for key in (*b022.METRICS, "acc")] for r in (*base, *added)])
        row = np.asarray(rows) * 100
        table.append(row)
        scores = row.mean(axis=0)
        fr = " / ".join(f"{v:.2f}" for v in scores[:, 1])
        equal_language = " / ".join(f"{v:.2f}" for v in scores[:, 2])
        print(f"S{fold}F{fold}   {fr:<31}{equal_language}")
    assert len(extra_digests) == 1
    values = np.stack(table)
    print("\nMean English / French / equal-language UR / accuracy (%):")
    for name, scores in zip(("Labels", "Whisper", "Labels+Oréau", "Whisper+Oréau"), values.mean(axis=(0, 1))):
        print(f"{name:>14}  " + " / ".join(f"{v:.2f}" for v in scores))
    rng = np.random.default_rng(0)
    folds = rng.integers(5, size=(20_000, 5, 1))
    seeds = rng.integers(2, size=(20_000, 5, 2))
    print("\nPaired changes (percentage points, 95% fold/seed bootstrap interval):")
    for name, gains in (
        ("Oréau with labels", values[:, :, 2] - values[:, :, 0]),
        ("Oréau with Whisper", values[:, :, 3] - values[:, :, 1]),
        ("Whisper with Oréau", values[:, :, 3] - values[:, :, 2]),
        ("Whisper+Oréau vs original labels", values[:, :, 3] - values[:, :, 0]),
        ("Interaction", (values[:, :, 3] - values[:, :, 2]) - (values[:, :, 1] - values[:, :, 0])),
    ):
        lo, hi = np.percentile(gains[folds, seeds].mean(axis=(1, 2)), [2.5, 97.5], axis=0)
        print(name + "  " + " | ".join(f"{metric} {d:+.2f} [{a:+.2f}, {b:+.2f}]"
                                        for metric, d, a, b in zip(("EN", "FR", "Mean", "Accuracy"),
                                                                    gains.mean(axis=(0, 1)), lo, hi)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit", "report"))
    {"build": build, "audit": audit, "report": report}[parser.parse_args().command]()
