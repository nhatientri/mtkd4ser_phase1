"""B026 follow-up: add French Whisper features while retaining English logit KD."""

import argparse
import json
from pathlib import Path

from autoresearch import joint_french_teacher as a013
from autoresearch import whisper_english_only as b027
from autoresearch import whisper_distillation as b024

b022 = b024.b022
ark = b024.ark
PREFIX = "b026-fr-features"


def french_trainer_factory(parent, cache):
    """Attach train-only feature alignment without modifying the student inference head."""
    import hashlib
    from pathlib import Path

    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler
    from torch.nn import functional as F

    import mtkd4ser.pipeline as pipeline

    base_objective = pipeline.kd_objective

    class FrenchFeatureTrainer(parent):
        def __init__(self, cfg, model, splits, device, *args, **kwargs):
            assert cfg.KD_TEACHERS == "en" and not cfg.RESUME and not cfg.RESUME_CKPT
            (path,) = Path("/kaggle/input").rglob(f"whisper_french_features_F{cfg.SESSION}.npz")
            fr_rows = np.flatnonzero(cache["languages"] == 2)
            with np.load(path, allow_pickle=False) as source:
                assert source["train_digest"].item() == cache["fr_train_digest"]
                np.testing.assert_array_equal(source["labels"], cache["labels"][fr_rows])
                features = source["features"]
            assert features.shape == (len(fr_rows), 2048) and np.isfinite(features).all()
            features = StandardScaler().fit_transform(features)
            assert np.isfinite(features).all()
            by_index = np.full(len(cache["labels"]), -1, dtype=np.int64)
            by_index[fr_rows] = np.arange(len(fr_rows))
            self.target_positions = torch.from_numpy(by_index).to(device)
            self.targets = torch.as_tensor(features, device=device, dtype=torch.float32)
            self.feature_cache_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

            self.encoder = model.model.hubert
            with torch.random.fork_rng(devices=[]):
                projector = torch.nn.Linear(self.encoder.config.hidden_size, features.shape[1])
            model.add_module("whisper_feature_projector", projector.to(device))
            super().__init__(cfg, model, splits, device, *args, **kwargs)

        def _batch_to(self, batch):
            tensors = super()._batch_to(batch)
            if self.model.training:
                self.mask, self.batch_index = tensors[1], batch["idx"].to(self.device)
            return tensors

        def train_epoch(self, epoch):
            feature_sum = 0.0

            def capture(_encoder, _inputs, output):
                self.frames = output.last_hidden_state

            def feature_objective(s_logits, y, t_logits, w, lam, temperature, keep=None, ce_i=None):
                nonlocal feature_sum
                loss, ce, kd = base_objective(s_logits, y, t_logits, w, lam, temperature, keep, ce_i)
                positions = self.target_positions[self.batch_index]
                french = positions >= 0
                frames, self.frames = self.frames, None
                if not french.any():
                    return loss, ce, kd
                mask = self.encoder._get_feature_vector_attention_mask(frames.shape[1], self.mask[french])
                weights = mask.unsqueeze(-1)
                pooled = frames[french].masked_fill(~weights, 0).sum(1) / weights.sum(1).clamp_min(1)
                projected = self.model.whisper_feature_projector(pooled)
                target = self.targets[positions[french]]
                # Beta = 1.0. Batch averaging preserves the same clip weighting as the base objective.
                feature = (1 - F.cosine_similarity(projected, target, dim=1)).sum() / y.numel()
                feature_sum += feature.detach().item()
                return loss + feature, ce, kd

            handle = self.encoder.register_forward_hook(capture)
            pipeline.kd_objective = feature_objective
            try:
                scores = super().train_epoch(epoch)
            finally:
                pipeline.kd_objective = base_objective
                handle.remove()
                self.frames = None
            scores["loss_fr_feature"] = feature_sum / len(self.train_loader)
            return scores

        def _write_results(self, results):
            projector = self.model.whisper_feature_projector
            results["fr_feature_kd"] = {
                "sha256": self.feature_cache_sha256, "beta": 1.0,
                "projector_params": sum(p.numel() for p in projector.parameters()),
            }
            # The portable checkpoint is the unchanged HF model. Report its deployed size.
            results["params_total"] = sum(p.numel() for p in self.model.model.parameters())
            results["params_trainable"] = sum(p.numel() for p in self.model.model.parameters() if p.requires_grad)
            super()._write_results(results)

    return FrenchFeatureTrainer


def run_feature_student():
    from whisper_train_cache import french_trainer_factory, run_student

    run_student(trainer_factory=french_trainer_factory)


def build():
    for batch, folds in b024.BATCHES.items():
        spec = json.loads(Path(ark.BUILD, f"{b027.PREFIX}-{batch}", "ark.json").read_text())
        assert spec["commit"] == "72cb095"
        jobs = []
        for fold in folds:
            for seed in b022.SEEDS:
                (args,) = [args for name, args in spec["jobs"] if name.endswith(f"_F{fold}s{seed}")]
                jobs += [f"@@F{fold}s{seed}", *args]
        b024.build_kernel(f"{PREFIX}-{batch}", jobs, "72cb095", run_feature_student,
                          attach=[f"mtkd4ser-{b024.TEACHERS}", f"mtkd4ser-{a013.RUN}"], test=True,
                          extra_helpers=(b024.run_student, french_trainer_factory))


def report():
    import numpy as np

    metrics = (*b022.METRICS, "acc")
    rows = []
    label_rows = []
    print("B026 held-out test. EN / FR / mean UR / accuracy (%), averaged over seeds.")
    print("Fold       EN logit + FR labels           EN + FR logits                EN logit + FR features")
    for fold in b022.FOLDS:
        batch = next(key for key, value in b024.BATCHES.items() if fold in value)
        run = f"{PREFIX}-{batch}"
        summary = json.loads((Path(ark.RUNS, run) / "ark_summary.json").read_text())
        assert summary["commit"] == "72cb095"
        _, steps, _, _ = b022.student_row(fold)
        seeds = []
        label_seeds = []
        feature_hashes = set()
        for seed in b022.SEEDS:
            tag = f"F{fold}s{seed}"
            name = f"{run}_{tag}"
            en = b022.results(f"{b027.PREFIX}-{batch}", f"{b027.PREFIX}-{batch}_{tag}")
            both = b022.results(f"b024-{batch}", f"b024-{batch}_{tag}")
            feat = b022.results(run, name)
            labels = b022.results(f"b022-f{fold}", f"b022-f{fold}_FTs{seed}")
            assert summary["returncode"][name] == 0 and feat["fr_feature_kd"]["beta"] == 1.0
            feature_hashes.add(feat["fr_feature_kd"]["sha256"])
            assert {k: v for k, v in feat["config"].items() if k != "RUN_NAME"} == {
                k: v for k, v in en["config"].items() if k != "RUN_NAME"}
            assert feat["whisper_cache"] == en["whisper_cache"] == both["whisper_cache"]
            assert feat["params_total"] == en["params_total"] == both["params_total"]
            counts = [h["train"]["n_samples"] for h in feat["history"]]
            assert len(counts) == 10 and sum((n + 7) // 8 for n in counts) == steps
            assert all(feat["test"][k] == en["test"][k] == both["test"][k] == labels["test"][k]
                       for k in ("n_en", "n_fr"))
            assert all(h["train"]["loss_fr_feature"] > 0 for h in feat["history"])
            seeds.append([[100 * result["test"][metric] for metric in metrics] for result in (en, both, feat)])
            label_seeds.append([100 * labels["test"][metric] for metric in metrics])
        assert len(feature_hashes) == 1
        rows.append(seeds)
        label_rows.append(label_seeds)
        print(f"S{fold}F{fold}  " + "    ".join(" / ".join(f"{v:.2f}" for v in arm) for arm in np.mean(seeds, axis=0)))
    values = np.asarray(rows)
    print("Mean  " + "    ".join(" / ".join(f"{v:.2f}" for v in arm) for arm in values.mean(axis=(0, 1))))
    labels = np.asarray(label_rows)
    print("Human-label control mean  " + " / ".join(f"{v:.2f}" for v in labels.mean(axis=(0, 1))))
    rng = np.random.default_rng(0)
    fold_draws = rng.integers(5, size=(20_000, 5, 1))
    seed_draws = rng.integers(2, size=(20_000, 5, 2))
    for name, control in (("EN logits + FR labels", values[:, :, 0]),
                          ("EN + FR logits", values[:, :, 1]), ("Human labels", labels)):
        diffs = values[:, :, 2] - control
        lo, hi = np.percentile(diffs[fold_draws, seed_draws].mean(axis=(1, 2)), (2.5, 97.5), axis=0)
        print("Feature KD vs " + name + ": " + " | ".join(
            f"{m} {v:+.2f} [{a:+.2f}, {b:+.2f}]"
            for m, v, a, b in zip(("EN", "FR", "Mean", "Accuracy"), diffs.mean(axis=(0, 1)), lo, hi)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    {"build": build, "report": report}[parser.parse_args().command]()
