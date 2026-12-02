"""
pipeline.py – one training loop for FT, KD and MTKD.

  FT    : loss = CE
  KD    : loss = (1-λ)·CE + λ·KD(student, teacher)                      (K = 1 teacher)
  MTKD  : loss = (1-λ)·CE + λ·Σ_k w_k(sample)·KD(student, teacher_k)   (router decides w)

The teachers' logits are computed once and cached before training (teachers.py); the Trainer
looks them up through the batch's `idx` column, so teachers never run during training or evaluation.
Exception: --MIXUP 1 with teachers (B017) runs the teachers online on each mixed train batch, since
a mixed clip has no cached logits. Evaluation never runs teachers.
"""

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .checkpoints import checkpoint_payload, ensure_dir, load_checkpoint
from .config import Config, run_name
from .constants import LABELS, LANG_ID_TO_KEY, LANG_IDS, NUM_CLASSES
from .distill import Router, kd_objective, label_or_teacher_ce
from .models import SERModel
from .runtime import autocast, sync
from .utils import as_torch_dataset, collate_fn, compute_metrics, mix_within_language, print_confusion

# Re-exported so older imports keep working (`from mtkd4ser.pipeline import ...`)
from .teachers import compute_oof_teacher_logits, compute_teacher_logits  # noqa: F401  (moved to teachers.py in CHANGE11)
from .utils import LOADER_COLUMNS  # noqa: F401  (moved to utils.py in CHANGE11)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(self, cfg: Config, model: SERModel, splits: dict, device,
                 teacher_logits: torch.Tensor | None = None, router: Router | None = None,
                 teacher_cache_sec: float = 0.0, teacher_diag: dict | None = None,
                 live_teachers: list | None = None):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.name = run_name(cfg)
        self.amp = bool(cfg.AMP and device.type == "cuda")
        self.teacher_logits = teacher_logits.to(device) if teacher_logits is not None else None  # (N,K,C)
        self.router = router
        self.teacher_cache_sec = teacher_cache_sec
        self.teacher_diag = teacher_diag    # teachers.teacher_diagnostics output, saved in the results JSON
        self.live_teachers = live_teachers  # --MIXUP with teachers: frozen teachers, in router.teacher_langs order
        if cfg.MIXUP and teacher_logits is not None and not live_teachers:
            raise ValueError("--MIXUP 1 with teachers needs live_teachers (mixed clips have no cached logits)")
        # --KD_TEACHERS: distil only from these teachers; clips left without one get plain CE (B014)
        self.kd_keep = None
        if cfg.KD_TEACHERS and router is not None:
            keep = [k.strip() for k in cfg.KD_TEACHERS.split(",") if k.strip()]
            unknown = set(keep) - set(router.teacher_langs)
            if unknown:
                raise ValueError(f"--KD_TEACHERS {cfg.KD_TEACHERS}: unknown teacher(s) {sorted(unknown)}; "
                                 f"this run has {router.teacher_langs}")
            self.kd_keep = torch.tensor([1.0 if k in keep else 0.0 for k in router.teacher_langs], device=device)

        g = torch.Generator()
        g.manual_seed(cfg.SEED)
        train_ds = splits["train"]
        sampler = None
        if cfg.BALANCE_LANG:
            lids = np.asarray(list(train_ds["language_id"]))
            counts = {l: (lids == l).sum() for l in np.unique(lids)}
            weights = torch.tensor([1.0 / counts[l] for l in lids], dtype=torch.double)
            sampler = WeightedRandomSampler(weights, num_samples=len(lids), replacement=True, generator=g)
        pin = device.type == "cuda"
        self.train_loader = DataLoader(as_torch_dataset(train_ds), batch_size=cfg.BATCH_SIZE,
                                       shuffle=sampler is None, sampler=sampler, generator=g,
                                       collate_fn=collate_fn, num_workers=cfg.NUM_WORKERS, pin_memory=pin)
        self.dev_loader = DataLoader(as_torch_dataset(splits["dev"]), batch_size=cfg.BATCH_SIZE,
                                     shuffle=False, collate_fn=collate_fn, num_workers=cfg.NUM_WORKERS)
        self.test_loader = DataLoader(as_torch_dataset(splits["test"]), batch_size=cfg.BATCH_SIZE,
                                      shuffle=False, collate_fn=collate_fn, num_workers=cfg.NUM_WORKERS)

        dev_langs = {int(v) for v in splits["dev"]["language_id"]}
        if cfg.SELECT_METRIC == "auto":
            self.select_key = "UR_lang_mean" if len(dev_langs) > 1 else "UR"
        else:
            self.select_key = cfg.SELECT_METRIC

        self.optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                           lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
        # Fixed time budget (autoresearch): warmup/decay follow elapsed training time, not steps,
        # so runs with different batch sizes or backbones get the same compute and a full schedule.
        self.budget_sec = 60.0 * cfg.TIME_BUDGET_MIN
        self.train_sec = 0.0          # training time used by finished epochs (dev/test eval excluded)
        self.history: list[dict] = []  # per-epoch train/dev metrics; saved in checkpoints and the results JSON
        self._epoch_t0 = None
        self.budget_exhausted = False
        if self.budget_sec > 0:
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: self._budget_lr_factor())
        else:
            steps_per_epoch = math.ceil(len(self.train_loader) / max(cfg.ACCUM_STEPS, 1))
            total = max(steps_per_epoch * cfg.N_EPOCHS, 1)
            self.scheduler = get_linear_schedule_with_warmup(self.optimizer, int(cfg.WARMUP_RATIO * total), total)
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        except (AttributeError, TypeError):  # torch < 2.3
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.ce = torch.nn.CrossEntropyLoss()

        ensure_dir(cfg.SAVE_DIR)
        self.best_path = os.path.join(cfg.SAVE_DIR, f"{self.name}.pth")
        self.last_path = os.path.join(cfg.SAVE_DIR, f"{self.name}_last.pth")
        self.results_path = os.path.join(cfg.SAVE_DIR, "results", f"{self.name}.json")

    # ------------------------------------------------------------------ time budget
    def _budget_progress(self) -> float:
        used = self.train_sec + (time.time() - self._epoch_t0 if self._epoch_t0 is not None else 0.0)
        return min(used / self.budget_sec, 1.0)

    def _budget_lr_factor(self) -> float:
        p, warm = self._budget_progress(), self.cfg.WARMUP_RATIO
        if p < warm:
            return p / warm
        return max(0.0, (1.0 - p) / max(1.0 - warm, 1e-9))

    # ------------------------------------------------------------------ steps
    def _batch_to(self, batch):
        d = self.device
        nb = d.type == "cuda"
        return (batch["input_values"].to(d, non_blocking=nb), batch["attention_mask"].to(d, non_blocking=nb),
                batch["label"].to(d, non_blocking=nb), batch["language_id"].to(d, non_blocking=nb))

    def train_epoch(self, epoch: int) -> dict:
        cfg, model = self.cfg, self.model
        model.train()
        accum = max(cfg.ACCUM_STEPS, 1)
        tot = {"loss": 0.0, "loss_ce": 0.0, "loss_kd": 0.0}
        if self.live_teachers:
            tot["t_conf"] = 0.0      # mean routed-teacher max-prob on the mixed train clips (B017)
        y_true, y_pred, langs = [], [], []
        K = self.teacher_logits.shape[1] if self.teacher_logits is not None else 0
        w_sum = torch.zeros(K, device=self.device)
        n_seen = n_done = 0
        self.optimizer.zero_grad(set_to_none=True)

        n_batches = len(self.train_loader)
        for step, batch in enumerate(tqdm(self.train_loader, desc=f"Ep {epoch} train")):
            x, m, y, lid = self._batch_to(batch)
            ce_i, y_seen = None, y
            if cfg.MIXUP:                                    # B017: same mixed audio for student and teachers
                x, m, lam, partner = mix_within_language(x, m, lid)
            with autocast(self.device, cfg.AMP):
                s_logits = model(x, m)
            s_logits = s_logits.float()
            if cfg.MIXUP:
                ce_i = lam * F.cross_entropy(s_logits, y, reduction="none") \
                    + (1.0 - lam) * F.cross_entropy(s_logits, y[partner], reduction="none")
                y_seen = torch.where(lam >= 0.5, y, y[partner])          # dominant label, for train metrics
            if self.teacher_logits is not None:
                if self.live_teachers:
                    t_logits = self._online_teacher_logits(x, m, lid)                  # (B,K,C)
                else:
                    t_logits = self.teacher_logits[batch["idx"].to(self.device)]      # (B,K,C)
                w = self.router(s_logits.detach(), t_logits, lid)                     # (B,K)
                if self.live_teachers:
                    tot["t_conf"] += (t_logits.softmax(-1).max(-1).values * w).sum(1).mean().item()
                if cfg.TRANSFER_FR:          # B021: unlabelled clips take the teachers' prediction as target
                    ce_i = label_or_teacher_ce(s_logits, y, t_logits, w, cfg.TRANSFER_TARGET)
                keep = self.kd_keep                                                   # (K,) or None
                if cfg.KD_GATE == "label":   # B015: no KD from a teacher whose top-1 is wrong on this clip
                    gate = (t_logits.argmax(dim=-1) == y.unsqueeze(1)).float()        # (B,K)
                    keep = gate if keep is None else gate * keep
                loss, loss_ce, loss_kd = kd_objective(s_logits, y, t_logits, w, cfg.LAMBDA_KD,
                                                      cfg.TEMPERATURE, keep, ce_i)
                w_sum += (w if keep is None else w * keep).sum(0)
                tot["loss_kd"] += loss_kd.item()
            else:
                loss_ce = self.ce(s_logits, y) if ce_i is None else ce_i.mean()
                loss = loss_ce

            self.scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or step + 1 == n_batches:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.MAX_GRAD_NORM)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                if self.budget_sec > 0 and self._budget_progress() >= 1.0:
                    self.budget_exhausted = True

            tot["loss"] += loss.item()
            tot["loss_ce"] += loss_ce.item()
            lab = y_seen >= 0                                # train metrics over labelled clips only (B021)
            y_true += y_seen[lab].tolist()
            y_pred += s_logits.argmax(-1)[lab].tolist()
            langs += lid[lab].tolist()
            n_seen += len(y)
            n_done = step + 1
            if self.budget_exhausted:
                break

        n = max(n_done, 1)
        out = compute_metrics(y_true, y_pred, langs)
        out.update({k: v / n for k, v in tot.items()})
        out["n_samples"] = n_seen
        if K and self.router is not None:
            avg_w = (w_sum / max(n_seen, 1)).tolist()
            for i, lang in enumerate(self.router.teacher_langs):
                out[f"weight_{lang}"] = avg_w[i]
            print("  [routing=%s] avg teacher weights  %s" % (
                self.router.name, "  ".join(f"{l.upper()}={w:.3f}" for l, w in zip(self.router.teacher_langs, avg_w))))
        return out

    @torch.no_grad()
    def _online_teacher_logits(self, x, m, lid):
        """(B,K,C) teacher logits on this (mixed) batch. With language routing each teacher only sees its own
        language's clips; the other rows stay 0 and get router weight 0."""
        cfg = self.cfg
        out = torch.zeros(x.shape[0], len(self.live_teachers), NUM_CLASSES, device=self.device)
        by_lang = cfg.PARADIGM == "MTKD" and cfg.ROUTING == "language"
        for k, (teacher, key) in enumerate(zip(self.live_teachers, self.router.teacher_langs)):
            rows = (lid == LANG_IDS[key]) if by_lang else torch.ones_like(lid, dtype=torch.bool)
            if not rows.any():
                continue
            mk = m[rows]
            L = int(mk.sum(1).max())                     # trim padding the subset doesn't need
            with autocast(self.device, cfg.AMP):
                out[rows, k] = teacher(x[rows][:, :L], mk[:, :L]).float()
        return out

    @torch.no_grad()
    def evaluate(self, loader, desc="eval") -> dict:
        """Student only – teachers are never run at evaluation time."""
        self.model.eval()
        y_true, y_pred, langs, probs, loss_sum = [], [], [], [], 0.0
        for batch in tqdm(loader, desc=desc):
            x, m, y, lid = self._batch_to(batch)
            with autocast(self.device, self.cfg.AMP):
                logits = self.model(x, m)
            logits = logits.float()
            loss_sum += self.ce(logits, y).item()
            y_true += y.tolist()
            y_pred += logits.argmax(-1).tolist()
            langs += lid.tolist()
            probs.append(logits.softmax(-1).cpu())
        probs = torch.cat(probs).numpy() if probs else np.zeros((0, NUM_CLASSES), dtype=np.float32)
        out = compute_metrics(y_true, y_pred, langs, probs)
        out["loss"] = loss_sum / max(len(loader), 1)
        out["_y_true"], out["_y_pred"], out["_langs"], out["_probs"] = y_true, y_pred, langs, probs
        return out

    # ------------------------------------------------------------------ checkpoints
    def _payload(self, epoch, val, best, no_improve, is_best):
        return checkpoint_payload(self.model, self.optimizer, self.scheduler, self.scaler,
                                  epoch=epoch, select_key=self.select_key, val=val, best=best,
                                  no_improve=no_improve, is_best=is_best, config=self.cfg.to_dict(),
                                  history=self.history, train_sec=self.train_sec)

    def _try_resume(self):
        cfg = self.cfg
        target = cfg.RESUME_CKPT or (self.last_path if cfg.RESUME and os.path.isfile(self.last_path) else None)
        if not target:
            if os.path.isfile(self.last_path) and not cfg.RESUME:
                print(f"[info] {self.last_path} exists but RESUME=0 – starting a fresh run (it will be overwritten).")
            return 1, -1.0, 0
        path = target
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Resume checkpoint not found: {target}")
        ckpt = load_checkpoint(path, self.device)
        self.model.model.load_state_dict(ckpt["model_state_dict"])
        for key, obj in (("optimizer_state_dict", self.optimizer), ("scheduler_state_dict", self.scheduler),
                         ("scaler_state_dict", self.scaler)):
            if key in ckpt:
                try:
                    obj.load_state_dict(ckpt[key])
                except Exception as e:
                    print(f"[warn] could not restore {key}: {e}")
        self.history = list(ckpt.get("history", []))
        self.train_sec = float(ckpt.get("train_sec", 0.0))
        if self.budget_sec > 0 and "train_sec" not in ckpt:
            print("[warn] TIME_BUDGET_MIN with resume from an old checkpoint: the budget clock restarts from zero.")
        start = int(ckpt.get("epoch", 0)) + 1
        best = float(ckpt.get("best_select", ckpt.get("best_ur", -1.0)))
        no_improve = int(ckpt.get("epochs_no_improve", 0))
        print(f"[resume] {path}: epoch {start - 1}, best {self.select_key}={best:.4f}")
        return start, best, no_improve

    # ------------------------------------------------------------------ main loops
    def fit(self):
        cfg = self.cfg
        start_epoch, best, no_improve = self._try_resume()
        best_epoch = None
        history = self.history  # restored by _try_resume, so a resumed run reports every epoch
        epoch_secs = [h["sec"] for h in history]
        epoch_samples = [h["train"]["n_samples"] for h in history]
        peak_mb = 0.0
        print(f"[train] {self.name} | params total={self.model.num_parameters()/1e6:.1f}M "
              f"trainable={self.model.num_parameters(True)/1e6:.1f}M | select on dev {self.select_key}")

        if self.budget_sec > 0 and self.train_sec >= self.budget_sec:
            # a resumed run whose budget was already used up: train nothing, just re-score the best checkpoint
            print(f"[resume] time budget of {cfg.TIME_BUDGET_MIN:g} min already used; no further training.")
            self.budget_exhausted = True
        for epoch in range(start_epoch, cfg.N_EPOCHS + 1):
            if self.budget_exhausted:
                break
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            sync(self.device)
            t0 = self._epoch_t0 = time.time()
            tr = self.train_epoch(epoch)
            sync(self.device)
            secs = time.time() - t0
            self.train_sec += secs
            self._epoch_t0 = None
            epoch_secs.append(secs)
            epoch_samples.append(tr["n_samples"])
            if self.device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 2**20)

            va = self.evaluate(self.dev_loader, f"Ep {epoch} dev")
            sel = va[self.select_key]
            is_best = sel > best
            if is_best:
                best, no_improve, best_epoch = sel, 0, epoch
            else:
                no_improve += 1

            lang_str = "  ".join(f"{k}={v:.4f}" for k, v in va.items() if k.startswith("UR_") and k != "UR_lang_mean")
            print(f"Epoch {epoch}/{cfg.N_EPOCHS}  train UR={tr['UR']:.4f} loss={tr['loss']:.4f} | "
                  f"dev UR={va['UR']:.4f} WR={va['WR']:.4f} {lang_str}  "
                  f"[{self.select_key}={sel:.4f}{' *best*' if is_best else ''}]  ({secs:.0f}s)")

            history.append({"epoch": epoch, "lr": self.scheduler.get_last_lr()[0], "sec": secs,
                            "train": {k: v for k, v in tr.items() if not k.startswith("_")},
                            "dev": {k: v for k, v in va.items() if not k.startswith("_")}})

            payload = self._payload(epoch, va, best, no_improve, is_best)
            torch.save(payload, self.last_path)
            if is_best:
                torch.save(payload, self.best_path)
            if cfg.SAVE_ALL_EPOCHS:
                torch.save(payload, os.path.join(cfg.SAVE_DIR, f"{self.name}_epoch{epoch}.pth"))

            if self.budget_exhausted:
                print(f"Time budget of {cfg.TIME_BUDGET_MIN:g} min used up during epoch {epoch}")
                break
            if no_improve >= cfg.PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

        efficiency = {
            "epochs_run": len(epoch_secs),
            "avg_epoch_train_sec": float(np.mean(epoch_secs)) if epoch_secs else None,
            "train_samples_per_sec": float(np.sum(epoch_samples) / max(np.sum(epoch_secs), 1e-9)) if epoch_secs else None,
            "total_train_sec": float(np.sum(epoch_secs)) if epoch_secs else 0.0,
            "teacher_cache_sec": self.teacher_cache_sec,
            "peak_gpu_mem_mb": peak_mb or None,
        }
        if os.path.isfile(self.best_path):
            ckpt = load_checkpoint(self.best_path, self.device)
            self.model.model.load_state_dict(ckpt["model_state_dict"])
            best_epoch = ckpt.get("epoch", best_epoch)
        else:
            print(f"[warn] no best checkpoint at {self.best_path}; testing the current weights.")
        extra = {"best_dev_select": best, "best_epoch": best_epoch, "efficiency": efficiency, "history": history}
        if self.teacher_diag is not None:
            extra["teacher_diag"] = self.teacher_diag
        if cfg.SKIP_TEST:
            self.dev_results(extra)
        else:
            self.test(extra=extra)

    def _results_header(self, ckpt_path: str | None = None) -> dict:
        return {
            "run_name": os.path.splitext(os.path.basename(self.results_path))[0],
            "config": self.cfg.to_dict(),
            "checkpoint": ckpt_path or self.best_path,
            "model_config": self.model.model_config,
            "params_total": self.model.num_parameters(),
            "params_trainable": self.model.num_parameters(True),
            "device": torch.cuda.get_device_name(0) if self.device.type == "cuda" else self.device.type,
        }

    def _write_results(self, results: dict):
        ensure_dir(self.results_path)
        with open(self.results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[results] {self.results_path}")

    def dev_results(self, extra: dict):
        """
        SKIP_TEST=1 (autoresearch): re-score the best checkpoint on dev and save dev metrics, the dev
        confusion matrix and per-clip dev predictions (for seed bootstraps). The test split is never run.
        """
        va = self.evaluate(self.dev_loader, "Dev (best)")
        print(f"\n=== DEV (best checkpoint)  {self.name} ===")
        print(f"{self.select_key}={va[self.select_key]:.4f}  UR={va['UR']:.4f}  WR={va['WR']:.4f}  "
              f"F1={va['F1']:.4f}  ECE={va['ECE']:.4f}  (n={va['n']})")
        print_confusion(np.asarray(va["_y_true"]), np.asarray(va["_y_pred"]), LABELS, "Dev, all languages")
        results = {
            **self._results_header(),
            "dev": {k: v for k, v in va.items() if not k.startswith("_")},
            "dev_confusion": confusion_matrix(va["_y_true"], va["_y_pred"], labels=list(range(NUM_CLASSES))).tolist(),
            "dev_predictions": {"y_true": va["_y_true"], "y_pred": va["_y_pred"], "language_id": va["_langs"],
                                "probs": np.round(va["_probs"], 4).tolist()},
            **extra,
        }
        self._write_results(results)
        return results

    def test(self, extra: dict | None = None, ckpt_path: str | None = None):
        if ckpt_path:  # evaluation-only: never overwrite the training run's results file
            base = os.path.splitext(os.path.basename(ckpt_path))[0]
            self.results_path = os.path.join(self.cfg.SAVE_DIR, "results", f"{base}_eval.json")
        sync(self.device)
        t0 = time.time()
        te = self.evaluate(self.test_loader, "Test")
        sync(self.device)
        test_secs = time.time() - t0

        print(f"\n=== TEST  {self.name} ===")
        print(f"UR={te['UR']:.4f}  WR={te['WR']:.4f}  acc={te['acc']:.4f}  F1={te['F1']:.4f}  ECE={te['ECE']:.4f}  "
              f"loss={te['loss']:.4f}  (n={te['n']})")
        y_true, y_pred, langs = map(np.asarray, (te["_y_true"], te["_y_pred"], te["_langs"]))
        print_confusion(y_true, y_pred, LABELS, "All languages")
        lang_ids = sorted(set(langs.tolist()))
        if len(lang_ids) > 1:
            for lid in lang_ids:
                key = LANG_ID_TO_KEY.get(lid, str(lid))
                print(f"  {key.upper()}: UR={te[f'UR_{key}']:.4f}  WR={te[f'WR_{key}']:.4f}  n={te[f'n_{key}']}")
                sel = langs == lid
                print_confusion(y_true[sel], y_pred[sel], LABELS, f"{key.upper()} only")
            print(f"  mean per-language UR = {te['UR_lang_mean']:.4f}")

        test_metrics = {k: v for k, v in te.items() if not k.startswith("_")}
        results = {
            **self._results_header(ckpt_path),
            "test": test_metrics,
            "test_ms_per_clip": 1000.0 * test_secs / max(te["n"], 1),
            **(extra or {}),
        }
        self._write_results(results)
        return results
