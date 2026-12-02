"""
teachers.py – frozen teachers: checkpoint resolution, fold/OOF leakage checks and the train-set logit cache.

A teacher trained on another fold has seen the run's dev/test speakers, so it is refused before any
audio is decoded (out-of-fold teachers must also be listed in OOF_FOLD order).

Teachers are frozen, in eval mode and see un-augmented audio, so their logits are the same
every epoch. They are therefore computed ONCE (compute_teacher_logits), cached to disk, and
the teachers are removed from GPU memory before the student starts training. Distillation
then costs about the same per epoch as plain fine-tuning, whatever the routing mode.
"""

import hashlib
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoints import checkpoint_config, checkpoint_model_config
from .config import Config
from .constants import LANG_ID_TO_KEY, LANG_IDS, NUM_CLASSES
from .data import speaker_folds
from .models import load_teacher
from .runtime import autocast, sync
from .utils import as_torch_dataset, calibration_metrics, collate_fn


# ---------------------------------------------------------------------------
# Teacher checkpoints and leakage checks
# ---------------------------------------------------------------------------

def teacher_checkpoints(cfg: Config) -> dict[str, list[str]]:
    """key -> checkpoint paths; more than one path = out-of-fold teachers (OOF_FOLD 1..K, in order)."""
    if cfg.PARADIGM == "KD":
        refs = {"teacher": cfg.TEACHER_CKPT}
    elif cfg.PARADIGM == "MTKD":
        refs = {"en": cfg.TEACHER_EN_CKPT, "fr": cfg.TEACHER_FR_CKPT}
    else:
        return {}
    out = {}
    for key, ref in refs.items():
        flag = "--TEACHER_CKPT" if key == "teacher" else f"--TEACHER_{key.upper()}_CKPT"
        paths = []
        for one in (ref.split(",") if ref else [None]):
            path = one.strip() if one else None
            if not path or not os.path.isfile(path):
                raise FileNotFoundError(f"[{cfg.PARADIGM}] teacher checkpoint for '{key}' not found: {one!r} ({flag})")
            _check_teacher_folds(cfg, key, path)
            paths.append(path)
        if len(paths) > 1:
            _check_oof_teachers(key, paths)
        out[key] = paths
    return out


def _check_oof_teachers(key: str, paths: list[str]):
    """The i-th checkpoint must have been trained with OOF_FOLD=i+1 of the same OOF_K."""
    for i, path in enumerate(paths):
        t = checkpoint_config(path) or {}
        if t.get("OOF_K") != len(paths) or t.get("OOF_FOLD") != i + 1:
            raise ValueError(f"teacher '{key}' #{i + 1} ({path}) has OOF_K={t.get('OOF_K')}, OOF_FOLD="
                             f"{t.get('OOF_FOLD')}; expected OOF_K={len(paths)}, OOF_FOLD={i + 1} (list them in order)")


def _data_folds(c: dict) -> dict:
    """The fold fields that decide which speakers a run trains on."""
    multi = c.get("LINGUALITY") == "Multilingual"
    folds = {}
    if multi or c.get("LANGUAGE") == "EN":
        folds["SESSION"] = c.get("SESSION")
    if multi or c.get("LANGUAGE") == "FR":
        folds["CAFE_FOLD"] = c.get("CAFE_FOLD")
    return folds


def _check_teacher_folds(cfg: Config, key: str, path: str):
    """A teacher trained on another fold has seen this run's dev/test speakers (leakage)."""
    t_cfg = checkpoint_config(path)
    if not t_cfg:
        print(f"[warn] teacher '{key}' ({path}) stores no config – cannot check that it uses the same folds.")
        return
    mine = _data_folds(cfg.to_dict())
    for field, value in _data_folds(t_cfg).items():
        if field in mine and mine[field] != value:
            raise ValueError(f"[{cfg.PARADIGM}] teacher '{key}' ({path}) was trained with {field}={value}, but this "
                             f"run uses {field}={mine[field]}: its training data contains this run's dev/test "
                             f"speakers. Use a teacher trained on {field}={mine[field]}.")


# ---------------------------------------------------------------------------
# Teacher logit cache
# ---------------------------------------------------------------------------

def _ckpt_stamp(path: str) -> list[str]:
    """The part of a cache key that changes whenever the checkpoint file does."""
    st = os.stat(path)
    return [os.path.abspath(path), str(st.st_size), str(int(st.st_mtime))]


def _teacher_stamp(path: str, cfg: Config) -> list[str]:
    """_ckpt_stamp, plus the fallback backbone for old checkpoints without model_config: those are rebuilt
    from --TEACHER_BACKBONE, so a different flag gives different logits. Checkpoints that store their
    architecture keep the plain stamp, so their existing cache files are still hit."""
    stamp = _ckpt_stamp(path)
    if not checkpoint_model_config(path):
        stamp.append(f"fallback_backbone={cfg.TEACHER_BACKBONE}")
    return stamp


def _cache_path(cfg: Config, parts: list[str], prefix: str = "") -> str:
    """SAVE_DIR/teacher_cache/<prefix><sha1 of '|'.join(parts), 16 hex>.pt (the folder is created)."""
    cache_dir = os.path.join(cfg.SAVE_DIR, "teacher_cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{prefix}{hashlib.sha1('|'.join(parts).encode()).hexdigest()[:16]}.pt")


def _save_cache(logits: torch.Tensor, path: str):
    """Write to a temporary file, then rename: two runs sharing a cache (e.g. two seeds started side by
    side on two GPUs) can never read a half-written file."""
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(logits, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def compute_teacher_logits(teacher_ckpt: str, dataset, device, cfg: Config) -> tuple[torch.Tensor, float]:
    """
    Returns (logits[N, C] indexed by the dataset's `idx` column, seconds spent).
    Cached under SAVE_DIR/teacher_cache/, keyed by checkpoint file + dataset fingerprint.
    """
    cache_path = _cache_path(cfg, [*_teacher_stamp(teacher_ckpt, cfg), str(getattr(dataset, "_fingerprint", "")),
                                   str(len(dataset))])
    if os.path.isfile(cache_path):
        print(f"[teacher] using cached logits {cache_path}")
        return torch.load(cache_path), 0.0

    t0 = time.time()
    teacher = load_teacher(teacher_ckpt, device, cfg.TEACHER_BACKBONE)
    logits = torch.zeros(len(dataset), NUM_CLASSES)
    _teacher_forward(teacher, dataset, device, cfg, logits, f"teacher logits ({os.path.basename(teacher_ckpt)})")
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    sync(device)
    secs = time.time() - t0
    _save_cache(logits, cache_path)

    # Diagnostic: teachers usually saw these exact clips during their own training, so they
    # tend to be near-certain here – which limits how much "dark knowledge" they transfer.
    labels = torch.zeros(len(dataset), dtype=torch.long)
    labels[torch.as_tensor(np.asarray(dataset["idx"]))] = torch.as_tensor(np.asarray(dataset["label"]))
    probs = logits.softmax(-1)
    lab = labels >= 0                          # unlabelled transfer clips (B021) have label −1
    acc = (probs.argmax(-1) == labels)[lab].float().mean().item()
    print(f"[teacher] {os.path.basename(teacher_ckpt)}: acc={acc:.3f}, mean max-prob="
          f"{probs.max(-1).values.mean().item():.3f} on {len(dataset)} clips  ({secs:.0f}s, cached to {cache_path})")
    return logits, secs


@torch.no_grad()
def _teacher_forward(teacher, dataset, device, cfg: Config, logits: torch.Tensor, desc: str):
    """Fill logits[idx] for every row of `dataset` (rows keep their global `idx`)."""
    loader = DataLoader(as_torch_dataset(dataset), batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
                        collate_fn=collate_fn, num_workers=cfg.NUM_WORKERS)
    for batch in tqdm(loader, desc=desc):
        with autocast(device, cfg.AMP):
            out = teacher(batch["input_values"].to(device), batch["attention_mask"].to(device))
        logits[batch["idx"]] = out.float().cpu()


def compute_oof_teacher_logits(teacher_ckpts: list[str], dataset, device, cfg: Config,
                               lang_id: int | None) -> tuple[torch.Tensor, float]:
    """
    Out-of-fold teacher logits[N, C]. Teacher k (trained with OOF_FOLD=k) labels the own-language
    train clips of speaker group k, which it never saw; groups come from data.speaker_folds over
    that language's speakers, as in the teachers' own training. Other-language clips (never seen
    by any of these teachers) are labelled by teacher 1. Cached like compute_teacher_logits.
    """
    k = len(teacher_ckpts)
    stamps = [s for p in teacher_ckpts for s in _teacher_stamp(p, cfg)]
    cache_path = _cache_path(cfg, ["oof", *stamps, str(getattr(dataset, "_fingerprint", "")), str(len(dataset)),
                                   str(lang_id)], prefix="oof_")
    if os.path.isfile(cache_path):
        print(f"[teacher] using cached out-of-fold logits {cache_path}")
        return torch.load(cache_path), 0.0

    t0 = time.time()
    langs = np.asarray(dataset["language_id"])
    own = np.flatnonzero(langs == lang_id) if lang_id is not None else np.arange(len(dataset))
    other = np.setdiff1d(np.arange(len(dataset)), own)
    groups = speaker_folds(np.asarray(dataset["speaker_id"])[own], k)
    logits = torch.full((len(dataset), NUM_CLASSES), float("nan"))
    for i, path in enumerate(teacher_ckpts):
        teacher = load_teacher(path, device, cfg.TEACHER_BACKBONE)
        rows = own[groups == i + 1]
        if i == 0 and len(other):
            rows = np.concatenate([rows, other])
        _teacher_forward(teacher, dataset.select(rows), device, cfg, logits,
                         f"oof teacher {i + 1}/{k} ({os.path.basename(path)})")
        del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()
    sync(device)
    if torch.isnan(logits).any():
        raise RuntimeError("out-of-fold logits missing for some rows")
    secs = time.time() - t0
    _save_cache(logits, cache_path)

    labels = torch.as_tensor(np.asarray(dataset["label"]))[own]
    probs = logits[own].softmax(-1)
    acc = (probs.argmax(-1) == labels).float().mean().item()
    print(f"[teacher] out-of-fold x{k} ({os.path.basename(teacher_ckpts[0])}, ...): own-language train acc={acc:.3f}, "
          f"mean max-prob={probs.max(-1).values.mean().item():.3f}  ({secs:.0f}s, cached to {cache_path})")
    return logits, secs


def stack_teacher_logits(t_ckpts: dict[str, list[str]], dataset, device, cfg: Config) -> tuple[torch.Tensor, float]:
    """
    Cached logits of every teacher in t_ckpts order, stacked to (N, K, C); returns (logits, seconds).
    Runs under a forked RNG: building a teacher (random head init before load_state_dict) and its
    DataLoader draw from the global generator, so without the fork a cache miss, an extra dev pass
    (--TEACHER_DEV_DIAG) or two jobs racing for one cache would change the student's initialisation.
    """
    per_teacher, cache_sec = [], 0.0
    cuda = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda):
        for key, paths in t_ckpts.items():
            if len(paths) == 1:
                logits, secs = compute_teacher_logits(paths[0], dataset, device, cfg)
            else:
                logits, secs = compute_oof_teacher_logits(paths, dataset, device, cfg, LANG_IDS.get(key))
            per_teacher.append(logits)
            cache_sec += secs
    return torch.stack(per_teacher, dim=1), cache_sec


# ---------------------------------------------------------------------------
# Soft-label diagnostics (CHANGE14)
# ---------------------------------------------------------------------------

def teacher_diagnostics(teacher_logits: torch.Tensor, keys: list[str], dataset, temperature: float,
                        with_probs: bool = False) -> dict:
    """
    How informative and how well calibrated each teacher's soft labels are, per teacher and per
    language of the clips (teacher_logits is (N, K, C), indexed by the dataset's `idx` column):
      agree       share of clips whose top teacher class is the hard label
      p_true      mean teacher probability of the hard label (T = 1)
      offlabel_T  mean 1 − p_T(hard label) at the KD temperature: the part of the KD target the
                  hard label does not already give. Near 0 = a teacher that memorised these clips
                  adds little beyond the labels.
      NLL / Brier / ECE / conf   calibration at T = 1 (utils.calibration_metrics)
    with_probs adds each teacher's T = 1 probabilities in dataset row order, so per-clip analyses
    (student–teacher agreement) can be done offline.
    """
    idx = torch.as_tensor(np.asarray(dataset["idx"]), dtype=torch.long)
    labels = np.asarray(dataset["label"], dtype=np.int64)
    langs = np.asarray(dataset["language_id"])
    rows = np.arange(len(labels))
    labelled = labels >= 0                     # unlabelled transfer clips (label −1, B021) are reported apart
    out: dict = {"temperature": float(temperature)}
    for k, key in enumerate(keys):
        z = teacher_logits[idx, k].float()
        p1, p_t = z.softmax(-1).numpy(), (z / temperature).softmax(-1).numpy()
        stats: dict = {}
        for lid in sorted(set(langs[~labelled].tolist())):
            sel = (langs == lid) & ~labelled
            top1 = np.bincount(p1[sel].argmax(1), minlength=p1.shape[1]) / sel.sum()
            stats[f"transfer_{LANG_ID_TO_KEY.get(lid, str(lid))}"] = {
                "n": int(sel.sum()), "conf": float(p1[sel].max(1).mean()), "top1_share": top1.tolist()}
        for lid in sorted(set(langs[labelled].tolist())):
            sel = (langs == lid) & labelled
            t = labels[sel]
            off = 1.0 - p_t[sel][rows[: len(t)], t]
            stats[LANG_ID_TO_KEY.get(lid, str(lid))] = {
                "n": int(sel.sum()),
                "agree": float((p1[sel].argmax(1) == t).mean()),
                "p_true": float(p1[sel][rows[: len(t)], t].mean()),
                "offlabel_T": float(off.mean()),
                "offlabel_T_sd": float(off.std(ddof=1)) if len(off) > 1 else 0.0,   # for a CI of the mean
                **calibration_metrics(t, p1[sel]),
            }
        if with_probs:
            stats["probs"] = np.round(p1, 4).tolist()
        out[key] = stats
    return out
