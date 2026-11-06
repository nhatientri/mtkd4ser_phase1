"""
utils.py – batching and metrics.
"""

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from .constants import LANG_ID_TO_KEY, NUM_CLASSES


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

LOADER_COLUMNS = ["input_values", "label", "language_id", "idx"]


def as_torch_dataset(ds):
    return ds.with_format("numpy", columns=[c for c in LOADER_COLUMNS if c in ds.column_names])


def mix_within_language(x, mask, lang_ids):
    """
    Mixup for function matching (B017): clip i becomes λ_i·x_i + (1 − λ_i)·x_j, with j a random clip of the
    same language in the batch (possibly i itself) and λ_i ~ U(0, 1). The mask is the union of the two masks.
    Returns (x_mix, mask_mix, lam (B,), partner (B,)). Same-language pairs keep language routing valid.
    """
    partner = torch.arange(len(lang_ids))
    lid = lang_ids.cpu()
    for l in lid.unique():
        rows = (lid == l).nonzero(as_tuple=True)[0]
        partner[rows] = rows[torch.randperm(len(rows))]
    lam = torch.rand(len(lang_ids)).to(x.device)
    partner = partner.to(x.device)
    x_mix = lam[:, None] * x + (1.0 - lam[:, None]) * x[partner]
    return x_mix, torch.maximum(mask, mask[partner]), lam, partner


def collate_fn(batch):
    """
    Pad raw waveforms to the longest clip in *this batch* and build an attention mask
    (1 = real audio, 0 = padding). The mask is passed to the model so that padding is
    ignored by self-attention and by the mean-pooling in the classification head.
    """
    lengths = torch.tensor([len(ex["input_values"]) for ex in batch], dtype=torch.long)
    max_len = int(lengths.max())
    inputs = torch.zeros(len(batch), max_len, dtype=torch.float32)
    for i, ex in enumerate(batch):
        x = torch.as_tensor(np.asarray(ex["input_values"], dtype=np.float32))
        inputs[i, : len(x)] = x
    attention_mask = (torch.arange(max_len)[None, :] < lengths[:, None]).long()

    out = {
        "input_values": inputs,
        "attention_mask": attention_mask,
        "label": torch.tensor([int(ex["label"]) for ex in batch], dtype=torch.long),
        "language_id": torch.tensor([int(ex.get("language_id", 0)) for ex in batch], dtype=torch.long),
    }
    if "idx" in batch[0]:
        out["idx"] = torch.tensor([int(ex["idx"]) for ex in batch], dtype=torch.long)
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

ECE_BINS = 15
CALIBRATION_KEYS = ("NLL", "Brier", "ECE", "conf")


def calibration_metrics(y_true, probs, n_bins: int = ECE_BINS) -> dict:
    """
    How well the predicted class probabilities (N, C) match reality:
      NLL   = mean −log p(true class)
      Brier = mean Σ_c (p_c − 1[c = true])², in [0, 2]
      ECE   = expected calibration error: |accuracy − mean confidence| per equal-width
              confidence bin, weighted by the share of clips in the bin
      conf  = mean max-probability (compare with acc: conf > acc means overconfident)
    """
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if len(t) == 0:
        return {k: float("nan") for k in CALIBRATION_KEYS}
    p_true = p[np.arange(len(t)), t]
    conf, correct = p.max(axis=1), p.argmax(axis=1) == t
    bins = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    ece = sum(abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(n_bins) if (bins == b).any())
    return {
        "NLL": float(-np.log(np.clip(p_true, 1e-12, None)).mean()),
        "Brier": float(((p - np.eye(p.shape[1])[t]) ** 2).sum(axis=1).mean()),
        "ECE": float(ece),
        "conf": float(conf.mean()),
    }


def compute_metrics(y_true, y_pred, lang_ids=None, probs=None) -> dict:
    """
    UR = unweighted (macro) recall, WR = weighted recall, acc, F1 = macro-F1 (over the classes
    present, like UR; unlike UR it also penalises false alarms, e.g. predicting "neutral" too often).
    If probs (N, C) is given, also the calibration metrics NLL / Brier / ECE / conf.
    If lang_ids is given, also every metric per language (UR_en, F1_fr, ECE_en, ...) and
    UR_lang_mean = mean of per-language UR (the model-selection metric for
    multilingual runs, so the small FR set is not drowned out by EN).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probs = None if probs is None else np.asarray(probs)
    labels = list(range(NUM_CLASSES))

    def _block(t, p, pr):
        if len(t) == 0:
            out = {"UR": float("nan"), "WR": float("nan"), "acc": float("nan"), "F1": float("nan"), "n": 0}
        else:
            present = sorted(set(t.tolist()))
            out = {
                "UR": float(recall_score(t, p, labels=present, average="macro", zero_division=0)),
                "WR": float(recall_score(t, p, labels=labels, average="weighted", zero_division=0)),
                "acc": float((t == p).mean()),
                "F1": float(f1_score(t, p, labels=present, average="macro", zero_division=0)),
                "n": int(len(t)),
            }
        if pr is not None:
            out.update(calibration_metrics(t, pr))
        return out

    out = _block(y_true, y_pred, probs)

    if lang_ids is not None:
        lang_ids = np.asarray(lang_ids)
        per_lang_ur = []
        for lid in sorted(set(lang_ids.tolist())):
            key = LANG_ID_TO_KEY.get(lid, str(lid))
            sel = lang_ids == lid
            b = _block(y_true[sel], y_pred[sel], None if probs is None else probs[sel])
            for name, value in b.items():
                out[f"{name}_{key}"] = value
            per_lang_ur.append(b["UR"])
        out["UR_lang_mean"] = float(np.mean(per_lang_ur)) if per_lang_ur else out["UR"]
    return out


def print_confusion(y_true, y_pred, label_names=None, title="Confusion matrix"):
    labels = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    names = label_names or [str(i) for i in labels]
    w = max(len(n) for n in names) + 2
    print(f"{title} (rows = true, cols = predicted)")
    print(" " * w + "".join(f"{n[:7]:>9}" for n in names))
    for n, row in zip(names, cm):
        print(f"{n:<{w}}" + "".join(f"{v:>9d}" for v in row))
    return cm
