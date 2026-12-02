"""Collate / attention-mask / normalisation / metrics tests.  Run:  pytest -q tests"""

import numpy as np
import torch

from mtkd4ser.models import SERModel
from mtkd4ser.utils import collate_fn, compute_metrics


def _ex(n, label=0, lang=0, idx=0):
    return {"input_values": np.ones(n, dtype=np.float32), "label": label, "language_id": lang, "idx": idx}


def test_collate_pads_to_batch_max_with_mask():
    b = collate_fn([_ex(3, 1, 0, 7), _ex(5, 2, 2, 8)])
    assert b["input_values"].shape == (2, 5)                 # longest in batch, not 20 s
    assert b["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert b["input_values"][0, 3:].abs().sum() == 0
    assert b["label"].tolist() == [1, 2]
    assert b["language_id"].tolist() == [0, 2]
    assert b["idx"].tolist() == [7, 8]                       # original order kept (needed for teacher cache)


def test_masked_normalisation_ignores_padding():
    x = torch.tensor([[1., 2., 3., 0., 0.], [1., 2., 3., 4., 5.]])
    m = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    y = SERModel._normalize(x, m)
    assert torch.allclose(y[0, :3].mean(), torch.tensor(0.), atol=1e-6)
    assert torch.allclose(y[0, :3].std(unbiased=False), torch.tensor(1.), atol=1e-3)
    assert y[0, 3:].abs().sum() == 0                          # padding stays zero
    # same clip, padded or not, normalises identically
    y_short = SERModel._normalize(x[:1, :3], m[:1, :3])
    assert torch.allclose(y[0, :3], y_short[0], atol=1e-6)


def test_per_language_metrics():
    y_true = [0, 1, 2, 3, 0, 1, 2, 3]
    y_pred = [0, 1, 2, 3, 1, 1, 1, 1]
    langs = [0, 0, 0, 0, 2, 2, 2, 2]
    m = compute_metrics(y_true, y_pred, langs)
    assert m["UR_en"] == 1.0
    assert m["UR_fr"] == 0.25
    assert abs(m["UR_lang_mean"] - 0.625) < 1e-9
    assert m["n_en"] == 4 and m["n_fr"] == 4
    # macro-F1: perfect on EN; on FR only class 1 is ever predicted (precision 1/4, recall 1) → F1 0.4 / 4
    assert m["F1_en"] == 1.0 and abs(m["F1_fr"] - 0.1) < 1e-9
    assert "ECE" not in m                                   # calibration only when probabilities are given


def test_calibration_metrics():
    from mtkd4ser.utils import calibration_metrics
    y = [0, 0, 1, 1]
    perfect = np.eye(4)[y]
    m = calibration_metrics(y, perfect)
    assert m["ECE"] == 0.0 and m["Brier"] == 0.0 and m["NLL"] < 1e-9 and m["conf"] == 1.0
    # always 90% sure, right half the time → overconfident by 0.4
    p = np.full((4, 4), 0.1 / 3)
    p[[0, 1, 2, 3], [0, 0, 0, 0]] = 0.9
    m = calibration_metrics(y, p)
    assert abs(m["ECE"] - 0.4) < 1e-9 and abs(m["conf"] - 0.9) < 1e-9
    assert abs(m["NLL"] - (-np.log(0.9) - np.log(0.1 / 3)) / 2) < 1e-9


def test_metrics_with_probs_per_language():
    y_true, langs = [0, 1, 0, 1], [0, 0, 2, 2]
    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.97, 0.01, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01]])
    m = compute_metrics(y_true, probs.argmax(1), langs, probs)
    assert abs(m["ECE_en"] - 0.3) < 1e-9 and abs(m["conf_fr"] - 0.97) < 1e-9
    assert m["ECE_fr"] > m["ECE_en"] and {"NLL", "Brier", "ECE", "conf", "F1"} <= set(m)


def test_mix_within_language_pairs_same_language_and_unions_masks():
    import torch
    from mtkd4ser.utils import mix_within_language
    torch.manual_seed(0)
    x = torch.randn(6, 10)
    m = torch.ones(6, 10, dtype=torch.long)
    m[0, 4:] = 0
    x[0, 4:] = 0.0
    lid = torch.tensor([0, 0, 0, 2, 2, 2])
    xm, mm, lam, partner = mix_within_language(x, m, lid)
    assert (lid[partner] == lid).all()                                  # never mixes EN with FR
    assert torch.allclose(xm, lam[:, None] * x + (1 - lam[:, None]) * x[partner])
    assert torch.equal(mm, torch.maximum(m, m[partner]))
    assert ((lam >= 0) & (lam <= 1)).all()
