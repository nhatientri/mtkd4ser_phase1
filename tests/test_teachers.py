"""Teacher checkpoints and the teacher-logit cache (offline, no teacher is run).  Run:  pytest -q tests"""

import os

import numpy as np
import torch

from mtkd4ser import teachers
from mtkd4ser.config import Config
from mtkd4ser.constants import LANG_IDS, NUM_CLASSES


def test_cache_path_pins_the_key_format(tmp_path):
    # The literals pin the cache-key format (sha1 of the '|'-joined parts, 16 hex): if they change,
    # every existing SAVE_DIR/teacher_cache/*.pt file stops being hit and teachers re-run.
    cfg = Config(SAVE_DIR=str(tmp_path))
    single = ["/ckpt/FT_EN.pth", "123", "1700000000", "fp0", "16"]
    oof = ["oof", "/ckpt/t_1.pth", "10", "1700000000", "/ckpt/t_2.pth", "11", "1700000001", "fp0", "16", "0"]
    assert teachers._cache_path(cfg, single) == str(tmp_path / "teacher_cache" / "8f39a93d0325008d.pt")
    assert teachers._cache_path(cfg, oof, prefix="oof_") == str(tmp_path / "teacher_cache" / "oof_c25cb328bb4802d7.pt")
    assert os.path.isdir(tmp_path / "teacher_cache")


def test_ckpt_stamp(tmp_path):
    path = tmp_path / "t.pth"
    path.write_bytes(b"12345")
    os.utime(path, (1_700_000_000.7, 1_700_000_000.7))
    assert teachers._ckpt_stamp(str(path)) == [os.path.abspath(path), "5", "1700000000"]


def test_teacher_stamp_adds_fallback_backbone_only_without_model_config(tmp_path):
    new, old = tmp_path / "new.pth", tmp_path / "old.pth"
    torch.save({"model_state_dict": {}, "model_config": {"backbone": "b", "num_layers": None}}, new)
    torch.save({"model_state_dict": {}}, old)
    cfg = Config(TEACHER_BACKBONE="microsoft/wavlm-base-plus")
    assert teachers._teacher_stamp(str(new), cfg) == teachers._ckpt_stamp(str(new))   # existing caches still hit
    assert teachers._teacher_stamp(str(old), cfg) == [*teachers._ckpt_stamp(str(old)),
                                                      "fallback_backbone=microsoft/wavlm-base-plus"]


def test_stack_teacher_logits_order_and_oof_routing(monkeypatch):
    N, calls = 3, []

    def single(path, dataset, device, cfg):
        calls.append(("single", path))
        return torch.full((N, NUM_CLASSES), float(len(calls))), 1.5

    def oof(paths, dataset, device, cfg, lang_id):
        calls.append(("oof", tuple(paths), lang_id))
        return torch.full((N, NUM_CLASSES), float(len(calls))), 2.0

    monkeypatch.setattr(teachers, "compute_teacher_logits", single)
    monkeypatch.setattr(teachers, "compute_oof_teacher_logits", oof)
    logits, secs = teachers.stack_teacher_logits({"en": ["en.pth"], "fr": ["f1.pth", "f2.pth"]}, None, "cpu", Config())
    assert logits.shape == (N, 2, NUM_CLASSES)
    assert torch.all(logits[:, 0] == 1.0) and torch.all(logits[:, 1] == 2.0)        # dict order = teacher order
    assert calls == [("single", "en.pth"), ("oof", ("f1.pth", "f2.pth"), LANG_IDS["fr"])]
    assert secs == 3.5


def test_no_teachers_for_fine_tuning():
    assert teachers.teacher_checkpoints(Config(PARADIGM="FT")) == {}


def test_cache_write_is_atomic(tmp_path):
    path = str(tmp_path / "c.pt")
    teachers._save_cache(torch.arange(8.0).view(2, 4), path)
    assert torch.equal(torch.load(path), torch.arange(8.0).view(2, 4))
    assert os.listdir(tmp_path) == ["c.pt"]                           # no temporary file left behind


def test_teacher_diagnostics_memorised_vs_soft():
    """A teacher with huge margins on the label (memorised its clips) leaves almost no off-label mass."""
    from datasets import Dataset
    labels = [0, 1, 2, 3, 0, 1]
    langs = [LANG_IDS["en"]] * 4 + [LANG_IDS["fr"]] * 2
    ds = Dataset.from_dict({"label": labels, "language_id": langs, "idx": [5, 4, 3, 2, 1, 0]})   # rows ≠ idx order
    logits = torch.zeros(6, 2, NUM_CLASSES)
    for row, (y, i) in enumerate(zip(labels, ds["idx"])):
        logits[i, 0, y] = 30.0      # teacher 0: memorised (margin 30 → still near one-hot at T=5)
        logits[i, 1, y] = 2.0       # teacher 1: soft
    d = teachers.teacher_diagnostics(logits, ["en", "fr"], ds, temperature=5.0, with_probs=True)
    hard, soft = d["en"]["en"], d["fr"]["en"]
    assert hard["agree"] == soft["agree"] == 1.0 and hard["n"] == 4 and d["en"]["fr"]["n"] == 2
    assert hard["offlabel_T"] < 0.05 < 0.5 < soft["offlabel_T"]
    # soft teacher: always right but only e²/(e²+3) = 0.711 sure → underconfident by 0.289
    assert hard["conf"] > 0.99 and abs(soft["ECE"] - (1 - np.exp(2) / (np.exp(2) + 3))) < 1e-6
    assert len(d["en"]["probs"]) == 6 and abs(sum(d["en"]["probs"][0]) - 1) < 1e-3
    assert d["temperature"] == 5.0
