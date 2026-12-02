"""export_extension_model.py: calibration maths (always) and the ONNX round trip (needs onnxruntime)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import export_extension_model as ex
from tests.test_smoke import _make_tiny_backbone


def _synthetic_logits(n=4000, true_t=2.5, seed=0):
    """Labels drawn from softmax(z), logits reported as z * true_t (overconfident by true_t)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, size=(n, 4))
    labels = np.array([rng.choice(4, p=p) for p in ex.softmax(z)])
    return z * true_t, labels


def test_fit_temperature_recovers_overconfidence():
    logits, labels = _synthetic_logits()
    t = ex.fit_temperature(logits, labels)
    assert abs(t - 2.5) < 0.25
    assert ex.nll(logits, labels, t) < ex.nll(logits, labels, 1.0)
    assert ex.ece(ex.softmax(logits, t), labels) < ex.ece(ex.softmax(logits), labels)


def test_abstain_threshold_hits_coverage():
    logits, labels = _synthetic_logits()
    probs = ex.softmax(logits, 2.5)
    for coverage in (0.9, 0.8, 0.6):
        kept = probs.max(1) >= ex.abstain_threshold(probs, coverage)
        assert abs(kept.mean() - coverage) < 0.01
    assert ex.abstain_threshold(probs, 1.0) == 0.0
    rows = ex.risk_coverage(probs, labels)
    assert rows[0]["coverage"] == 1.0 and rows[-1]["acc"] >= rows[0]["acc"]  # abstaining keeps easier clips


def test_to_window_crops_long_clips_and_never_pads():
    n = int(ex.WINDOW_S * ex.SAMPLING_RATE)
    long = np.arange(n + 100, dtype=np.float32)
    assert len(ex.to_window(long)) == n and ex.to_window(long)[0] == 50
    assert len(ex.to_window(np.ones(1000, dtype=np.float32))) == 1000


def test_calibration_only_preserves_browser_model_metadata(tmp_path, monkeypatch):
    from mtkd4ser import models

    model = SimpleNamespace(eval=lambda: None, model_config={})
    logits, labels = _synthetic_logits(n=100)
    clip = np.zeros(ex.SAMPLING_RATE, dtype=np.float32)
    monkeypatch.setattr(models, "load_model_from_checkpoint", lambda *_: (model, {}))
    monkeypatch.setattr(ex, "dev_clips", lambda *_: ([clip] * len(labels), labels, np.zeros_like(labels)))
    monkeypatch.setattr(ex, "torch_logits", lambda *_: logits)

    checkpoint = tmp_path / "server.pth"
    out = tmp_path / "extension"
    out.mkdir()
    browser_meta = out / "model_meta.json"
    original = {"checkpoint": "browser.pth", "onnx": {"file": "model.onnx"}}
    browser_meta.write_text(json.dumps(original))

    assert ex.main(["--model", str(checkpoint), "--out", str(out), "--calibrate"]) == 0
    assert json.loads(browser_meta.read_text()) == original
    sidecar = json.loads((tmp_path / "server_meta.json").read_text())
    assert sidecar["checkpoint"] == checkpoint.name and sidecar["calibrated"] is True


def test_onnx_round_trip(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    backbone = tmp_path / "tiny"
    _make_tiny_backbone(str(backbone))
    from mtkd4ser.models import build_model
    model = build_model(str(backbone))
    ckpt = tmp_path / "tiny.pth"
    torch.save({"model_state_dict": model.model.state_dict(),
                "model_config": {"backbone": str(backbone), "num_layers": None},
                "config": {"PARADIGM": "FT", "LINGUALITY": "Multilingual"}}, ckpt)
    out = tmp_path / "ext"
    status = ex.main(["--model", str(ckpt), "--out", str(out), "--int8", "--synthetic", "--fixtures", "3"])
    assert status == 0
    meta = json.loads((out / "model_meta.json").read_text())
    assert meta["onnx"]["max_abs_prob_diff"] < ex.PARITY_ATOL and meta["calibrated"] is False
    assert (out / "model.int8.onnx").is_file()
    fixtures = json.loads((out / "fixtures.json").read_text())
    assert len(fixtures["clips"]) == 3
    lengths = {len(c["audio_f32_b64"]) for c in fixtures["clips"]}
    assert len(lengths) > 1  # variable-length clips run through the same dynamic-length graph


def test_bake_parametrizations_keeps_outputs(tmp_path):
    """Weight-norm is folded in place (a deepcopy would share the Parametrized* class and break the original)."""
    from torch.nn.utils import parametrize
    from mtkd4ser.models import build_model
    backbone = tmp_path / "tiny"
    _make_tiny_backbone(str(backbone))
    model = build_model(str(backbone)).eval()
    assert any(parametrize.is_parametrized(m) for m in model.modules())
    x = torch.randn(1, 16_000) * 0.1
    mask = torch.ones_like(x, dtype=torch.long)
    with torch.no_grad():
        before = model(x, mask)
        ex.bake_parametrizations(model)
        after = model(x, mask)
    assert not any(parametrize.is_parametrized(m) for m in model.modules())
    assert torch.allclose(before, after, atol=1e-5)
