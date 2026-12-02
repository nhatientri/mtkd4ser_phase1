"""MFCC baseline (CHANGE13): plugs into SERModel, ignores padding, rebuilds from a checkpoint.  Run:  pytest -q tests"""

import pytest
import torch

from mtkd4ser.models import build_model, load_model_from_checkpoint


def _model():
    torch.manual_seed(0)
    return build_model("mfcc-cnn").eval()


def test_shape_and_size():
    model = _model()
    x = torch.randn(3, 16000)
    m = torch.ones(3, 16000, dtype=torch.long)
    assert model(x, m).shape == (3, 4)
    assert model.num_parameters() < 1_000_000
    assert model.model_config == {"backbone": "mfcc-cnn", "num_layers": None}


def test_padding_does_not_change_logits():
    model = _model()
    a, b = torch.randn(16000), torch.randn(25600)                    # 1.0 s and 1.6 s
    x = torch.zeros(2, 25600)
    x[0, :16000], x[1] = a, b
    m = torch.zeros(2, 25600, dtype=torch.long)
    m[0, :16000], m[1] = 1, 1
    with torch.no_grad():
        batched = model(x, m)
        alone = model(a[None], torch.ones(1, 16000, dtype=torch.long))
    assert torch.allclose(batched[0], alone[0], atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 autocast path is CUDA-only")
def test_fp16_autocast_matches_fp32():
    from mtkd4ser.runtime import autocast
    model = _model()
    x = torch.randn(2, 25600)
    m = torch.ones(2, 25600, dtype=torch.long)
    m[0, 16000:] = 0
    x[0, 16000:] = 0
    with torch.no_grad():
        ref = model(x, m)
        gpu = model.to("cuda")
        with autocast(torch.device("cuda"), True):
            half = gpu(x.cuda(), m.cuda()).float().cpu()
    assert torch.isfinite(half).all()
    assert torch.allclose(half, ref, atol=1e-2)


def test_rebuilds_from_checkpoint(tmp_path):
    model = _model()
    path = str(tmp_path / "mfcc.pth")
    torch.save({"model_state_dict": model.model.state_dict(), "model_config": model.model_config}, path)
    rebuilt, _ = load_model_from_checkpoint(path)
    rebuilt.eval()
    x = torch.randn(2, 12000)
    m = torch.ones(2, 12000, dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(model(x, m), rebuilt(x, m))


def test_num_layers_is_rejected():
    with pytest.raises(ValueError, match="NUM_LAYERS"):
        build_model("mfcc-cnn", num_layers=2)
