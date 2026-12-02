"""Checkpoint format: the payload round trip and reading the config without loading the weights."""

import torch

from mtkd4ser.checkpoints import checkpoint_config, checkpoint_payload, load_checkpoint


def test_checkpoint_config(tmp_path):
    path = tmp_path / "c.pth"
    torch.save({"model_state_dict": {}, "config": {"SESSION": 2}}, path)
    assert checkpoint_config(str(path)) == {"SESSION": 2}
    torch.save({"model_state_dict": {}}, path)
    assert checkpoint_config(str(path)) is None


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(2, 4)
        self.model_config = {"backbone": "tiny", "num_layers": None}


def test_payload_roundtrip(tmp_path):
    model = _Tiny()
    opt = torch.optim.AdamW(model.parameters())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    payload = checkpoint_payload(model, opt, sched, scaler, epoch=3, select_key="UR_lang_mean",
                                 val={"UR": 0.5, "UR_lang_mean": 0.6}, best=0.6, no_improve=0,
                                 is_best=True, config={"SEED": 42},
                                 history=[{"epoch": 3, "sec": 1.0}], train_sec=12.5)
    path = tmp_path / "c.pth"
    torch.save(payload, path)
    ckpt = load_checkpoint(str(path), "cpu")
    # keys read by models.load_model_from_checkpoint and pipeline.Trainer (_try_resume / fit)
    for key in ("model_state_dict", "model_config", "optimizer_state_dict", "scheduler_state_dict",
                "scaler_state_dict", "epoch", "best_select", "best_ur", "epochs_no_improve"):
        assert key in ckpt
    assert ckpt["epoch"] == 3 and ckpt["val_select"] == 0.6 and ckpt["val_ur"] == 0.5
    # resume restores the epoch history and the time-budget clock (pipeline.Trainer._try_resume)
    assert ckpt["history"] == [{"epoch": 3, "sec": 1.0}] and ckpt["train_sec"] == 12.5
    model2 = _Tiny()
    model2.model.load_state_dict(ckpt["model_state_dict"])
    assert torch.equal(model2.model.weight, model.model.weight)
