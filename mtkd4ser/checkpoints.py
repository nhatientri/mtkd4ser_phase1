"""
checkpoints.py – the checkpoint file format and loading.

A checkpoint is a dict built by checkpoint_payload(); models.load_model_from_checkpoint and
pipeline.Trainer read it back through load_checkpoint(). Checkpoints are referenced by local path.
"""

import os

import torch


def ensure_dir(path):
    """Create `path` (a directory) or the parent directory of `path` (a file)."""
    os.makedirs(os.path.dirname(path) if os.path.splitext(path)[1] else path,
                exist_ok=True)


# ---------------------------------------------------------------------------
# File format
# ---------------------------------------------------------------------------

def checkpoint_payload(model, optimizer, scheduler, scaler, *, epoch, select_key, val, best,
                       no_improve, is_best, config: dict) -> dict:
    """Everything needed to rebuild the model (model_config) and to resume training."""
    return {
        "epoch": epoch,
        "model_state_dict": model.model.state_dict(),
        "model_config": model.model_config,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "select_key": select_key,
        "val_select": val[select_key],
        "val_ur": val["UR"],
        "best_select": best,
        "best_ur": best,  # kept for older tooling
        "epochs_no_improve": no_improve,
        "is_best": is_best,
        "config": config,
    }


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location=device)


def checkpoint_config(path) -> dict | None:
    """The training config stored in a checkpoint. Memory-mapped, so the weights are not read."""
    try:
        ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except (TypeError, RuntimeError):  # torch < 2.1, or a legacy (non-zip) checkpoint file
        ckpt = load_checkpoint(path, "cpu")
    return ckpt.get("config")
