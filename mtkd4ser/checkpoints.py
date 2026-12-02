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
                       no_improve, is_best, config: dict, history: list | None = None,
                       train_sec: float = 0.0) -> dict:
    """Everything needed to rebuild the model (model_config) and to resume training. history (per-epoch
    metrics so far) and train_sec (training seconds used) let a resumed run keep its full history and
    time budget; older checkpoints lack them and resume with an empty history."""
    return {
        "history": list(history or []),
        "train_sec": float(train_sec),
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
        # Older tooling reads "best_ur" as the best SELECTION value (selection was always UR then).
        # It equals best_select, which is UR_lang_mean for multilingual runs; it is not the best epoch's UR.
        "best_ur": best,
        "epochs_no_improve": no_improve,
        "is_best": is_best,
        "config": config,
    }


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location=device)


def _peek(path) -> dict:
    """The checkpoint dict, memory-mapped so the weights are not read."""
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except (TypeError, RuntimeError):  # torch < 2.1, or a legacy (non-zip) checkpoint file
        return load_checkpoint(path, "cpu")


def checkpoint_config(path) -> dict | None:
    """The training config stored in a checkpoint. Memory-mapped, so the weights are not read."""
    return _peek(path).get("config")


def checkpoint_model_config(path) -> dict | None:
    """The architecture stored in a checkpoint (None for old checkpoints, which fall back to a backbone flag)."""
    return _peek(path).get("model_config")
