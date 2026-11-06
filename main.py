"""
main.py – MTKD4SER Phase 1 entry point.

Examples
--------
# 1. Teachers (full wav2vec2-base)
python main.py --PARADIGM FT --LANGUAGE EN --SESSION 1
python main.py --PARADIGM FT --LANGUAGE FR --CAFE_FOLD 1

# 2. Baseline every MTKD result must beat: multilingual fine-tuning, no teachers
python main.py --PARADIGM FT --LINGUALITY Multilingual --SESSION 1 --CAFE_FOLD 1

# 3. MTKD student (same size as the teachers)
python main.py --PARADIGM MTKD --LINGUALITY Multilingual --ROUTING language \
    --TEACHER_EN_CKPT checkpoints/FT_Monolingual_EN_S1_wav2vec2-base_seed42.pth \
    --TEACHER_FR_CKPT checkpoints/FT_Monolingual_FR_F1_wav2vec2-base_seed42.pth

# 4. Smaller, faster students (teacher logits are cached, so only the student trains)
python main.py ... --BACKBONE facebook/wav2vec2-base --NUM_LAYERS 4
python main.py ... --BACKBONE ntu-spml/distilhubert

# 5. Evaluate a saved model
python main.py --PARADIGM MTKD --LINGUALITY Multilingual --TRAINING 0 --STUDENT_CKPT <path>

# 6. Compare runs
python summarize_results.py --SAVE_DIR checkpoints
"""

import os
import warnings

import torch

from mtkd4ser.config import parse_args, run_name
from mtkd4ser.data import add_transfer_fr, load_task_dataset, oof_train_split, prepare_features
from mtkd4ser.distill import make_router
from mtkd4ser.models import build_model, load_model_from_checkpoint, load_teacher
from mtkd4ser.pipeline import Trainer
from mtkd4ser.runtime import pick_device, set_seed
from mtkd4ser.teachers import stack_teacher_logits, teacher_checkpoints, teacher_diagnostics

# Silence only known-noisy third-party warnings (not everything)
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")


def main():
    cfg = parse_args()
    set_seed(cfg.SEED)
    if cfg.HF_DATASET_REPO:
        os.environ["HF_DATASET_REPO"] = cfg.HF_DATASET_REPO
    hf_repo = cfg.HF_DATASET_REPO or os.environ.get("HF_DATASET_REPO")

    device = pick_device()
    print(f"Device: {device} | run: {run_name(cfg)}")

    # teachers are resolved and fold-checked before any audio is decoded, so mistakes fail fast
    t_ckpts = teacher_checkpoints(cfg) if cfg.TRAINING else {}
    if cfg.TEACHER_DEV_DIAG and any(len(p) > 1 for p in t_ckpts.values()):
        # out-of-fold teachers are split by train speaker; dev has 1–2 speakers, so there is no
        # single teacher per dev clip to report on
        raise ValueError("--TEACHER_DEV_DIAG 1 does not support out-of-fold teacher lists")

    # ------------------------------------------------------------------ data
    raw = load_task_dataset(cfg.LINGUALITY, cfg.LANGUAGE, cfg.SESSION, cfg.CAFE_FOLD, hf_repo)
    print(raw)
    splits = prepare_features(raw, max_duration=cfg.MAX_DURATION)
    if cfg.OOF_K and cfg.TRAINING:
        splits["train"] = oof_train_split(splits["train"], cfg.OOF_K, cfg.OOF_FOLD)
    if cfg.TRANSFER_FR and cfg.TRAINING:      # B021: unlabelled French segments, labelled by the teachers
        if not t_ckpts or "fr" not in t_ckpts or cfg.MIXUP or cfg.KD_GATE != "none" or cfg.OOF_K:
            raise ValueError("--TRANSFER_FR needs an FR teacher and does not combine with --MIXUP, --KD_GATE or OOF_K")
        splits["train"] = add_transfer_fr(splits["train"], cfg.TRANSFER_FR, cfg.TRANSFER_SEG_SEC, cfg.MAX_DURATION)
        print(f"train + {cfg.TRANSFER_FR} unlabelled MLS French segments = {len(splits['train'])} clips")

    # ------------------------------------------------------------------ evaluation only
    if not cfg.TRAINING:
        path = cfg.STUDENT_CKPT or os.path.join(cfg.SAVE_DIR, f"{run_name(cfg)}.pth")
        model, _ = load_model_from_checkpoint(path, device, fallback_backbone=cfg.BACKBONE,
                                              fallback_num_layers=cfg.NUM_LAYERS or None)
        Trainer(cfg, model, splits, device).test(ckpt_path=path)
        return

    # ------------------------------------------------------------------ teachers → cached logits
    teacher_logits, router, cache_sec, diag = None, None, 0.0, None
    if t_ckpts:
        teacher_logits, cache_sec = stack_teacher_logits(t_ckpts, splits["train"], device, cfg)   # (N, K, C)
        langs = list(t_ckpts.keys())
        mode = cfg.ROUTING if cfg.PARADIGM == "MTKD" else "uniform"           # KD = 1 teacher
        router = make_router(mode, langs, cfg.COSINE_TAU, cfg.CONF_TAU)
        # soft-label stats of the exact targets the student is trained on (CHANGE14)
        diag = {"train": teacher_diagnostics(teacher_logits, langs, splits["train"], cfg.TEMPERATURE)}
        if cfg.TEACHER_DEV_DIAG:
            dev_logits, _ = stack_teacher_logits(t_ckpts, splits["dev"], device, cfg)
            diag["dev"] = teacher_diagnostics(dev_logits, langs, splits["dev"], cfg.TEMPERATURE, with_probs=True)

    # ------------------------------------------------------------------ student / model
    model = build_model(cfg.BACKBONE, cfg.NUM_LAYERS or None, device)
    live = None
    if cfg.MIXUP and t_ckpts:   # B017: teachers run online on the mixed audio
        if any(len(p) > 1 for p in t_ckpts.values()) or cfg.KD_GATE != "none":
            raise ValueError("--MIXUP 1 does not support out-of-fold teacher lists or --KD_GATE")
        cuda = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda):        # loading teachers must not shift the student's RNG
            live = [load_teacher(p[0], device, cfg.TEACHER_BACKBONE) for p in t_ckpts.values()]
    Trainer(cfg, model, splits, device, teacher_logits, router, cache_sec, teacher_diag=diag,
            live_teachers=live).fit()


if __name__ == "__main__":
    main()
