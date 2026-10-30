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
python main.py --PARADIGM MTKD --LINGUALITY Multilingual --TRAINING 0 --STUDENT_CKPT <path or W&B artifact>

# 6. Compare runs
python summarize_results.py --SAVE_DIR checkpoints
"""

import os
import warnings

from mtkd4ser.config import parse_args, run_name
from mtkd4ser.data import load_task_dataset, oof_train_split, prepare_features
from mtkd4ser.distill import make_router
from mtkd4ser.models import build_model, load_model_from_checkpoint
from mtkd4ser.pipeline import Trainer
from mtkd4ser.runtime import pick_device, set_seed
from mtkd4ser.teachers import stack_teacher_logits, teacher_checkpoints
from mtkd4ser.tracking import resolve_for_config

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

    # ------------------------------------------------------------------ data
    raw = load_task_dataset(cfg.LINGUALITY, cfg.LANGUAGE, cfg.SESSION, cfg.CAFE_FOLD, hf_repo)
    print(raw)
    splits = prepare_features(raw, max_duration=cfg.MAX_DURATION)
    if cfg.OOF_K and cfg.TRAINING:
        splits["train"] = oof_train_split(splits["train"], cfg.OOF_K, cfg.OOF_FOLD)

    # ------------------------------------------------------------------ evaluation only
    if not cfg.TRAINING:
        ref = cfg.STUDENT_CKPT or os.path.join(cfg.SAVE_DIR, f"{run_name(cfg)}.pth")
        path = resolve_for_config(cfg, ref)
        model, _ = load_model_from_checkpoint(path, device, fallback_backbone=cfg.BACKBONE,
                                              fallback_num_layers=cfg.NUM_LAYERS or None)
        Trainer(cfg, model, splits, device).test(ckpt_path=path)
        return

    # ------------------------------------------------------------------ teachers → cached logits
    teacher_logits, router, cache_sec = None, None, 0.0
    if t_ckpts:
        teacher_logits, cache_sec = stack_teacher_logits(t_ckpts, splits["train"], device, cfg)   # (N, K, C)
        langs = list(t_ckpts.keys())
        mode = cfg.ROUTING if cfg.PARADIGM == "MTKD" else "uniform"           # KD = 1 teacher
        router = make_router(mode, langs, cfg.COSINE_TAU, cfg.CONF_TAU)

    # ------------------------------------------------------------------ student / model
    model = build_model(cfg.BACKBONE, cfg.NUM_LAYERS or None, device)
    Trainer(cfg, model, splits, device, teacher_logits, router, cache_sec).fit()


if __name__ == "__main__":
    main()
