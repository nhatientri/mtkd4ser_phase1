"""
config.py – one typed config object for every run (replaces the `hyperparam` dict).

The CLI flags are generated from the dataclass fields, so `--FIELD value` works for
every field below. The full config is saved inside every checkpoint and results file.
"""

import argparse
from dataclasses import asdict, dataclass, fields

FROZEN_PROBE_PREFIX = "probe:"


@dataclass
class Config:
    # ---- what to train
    PARADIGM: str = "FT"                    # FT | KD | MTKD
    LANGUAGE: str = "EN"                    # EN | FR  (Monolingual only)
    LINGUALITY: str = "Monolingual"         # Monolingual | Multilingual (EN + FR)
    SESSION: int = 1                        # IEMOCAP leave-one-session-out fold (1-5)
    CAFE_FOLD: int = 1                      # CaFE leave-two-speakers-out fold (1-6)
    TRAINING: int = 1                       # 1 = train then test, 0 = test only

    # ---- model being trained (FT model, or KD/MTKD student)
    BACKBONE: str = "facebook/wav2vec2-base"
    NUM_LAYERS: int = 0                     # >0 keeps only the first N transformer layers (smaller student)
    TEACHER_BACKBONE: str = "facebook/wav2vec2-base"  # only used for old teacher checkpoints without model_config

    # ---- optimisation
    N_EPOCHS: int = 15
    LEARNING_RATE: float = 3e-5
    BATCH_SIZE: int = 8
    ACCUM_STEPS: int = 1                    # gradient accumulation (effective batch = BATCH_SIZE * ACCUM_STEPS)
    WARMUP_RATIO: float = 0.1               # linear warmup then linear decay
    WEIGHT_DECAY: float = 0.01
    MAX_GRAD_NORM: float = 1.0
    AMP: int = 1                            # fp16 mixed precision on CUDA
    MAX_DURATION: float = 20.0              # seconds; longer clips are truncated
    NUM_WORKERS: int = 2
    BALANCE_LANG: int = 0                   # 1 = sample EN and FR equally often (multilingual)
    PATIENCE: int = 5
    TIME_BUDGET_MIN: float = 0.0            # >0 = stop after this many minutes of training; LR follows time
    SKIP_TEST: int = 0                      # 1 = never evaluate test; results JSON gets dev metrics + predictions (autoresearch)
    SELECT_METRIC: str = "auto"             # auto = UR_lang_mean if dev has >1 language, else UR
    SEED: int = 42

    # ---- distillation
    ROUTING: str = "language"               # language | uniform | cosine | confidence
    LAMBDA_KD: float = 0.25
    TEMPERATURE: float = 5.0
    COSINE_TAU: float = 0.25
    CONF_TAU: float = 0.1
    TEACHER_CKPT: str | None = None         # KD (single teacher)
    TEACHER_EN_CKPT: str | None = None      # MTKD
    TEACHER_FR_CKPT: str | None = None      # MTKD
    # out-of-fold teachers: a comma list of K checkpoints (trained with OOF_FOLD=1..K) gives each train
    # clip soft labels from the teacher that never saw its speaker
    OOF_K: int = 0                          # >0 (FT teacher run) = split train speakers into K groups ...
    OOF_FOLD: int = 0                       # ... and train without group OOF_FOLD (1..K)
    # 1 = before training, also run the teachers once over dev and save their per-clip probabilities and
    # soft-label stats in the results JSON (teacher_diag.dev). Diagnostics only; training is unchanged.
    TEACHER_DEV_DIAG: int = 0
    # comma list of teacher keys to distil from (e.g. "en"); empty = all. Clips whose routed teachers are all
    # dropped get plain CE, as in FT (B014).
    KD_TEACHERS: str = ""
    # none | label: "label" drops the KD term of a (clip, teacher) pair whose teacher top-1 is not the clip's
    # label; a clip left without a teacher gets plain CE, as with KD_TEACHERS (B015)
    KD_GATE: str = "none"
    # 1 = within-language waveform mixup on train batches (λ ~ U(0,1)); with teachers, they run online on the
    # same mixed audio instead of using cached logits ("function matching", B017)
    MIXUP: int = 0
    # >0 = add this many unlabelled French speech segments (MLS French "9_hours" subset, public, CC-BY 4.0) to
    # the train split. Their label term uses the routed teachers' prediction instead of a label (B021). Needs teachers.
    TRANSFER_FR: int = 0
    TRANSFER_SEG_SEC: float = 4.0           # segment length cut from each MLS clip (one per clip)
    TRANSFER_TARGET: str = "soft"           # soft = teachers' T=1 distribution | hard = its top-1 (self-training control)

    # ---- checkpoints / IO
    SAVE_DIR: str = "./checkpoints"         # ark.py passes its own on Kaggle
    RUN_NAME: str | None = None             # default: built from the config (see run_name())
    STUDENT_CKPT: str | None = None         # checkpoint to evaluate when TRAINING=0
    RESUME: int = 0                         # 1 = resume from SAVE_DIR/<run>_last.pth if it exists
    RESUME_CKPT: str | None = None          # explicit checkpoint path to resume from
    SAVE_ALL_EPOCHS: int = 0
    HF_DATASET_REPO: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


CHOICES = {
    "PARADIGM": ["FT", "KD", "MTKD"],
    "LANGUAGE": ["EN", "FR"],
    "LINGUALITY": ["Monolingual", "Multilingual"],
    "ROUTING": ["language", "uniform", "cosine", "confidence"],
    "SELECT_METRIC": ["auto", "UR", "UR_lang_mean", "WR"],
    "TRAINING": [0, 1], "AMP": [0, 1], "SKIP_TEST": [0, 1], "BALANCE_LANG": [0, 1], "RESUME": [0, 1],
    "SAVE_ALL_EPOCHS": [0, 1], "TEACHER_DEV_DIAG": [0, 1], "KD_GATE": ["none", "label"], "MIXUP": [0, 1],
    "TRANSFER_TARGET": ["soft", "hard"],
}


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description="MTKD4SER Phase 1")
    for f in fields(Config):
        default = f.default
        if f.type in (int, "int"):
            typ = int
        elif f.type in (float, "float"):
            typ = float
        else:
            typ = str
        p.add_argument(f"--{f.name}", type=typ, default=default, choices=CHOICES.get(f.name))
    ns = p.parse_args(argv)
    return Config(**vars(ns))


def _short(backbone: str) -> str:
    if backbone.startswith(FROZEN_PROBE_PREFIX):
        return "probe-" + _short(backbone.removeprefix(FROZEN_PROBE_PREFIX))
    return backbone.rstrip("/").split("/")[-1]


def run_name(cfg: Config) -> str:
    """
    e.g. FT_Monolingual_EN_S1_wav2vec2-base_seed42
         MTKD_language_Multilingual_ENFR_S1F1_distilhubert_seed42
    Includes backbone, depth and seed so runs with different settings never share a checkpoint.
    """
    if cfg.RUN_NAME:
        return cfg.RUN_NAME
    if cfg.LINGUALITY == "Multilingual":
        data_tag = f"ENFR_S{cfg.SESSION}F{cfg.CAFE_FOLD}"
    elif cfg.LANGUAGE == "EN":
        data_tag = f"EN_S{cfg.SESSION}"
    else:
        data_tag = f"FR_F{cfg.CAFE_FOLD}"
    model_tag = _short(cfg.BACKBONE) + (f"-L{cfg.NUM_LAYERS}" if cfg.NUM_LAYERS else "")
    parts = [cfg.PARADIGM]
    if cfg.PARADIGM == "MTKD":
        parts.append(cfg.ROUTING)
    parts += [cfg.LINGUALITY, data_tag, model_tag, f"seed{cfg.SEED}"]
    if cfg.OOF_K:
        parts.append(f"oof{cfg.OOF_FOLD}of{cfg.OOF_K}")
    if cfg.TRANSFER_FR:
        parts.append(f"tfr{cfg.TRANSFER_FR}" + ("h" if cfg.TRANSFER_TARGET == "hard" else ""))
    return "_".join(parts)


def validate_flags(cfg: Config, t_ckpts: dict[str, list[str]]) -> None:
    """
    Reject flag combinations that cannot work, before any audio is decoded or any teacher is run.
    t_ckpts is teachers.teacher_checkpoints(cfg) ({} when not training); a key with more than one
    path is an out-of-fold teacher list.
    """
    if not cfg.TRAINING:
        return
    oof_lists = any(len(p) > 1 for p in t_ckpts.values())
    if cfg.OOF_K and t_ckpts:
        # oof_train_split keeps the global idx column: the teacher cache then raises an IndexError, or
        # (OOF teacher lists) re-folds the reduced speaker set and leaks train speakers into the labels
        raise ValueError("--OOF_K is for FT teacher runs; KD/MTKD students take out-of-fold teacher lists instead")
    if cfg.TEACHER_DEV_DIAG and oof_lists:
        # out-of-fold teachers are split by train speaker; dev has 1–2 speakers, so there is no
        # single teacher per dev clip to report on
        raise ValueError("--TEACHER_DEV_DIAG 1 does not support out-of-fold teacher lists")
    if cfg.TRANSFER_FR and ("fr" not in t_ckpts or cfg.MIXUP or cfg.KD_GATE != "none" or cfg.OOF_K):
        raise ValueError("--TRANSFER_FR needs an FR teacher and does not combine with --MIXUP, --KD_GATE or OOF_K")
    if cfg.TRANSFER_FR and cfg.BALANCE_LANG:
        # the sampler balances on language_id, so the unlabelled MLS clips would take most of FR's half
        # of the samples and the labelled CaFE clips would be drawn far less often than without them
        raise ValueError("--TRANSFER_FR does not combine with --BALANCE_LANG 1 (unlabelled clips would share FR's samples)")
    if cfg.MIXUP and t_ckpts and (oof_lists or cfg.KD_GATE != "none"):
        raise ValueError("--MIXUP 1 does not support out-of-fold teacher lists or --KD_GATE")
