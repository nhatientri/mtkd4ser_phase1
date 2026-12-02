# Change Summary (CHANGE 16): flag combinations validated before any audio is decoded

No change to valid runs: run names, teacher caches, RNG use and results JSONs are the same. Only invalid runs fail differently, and earlier.

## Why

- Three checks on invalid flag combinations sat at different points in `main.py`. The `--TRANSFER_FR` check ran after the whole dataset was decoded. The `--MIXUP` + teachers check ran after every teacher's train logits had been computed and cached. A mistyped Kaggle job could spend minutes of GPU quota before raising.
- `--OOF_K` with KD/MTKD was never rejected (left open in CHANGE11 §7). `data.oof_train_split` subsets the train split but keeps the global `idx` column that the teacher cache indexes by. With one teacher this raises an IndexError, except when the held-out speakers happen to be the last rows. With out-of-fold teacher lists, `compute_oof_teacher_logits` re-folds the reduced speaker set, so a teacher can label speakers it trained on, which is silent leakage.

## What

- `config.validate_flags(cfg, t_ckpts)` is a pure function that raises `ValueError`. `main.py` calls it right after `teachers.teacher_checkpoints(cfg)`, before loading data. It holds:
  - `--OOF_K` with any teachers (new). `OOF_K` is for FT teacher runs; students take out-of-fold teacher lists instead.
  - `--TEACHER_DEV_DIAG 1` with out-of-fold teacher lists (moved).
  - `--TRANSFER_FR` without an FR teacher, or with `--MIXUP`, `--KD_GATE` or `--OOF_K` (moved).
  - `--MIXUP 1` with teachers, combined with out-of-fold lists or `--KD_GATE` (moved).
- Eval-only runs (`--TRAINING 0`) are never checked, as before.
- The error messages are unchanged.

## Tests

`tests/test_config.py` checks each rejected combination and the valid neighbours (OOF teacher run, FT mixup, live teachers, OOF lists + gate, eval-only). No data or model is needed.
