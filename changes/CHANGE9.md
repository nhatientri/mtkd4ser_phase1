# Change Summary (CHANGE 9): Out-of-fold (OOF) teachers

Existing commands, run names, checkpoints and results are unchanged. All new behaviour is opt-in through `--OOF_K` / `--OOF_FOLD`, or by passing comma lists as teacher checkpoints.

## Why

The first autoresearch round (CHANGE8, `autoresearch/notes.md`) found that MTKD ≈ FT for the DistilHuBERT student: +0.3 pt UR_lang_mean, not significant. The teachers' soft labels are computed on the exact clips the teachers were trained on. On those clips they are right about 90% of the time with a mean max-probability of about 0.95, so their soft labels carry little beyond the hard labels. OOF teachers (cross-fitting) fix this: each train clip gets its soft label from a teacher that never saw that clip's **speaker**.

## What

**Speaker groups** (`data.speaker_folds(speaker_ids, k)`)
- The sorted unique speakers are split into k contiguous groups.
- The groups depend only on the set of speakers. So a teacher's monolingual train split and the student's multilingual train split, which have the same speakers, get identical groups.

**Teacher training** (`--OOF_K K --OOF_FOLD k`, FT runs)
- After `prepare_features`, the train split drops speaker group k. The held-out speakers are printed.
- Dev and test are untouched: best-epoch selection still uses the normal dev split.
- `run_name()` appends `_oof{k}of{K}` only when OOF_K > 0, so existing names are unchanged.

**Student** (`--TEACHER_EN_CKPT a,b,c,d`)
- A comma list of K checkpoints means OOF mode. `main.teacher_checkpoints` returns lists of paths, and `_check_oof_teachers` requires checkpoint i to have `OOF_K=K` and `OOF_FOLD=i+1`.
- `pipeline.compute_oof_teacher_logits`:
  - Teacher k labels the own-language train clips of group k.
  - The other-language clips are labelled by teacher 1. None of these teachers saw them, so there is no leakage, and `language` routing ignores them anyway.
  - The result is cached like the normal logits.
  - The printed accuracy is own-language only.
- Single-path teachers go through the unchanged `compute_teacher_logits`.

**Runner** (`autoresearch/kaggle/ark.py`)
- `@teachers/` works inside comma lists.
- `--slug` puts `--lock` teachers in their own kernel, so `teachers-v1` is never overwritten.
- `--attach` adds extra kernels (the OOF teachers) to a student run.

## Tests

`tests/test_oof.py` covers two things:
- **Speaker groups:** each speaker lands in exactly one group, and the result doesn't depend on row order.
- **End-to-end, offline:** synthetic data with 4 train speakers per language goes through 2+2 OOF teachers and then an MTKD student built from comma lists. A list given out of order is rejected.
