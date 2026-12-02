# Change Summary (CHANGE 11): Training core split into cohesive modules (chosen by multi-agent consensus)

Results don't change: this is a code reorganisation only. Existing checkpoints (`.pth`), teacher-logit caches (`teacher_cache/*.pt`), results JSON files, run names and W&B artifact names all keep working. **No retraining needed.** Every import path that worked before still works.

## 1. Why

Before this change, three places mixed several jobs:
- `pipeline.py` (568 lines) mixed the teacher-logit cache with the Trainer.
- `main.py` held reusable logic that isn't wiring: teacher-checkpoint resolution, the fold and OOF leakage checks, the per-teacher logit loop and the OOF train split.
- A few things existed twice:
  - the teacher forward loop and the cache-key code, in both `compute_teacher_logits` and `compute_oof_teacher_logits`;
  - the same `resolve_checkpoint(..., save_dir=cfg.SAVE_DIR, default_project=cfg.WANDB_PROJECT, default_entity=cfg.WANDB_ENTITY)` call, written out three times.

## 2. How the design was chosen

Five independent proposals were written from the same brief. Each one gave a destination (or "stays") for every one of the 92 top-level symbols in `main.py` and the training modules.
- A symbol moved only if at least 3 of the 5 proposals sent it to the same module. Otherwise it stayed where it was.
- Edits other than moves needed the same 3-of-5 support.
- Ties on names or placement were broken by a rule recorded with the vote: plurality, then the conventions in CLAUDE.md.

Every move that was made had 5 of 5 votes. Ideas that didn't reach 3 votes were not implemented:
- an `artifacts.py` split of `checkpoints.py`;
- a `results.py`;
- a `make_loader` helper;
- a RunLogger class;
- renaming `pipeline.py`.

Most proposals rejected these explicitly. The usual reason was that the re-exports they need would cost more than the clarity they buy.

## 3. What moved where

| Name | Before | After |
| :-- | :-- | :-- |
| `set_seed`, `pick_device` | `main.py` | `mtkd4ser/runtime.py` (new) |
| `_autocast`, `_sync` | `pipeline.py` | `runtime.autocast`, `runtime.sync` |
| `LOADER_COLUMNS`, `_as_torch_dataset` | `pipeline.py` | `utils.LOADER_COLUMNS`, `utils.as_torch_dataset` |
| `teacher_checkpoints`, `_check_teacher_folds`, `_check_oof_teachers`, `_data_folds` | `main.py` | `mtkd4ser/teachers.py` (new) |
| `compute_teacher_logits`, `compute_oof_teacher_logits`, `_teacher_forward` | `pipeline.py` | `teachers.py` |
| per-teacher logit loop + `torch.stack` | `main()` | `teachers.stack_teacher_logits` |
| OOF train-speaker filter | `main()` | `data.oof_train_split` |
| `main._resolve` + 2 copies of the same call | `main.py`, `tracking.py`, `pipeline.py` | `tracking.resolve_for_config` |

`pipeline.py` now holds only the Trainer. `main.py` only parses arguments and wires the pieces together: data → teachers → router → model → Trainer.

Import graph (no cycles; `checkpoints` still imports nothing from the package):

```
runtime   → –
utils     → constants
data      → constants
tracking  → checkpoints, config
teachers  → checkpoints, config, constants, data, models, runtime, tracking, utils
pipeline  → checkpoints, config, constants, distill, models, runtime, teachers*, tracking, utils
```
`*` only for re-exports.

## 4. Duplication removed

- `compute_teacher_logits` runs its forward pass through `_teacher_forward`, the same loop the OOF path uses.
- Both cache functions build their key through `_ckpt_stamp` + `_cache_path`. The joined key strings and file names are byte-identical to before, so existing `teacher_cache/*.pt` files are still hit. `tests/test_teachers.py` pins the format.
- `tracking.resolve_for_config(cfg, ref, wandb_run=None)` replaces the three hand-written calls. It lives in `tracking.py` because, per CLAUDE.md, helpers that take `Config` live there, and `checkpoints` stays free of config.

## 5. Old import paths

Re-exported from `mtkd4ser.pipeline`: `compute_teacher_logits`, `compute_oof_teacher_logits`, `LOADER_COLUMNS` and `resolve_checkpoint` (the CHANGE6 promise). The notebook's `from mtkd4ser.checkpoints import resolve_checkpoint` and `from mtkd4ser.data import combined` are unchanged. `pipeline` no longer happens to expose `load_teacher` and `speaker_folds`; import them from `mtkd4ser.models` and `mtkd4ser.data`, which is where they were always defined.

## 6. How "results don't change" was checked

- **Golden check (kept outside the repo).** It ran 20 `main.py` scenarios on CPU with a tiny seeded wav2vec2 and synthetic multi-speaker EN/FR data: FT EN/FR/multilingual, KD, MTKD with all 4 routings, a teacher-cache reuse, eval-only, `SKIP_TEST`, gradient accumulation, 2+2 OOF teachers plus an OOF student, resume of a finished run, and both leakage refusals. Each run was compared for **exact** equality: results JSON (only timings removed), checkpoint tensors and keys, teacher-cache tensors and file names, output file names, `main.py --help`, `run_name()` over 193 configs, and the dataset fingerprints. The scenarios were first run twice on the old code: 0 differences, so they are deterministic. Every commit of this change then gave 0 differences against that baseline.
- **Import surface.** All 67 names that the notebook, tests, `predict_video.py`, `data_prep/` or the package export still import.
- **Tests.** `python -m pytest -q tests`: 55 passed. That is the 46 existing tests plus 9 new ones:
  - `tests/test_teachers.py`: the cache-key pin, `_ckpt_stamp`, `stack_teacher_logits` order and OOF dispatch, and no teachers for FT.
  - `tests/test_runtime.py`.
  - `data.oof_train_split` in `tests/test_oof.py`.
  - `resolve_for_config` in `tests/test_checkpoints.py`.
- **Old outputs, new code.** Run on the old code's output folder, the new code hits the old teacher cache (2/2). Eval-only of an old student checkpoint reproduces its test metrics exactly.
- **Review.** Three independent reviews read the full diff: one for ML correctness and two general ones. None of them found a behaviour change. Findings that two or more reviewers shared were fixed: the stale module names in CLAUDE.md and README, and the import style in one test.

## 7. Not in this change

These are separate decisions:
- `inference.py` could reuse `runtime.pick_device`. It was out of scope this time.
- `--OOF_K` with KD/MTKD is still not rejected up front: it crashes with an IndexError in the teacher cache. A guard would change behaviour, so it belongs in its own change. (Done in CHANGE16.)
- Pushing the branch, and pointing the notebook's `REPO_BRANCH` at it.
- The review found an older reproducibility issue that this change did not introduce. On a teacher-cache miss, `load_teacher` and the teacher DataLoaders draw from the global torch RNG before the student is built; on a cache hit they don't. So the same `--SEED` gives a different student initialisation on a fresh run than on a re-run with a warm cache. Fixing it (re-seed before `build_model`, or `torch.random.fork_rng()` around the teacher work) changes results, so it needs its own change.
- OOF teachers get no W&B lineage link: `track_teacher_artifacts` passes the comma list as one reference, which fails softly.
