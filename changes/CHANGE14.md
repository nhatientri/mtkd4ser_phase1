# Change Summary (CHANGE 14): diagnostics and a speaker-aware decision protocol

Measurement and tooling only. **Training is unchanged**, and so are existing checkpoints, teacher-logit caches (same key and format), run names and older results JSONs. The hypotheses behind each part are in `autoresearch/notes.md` (D001–D004), written before the code.

## 1. More metrics (`utils.py`, `pipeline.py`)

- **Macro-F1** (`F1`, `F1_en`, `F1_fr`) is always computed. UR measures recall only, so it doesn't penalise a model that predicts one class too often; F1 also counts those false alarms.
- **Calibration**, whenever probabilities are available, which is every dev and test evaluation:

  | Key | Meaning |
  | :-- | :-- |
  | `NLL` | mean −log p(true class) |
  | `Brier` | Σ_c (p_c − 1[c = true])², from 0 to 2 |
  | `ECE` | 15 equal-width confidence bins |
  | `conf` | mean max-probability; `conf` > `acc` means overconfident |

  Each also has `_en` and `_fr` versions.
- `dev_predictions.probs`: per-clip dev probabilities (4 decimals) in SKIP_TEST results, so calibration and student–teacher agreement can be computed offline later.

## 2. Teacher soft-label diagnostics (`teachers.py`, `main.py`)

Every KD/MTKD run now stores `teacher_diag.train` in its results JSON. It holds statistics, per teacher and per clip language, for the exact soft labels the student is trained on (`teachers.teacher_diagnostics`):

- `agree`: the share of clips whose top teacher class is the hard label.
- `p_true`: the mean teacher probability of the hard label.
- `offlabel_T`: the mean 1 − p_T(label) at the KD temperature, i.e. the part of the KD target that the label doesn't already give. A teacher that memorised its train clips has `offlabel_T` near 0 and adds little beyond the labels.
- Calibration at T = 1.

It is computed from the cached logits, so it adds no teacher time.

`--TEACHER_DEV_DIAG 1` (default 0) also runs the teachers once over **dev** before training, through the same cache, and saves `teacher_diag.dev`: the same statistics plus per-clip probabilities in dev row order. This is the only time teachers see dev. It is a diagnostic, it happens before training, and it doesn't affect the student.

Teacher passes now run under a forked RNG (`torch.random.fork_rng` in `stack_teacher_logits`). Building a teacher and its DataLoader draws random numbers, so before this fix a cache miss shifted the student's initialisation compared with a cache hit. With the dev pass it would have been worse. Now the student's initialisation never depends on cache state, on `--TEACHER_DEV_DIAG`, or on whether two jobs raced for one cache. It equals the old cache-hit path. Old MTKD runs whose own kernel built the cache (e.g. B002 seed 42) would start from different weights if re-run. The smoke test checks that dev diagnostics on and off give identical students. `--TEACHER_DEV_DIAG` is rejected with out-of-fold teacher lists.

Teacher-cache files are now written atomically (temp file, then `os.replace`). Two runs sharing a cache, for example two jobs on two GPUs, can't read a half-written file. The key and format are unchanged; `tests/test_teachers.py` still pins the key.

## 3. Hierarchical, fold-aware `rigor.py` (D002, D004)

The keep/discard bootstrap now resamples, level by level:
1. **Folds**, when the runs cover several. `--fixed-folds` turns this off.
2. **Seeds** within each fold. `--no-seed-resample` turns this off.
3. **Dev clips** within each (fold, language).

The metric is the mean over folds of each fold's selection metric. With one fold and `--no-seed-resample`, it reproduces the old check exactly (tested).

Why: the old check averaged seeds and resampled clips only. Re-scoring 7 past decisions showed every 3-vs-3 CI was 40–60% too narrow, though no verdict flips (notes.md, D004). On the existing cross-fold runs, the MTKD − FT gain varies about 3× more between folds than between seeds (sd 2.8 vs ≈1.0 pt). A fold-1 decision is therefore about 3 dev speakers (notes.md, D002).

## 4. Multi-fold experiment kernels (`crossfold.py screen`)

```bash
python autoresearch/kaggle/crossfold.py screen D002_MTKD3f --recipe autoresearch/recipe_B.args \
    --folds 1 2 3 --lane 2 --extra "--TEACHER_DEV_DIAG 1"
```

This builds one dev-only kernel (SKIP_TEST 1) that runs every recipe job once per fold, with jobs tagged `<TAG>F<k>`. Fold 1 uses teachers-v1, and folds 2–5 use the cross-fold teachers (`mtkd4ser-teachers-f<k>`, attached automatically). Compare two such runs with `rigor.py --base … --cand …`.

## 5. Two jobs at a time on two-GPU kernels (`ark.py`, D003)

The kernel lists its GPUs (`nvidia-smi -L`, printed in the log).
- **Two or more GPUs:** it runs two jobs at a time, each with its own `CUDA_VISIBLE_DEVICES` and decode cache.
- **One GPU or none:** it runs them one after another, as before.

Each job's output goes to `logs/<run>.log`, and `run.log` is all jobs in job order. `ARK_PARALLEL=2` forces the parallel path; it is meant for tests only.

Caveat: under a wall-clock `TIME_BUDGET_MIN`, any slowdown from sharing the 4 CPUs means less training per budget. Check `avg_epoch_train_sec` against sequential runs before comparing parallel and sequential results.

## 6. `autoresearch/kd_diag.py`

This is an offline analysis of the saved JSONs (D001):
- teacher soft-label tables for train and dev;
- the FR-vs-EN off-label comparison with a CI;
- student–teacher top-1 agreement with the clip's own-language teacher, for MTKD students vs their FT twins. The bootstrap is hierarchical, like rigor's.
- macro-F1 next to UR, per fold.

## Tests

- `test_batching_metrics.py`: F1 and calibration values.
- `test_teachers.py`: diagnostics on memorised vs soft teachers (rows ≠ idx order), and the atomic cache write.
- `test_rigor.py` (new): exact reproduction of the old check, seed resampling widening the CI, and fold pooling.
- `test_ark.py`: two parallel jobs on a shared cache, and `screen_jobs`.
- `test_smoke.py`: `teacher_diag` and dev probabilities in a real run.

## 7. `--KD_TEACHERS` (B014)

`--KD_TEACHERS en` distils from the listed teachers only (comma list of teacher keys; empty = all, the default). The dropped teachers get router weight 0, and each clip's loss becomes (1 − λ·Σ_k w_k)·CE + λ·KD (`distill.kd_objective`). With language routing, FR clips then get plain CE, exactly as in FT, and EN clips are unchanged from MTKD. Without the flag the loss is the standard (1 − λ)·CE + λ·KD, bit-identical to before (`tests/test_distill.py`).

## 8. `--KD_GATE label` (B015)

`--KD_GATE label` (default `none`) gives a (clip, teacher) pair KD weight 0 when the teacher's top-1 class is not the clip's label, using the same per-clip objective as `--KD_TEACHERS` with a (B, K) mask instead of a (K,) one. A clip whose routed teacher is wrong is trained with plain CE; the rest are unchanged from MTKD. It combines with `--KD_TEACHERS` (the masks multiply). `none` leaves training bit-identical to before. Tests: `tests/test_distill.py` (the mask) and `tests/test_smoke.py` (a gated run).

## 9. `--MIXUP 1` with online teachers (B017)

`--MIXUP 1` (default 0) mixes every train clip with a random clip of the same language in its batch (`utils.mix_within_language`: λ ~ U(0, 1), union mask) and uses the mixed-label CE (`kd_objective(..., ce_i=...)`).
- **With teachers:** the teachers are loaded once (under a forked RNG, so the student's initialisation is unchanged) and run **online** on the mixed batch (`Trainer._online_teacher_logits`). With language routing, each teacher sees only its own language's clips. This is the one case where teachers run during training. The cached logits are still computed for `teacher_diag`.
- **Logging:** `history[*].train.t_conf` is the mean routed-teacher max-probability on the mixed clips.
- **Not combinable:** rejected with out-of-fold teacher lists or `--KD_GATE`.
- **Evaluation and the default path are unchanged.**
- **Cost:** teacher time counts against `TIME_BUDGET_MIN`.
