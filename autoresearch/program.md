# autoresearch – MTKD4SER on Kaggle

This is the standing protocol for an agent (Claude Code) that improves the MTKD4SER recipe on its own. It follows Karpathy's *autoresearch* loop: change one thing, train under a fixed time budget, keep the change if dev improves, otherwise revert, and repeat. Training runs on Kaggle T4 GPUs. The local machine only edits code, runs the offline tests and drives the `kaggle` CLI through `autoresearch/kaggle/ark.py`.

## Setup (once per session)

1. Read `CLAUDE.md`, `changes/CHANGE5.md`, `changes/CHANGE8.md`, this file, `autoresearch/notes.md` and the last ~30 rows of `autoresearch/results.tsv`.
2. Work on the branch `autoresearch/<phase>-<date>`, created from the branch with the newest code: the latest `autoresearch/*` branch, currently `autoresearch/D-20261106` (CHANGE14). Check `git log --all --oneline -5` if unsure; branching from an older one silently drops later changes. Never push autoresearch branches unless the user asks.
3. Run `python autoresearch/kaggle/ark.py quota`. If 7-day usage is **≥ 1740 GPU-min (29 h)**, don't submit anything. Schedule a wakeup in an hour and check again.
4. Run `python autoresearch/kaggle/ark.py status`. A kernel may still be running from a previous session. If one is, fetch it first.

## What you may and may not change

**Fixed – never edit:**
- the data, splits and labels: `mtkd4ser/data.py`, `data_prep/`, `mtkd4ser/constants.py`
- the metric and evaluation: `utils.compute_metrics`, `utils.calibration_metrics`, `Trainer.evaluate`, `Trainer.test`, `Trainer.dev_results`, `teachers.teacher_diagnostics`
- `mtkd4ser/checkpoints.py`
- `tests/`
- `autoresearch/kaggle/`, `autoresearch/rigor.py` and this file

If one of these blocks a good idea, write the idea in `notes.md` under "Needs human" and move on.

**Editable:**
- the recipe files: `autoresearch/recipe_A.args` (teachers), `recipe_B.args` (student) and `recipe_B_ftbase.args`
- `mtkd4ser/models.py`: the head, pooling, layer weighting, freezing
- `mtkd4ser/pipeline.py`: only the optimiser, scheduler, augmentation and loss parts of `Trainer.__init__` / `train_epoch`
- `mtkd4ser/distill.py`: phase B only
- `mtkd4ser/config.py`: new flags, with defaults that leave existing behaviour unchanged

**Invariants (from CLAUDE.md / CHANGE5):**
- KL is per (sample, teacher), weighted by router weights before any reduction.
- Always pass `attention_mask`.
- The student's batches look up teacher logits by `idx`. Any augmentation is applied to the student input inside the training step and never changes `idx` or row order.
- New `models.py` options go behind a `model_config` key, so older checkpoints still load. This includes the locked teachers in phase B.
- Never add packages. Use only what the Kaggle image and `requirements.txt` already provide.

**Test metrics are off-limits.** Experiments always run with `--SKIP_TEST 1`, which `ark.py` adds. Never read `test` fields. Only lock runs have them, and those are for the human.

## Phases

### Phase A – teachers (`recipe_A.args`, kernel `mtkd4ser-ar`)

There are two jobs: `@@EN` (IEMOCAP session 1, 30 min) and `@@FR` (CaFE fold 1, 10 min).
- **Metric:** dev UR of each job (`best_dev_select`). Each language is tuned on its own. A change can be applied to one job, and tested with `--only EN` or `--only FR` to save quota.
- **Backbones you may try:** `facebook/wav2vec2-base` (baseline), `microsoft/wavlm-base-plus`, `facebook/hubert-base-ls960`, and `facebook/wav2vec2-xls-r-300m` (multilingual; this may help FR). For 300M-parameter models, lower BATCH_SIZE and raise ACCUM_STEPS so the run fits a T4.
- **Ending phase A:** stop when 6 consecutive experiments are discarded, or after about 12 GPU-h of phase A.
- **Lock the teachers:**
  ```
  ark.py build teachers_v1 --recipe autoresearch/recipe_A.args --lock
  ark.py submit teachers_v1
  ```
  This trains both teachers with test enabled and keeps their checkpoints in the `mtkd4ser-teachers` kernel.
- **After the lock run:**
  - Tag the commit `teachers-v1`.
  - Record both teachers' dev scores in `notes.md`.
  - Tell the user the teachers are locked. The test numbers are for them; don't use them for decisions.
  - Phase B starts on a new branch.

### Phase B – MTKD student (`recipe_B.args`, teachers attached via `@teachers/`)

- **Metric:** dev `UR_lang_mean` (mean of UR_en and UR_fr). The budget is 15 min.
- **First two runs:**
  1. `recipe_B_ftbase.args` (FT, 3 seeds): the bar MTKD has to beat.
  2. `recipe_B.args` unchanged (3 seeds).
- **Student size:** stay with students ≤ 30 M params, e.g. DistilHuBERT, or wav2vec2-base with `--NUM_LAYERS` 2–6. A bigger student is a different research question.
- `MAX_DURATION` and the teacher checkpoints are fixed for the whole phase.

### Phase D – diagnostics and protocol (CHANGE14, 2026-11-06)

- **D001** (teacher soft-label quality and student–teacher agreement) runs on the D002 baseline kernels. Analyse with `python autoresearch/kd_diag.py --teachers <MTKD jsons with teacher_diag> --students <FT/MTKD jsons>`.
- **D002** replaces fold-1 seeds with folds for phase-B decisions, and **D004** makes rigor hierarchical (see Decide).
- **D003**: kernels with two GPUs run two jobs at a time. Before comparing parallel with sequential runs, check that `avg_epoch_train_sec` didn't rise more than 10%: under a time budget, slower epochs mean less training.
- **D005** (deferred): when phase A or the MFCC student reopens, try the FR teacher at 5 min instead of 10, and MFCC at 7 min instead of 15. Both peak long before their budget ends.

## The experiment loop

Repeat until the user interrupts, quota runs out, or the phase's stop rule triggers.

1. **Pick one idea.** Read `notes.md` and the diagnosis of the last run. Write the hypothesis in `notes.md` before running, following `.claude/skills/hypothesis-first/SKILL.md`: the observation (run ids), the mechanism, the predicted size and a secondary signal, what would falsify it, whether it is detectable above the noise (below), and evidence from papers you actually searched. Ideas without evidence still run, labelled *exploratory*.
2. **Edit** the recipe file and/or the editable code. Make one idea per experiment.
3. **Pre-flight (local, CPU):** run `python -m pytest -q tests/test_smoke.py tests/test_ark.py`. If they fail, fix the code. Never submit code that fails these tests.
4. **Commit** with a message like `exp: <short idea>`.
5. **Build and submit:**
   ```
   python autoresearch/kaggle/ark.py build <run> --recipe autoresearch/recipe_<X>.args [--only EN] [--extra "--SEED 43"]
   python autoresearch/kaggle/ark.py submit <run>
   ```
   Name runs `<phase><nnn>_<slug>`, e.g. `A007_wavlm`, and add `_s43` for extra seeds. Only one kernel per slug runs at a time.
6. **Wait.** Schedule a wakeup for the expected wall time: the training budget plus about 8 min overhead per job. Don't poll more often than that.
7. **Fetch:** `python autoresearch/kaggle/ark.py fetch <run>`. If it says the run isn't finished, schedule another wakeup of about 10 min. Fetching prints the dev score, the per-epoch curve and the dev confusion matrix.
8. **Diagnose:**
   - **Curve:** did dev still rise at the end (budget-bound → faster/larger LR or a smaller model)? Did it peak early and fall (overfitting → regularise or augment)? Did it diverge (LR too high)?
   - **Confusion matrix:** which classes are mixed up?
   - **Phase B:** compare UR_en and UR_fr. Did one language pay for the other?
9. **Decide:**
   - **Phase A (teachers, one language at a time):** unchanged. Screen with a single seed against the current best's 3-seed mean: discard if the gain is < 1.0 pt (EN) or < 2.0 pt (FR, since dev has 84 clips). If it passes, run 2 more seeds and keep only if `rigor.py --base <3 jsons> --cand <3 jsons>` says KEEP. rigor now also resamples seeds (CHANGE14), so its CIs are wider than in the A/B logs.
   - **Phase B and later (students), D002:** decide on **folds, not seeds**. The gain varies about 3× more between dev speakers than between seeds, so a fold-1 result describes 3 people.
     - **Screen:** `python autoresearch/kaggle/crossfold.py screen <run> --recipe autoresearch/recipe_B.args --folds 1 2 3` (1 seed × 3 folds = 3 jobs, the same cost as 3 seeds). Compare it with the 3-fold baseline of the same paradigm (`D002_FT3f` / `D002_MTKD3f`, notes.md): `rigor.py --base <3 baseline jsons> --cand <3 candidate jsons>`. Discard if P(gain>0) < 0.8.
     - **Confirm:** run folds 4 and 5 for the candidate and, if not done yet, for the baseline (`--folds 4 5`). **KEEP** only if rigor over all 5 folds says KEEP.
     - Expect honest CIs of about ±3 pt with 3 folds and about ±2.5 pt with 5. Gains smaller than that, or gains that only appear on some folds, can't be confirmed with these datasets. Prefer ideas with a plausible effect of several points.
   - **Simplicity:** if results are equal within noise, keep the simpler code. Deleting code without losing accuracy counts as a win.
   - **Discard:** update `notes.md` first, then save it, reset and restore it:
     ```
     cp autoresearch/notes.md "$TMPDIR/notes.md"
     git reset --hard <last kept commit>
     cp "$TMPDIR/notes.md" autoresearch/notes.md
     git commit -qm "notes: <run>" autoresearch/notes.md
     ```
     `results.tsv` is ignored by git, so the reset doesn't touch it.
   - **Crash:** fix trivial bugs (typos, shapes, OOM → smaller batch) and rerun once. Otherwise log a crash and move on.
10. **Log** one row in `autoresearch/results.tsv`. Columns, tab-separated:
    `commit  phase  run  metric  UR_en  UR_fr  seeds  epochs  gpu_min  status  description`
    - `metric` is the 3-seed mean when the run was confirmed.
    - `status` is one of `keep`, `discard`, `crash` or `baseline`.

    Update `notes.md` with what was learnt.
11. **Go to 1.** Don't stop to ask whether to continue.

## Idea bank (starting points, not orders)

**Optimisation:**
- LR sweep (×0.5, ×2)
- layer-wise LR decay
- separate LR for the head
- warmup ratio
- batch size / accumulation
- weight decay

**Model:**
- weighted sum of all hidden layers instead of the last layer
- attentive statistics pooling
- unfreezing the CNN feature encoder late in training
- dropout / layerdrop
- `apply_spec_augment` with mask_time_prob / mask_feature_prob

**Data (student/teacher input only, never the splits):**
- random crop / speed or gain perturbation in the training step
- additive noise
- `BALANCE_LANG`
- class-balanced loss or label smoothing

**Distillation (phase B):**
- `ROUTING` cosine/confidence and their taus
- `LAMBDA_KD` and `TEMPERATURE`
- a λ schedule (more KD early)
- per-teacher temperature (calibration)
- CE on hard labels vs KD-only

**Backbones:** see the phase lists.

## Files

| file | committed | purpose |
|---|---|---|
| `recipe_*.args` | yes | current best recipe (changes are commits) |
| `notes.md` | yes | hypothesis journal and learnings (survives context resets) |
| `results.tsv` | no | every run, one row |
| `quota.tsv` | no | GPU minutes per kernel (written by `ark.py fetch`) |
| `build/`, `runs/` | no | generated kernels, downloaded results |
