# Change Summary (CHANGE 8): Cloud autoresearch on Kaggle

Results of existing commands don't change. Every new behaviour is opt-in, either through `--SKIP_TEST 1` or the new `autoresearch/` folder. Run names, checkpoints and W&B artifacts are unchanged. **No retraining needed.** The pre-change state is tagged `pre-autoresearch` (commit `47bb2f5`).

## 1. Why Kaggle and not the Mac

The local machine (M1, 8 GB) is an estimated 10–20× slower than a T4 for wav2vec2-base, so it can't train the teachers. Training only the student on the Mac would have two problems:
- **Hardware-dependent results.** Under a fixed time budget, the winning changes depend on the hardware. The autoresearch-mlx authors saw this: the best changes found on a Mac Mini and on M4 Max machines were different.
- **Fixed teachers.** The teachers could never improve.

Kaggle runs headless batch jobs (`kaggle kernels push`, `status`, `output`) and has a documented weekly GPU quota, about 30 h. So all training runs there, and the Mac only edits code, runs the offline tests and drives the CLI.

**TPU was ruled out:**
- XLA recompiles for each new input shape, and our batches are padded per batch to variable lengths.
- The AMP / GradScaler / sync code is CUDA-only.
- Using all 8 cores needs an `xmp.spawn` launcher.

## 2. `--SKIP_TEST` and richer results (`mtkd4ser/pipeline.py`, `config.py`)

- **`--SKIP_TEST 1`.** After training, the best checkpoint is re-scored on **dev** by `Trainer.dev_results()`. The test split is never evaluated. The results JSON then holds:
  - `dev`: metrics
  - `dev_confusion`
  - `dev_predictions`: `y_true` / `y_pred` / `language_id`, for seed bootstraps
  - the usual `best_dev_select`, `best_epoch` and `efficiency`

  This keeps the autoresearch loop from selecting on test.
- **`history` in every results JSON.** It has one entry per epoch: LR, seconds, and all train and dev metrics (including `loss_ce` / `loss_kd` and the routing weights). Before this change, per-epoch numbers only went to TensorBoard and stdout.
- **Refactor:** `Trainer._results_header()` and `_write_results()` are shared by `test()` and `dev_results()`.
- **`summarize_results.py`** gets a `dev_select` column.

## 3. Kaggle runner (`autoresearch/kaggle/ark.py`)

**`build`**
- Packs `git archive HEAD` (main.py + `mtkd4ser/`) into one self-contained Kaggle script. Every run is tied to one commit, and no GitHub push is needed.
- Refuses to build if those paths have uncommitted changes.
- Writes `kernel-metadata.json`: private, GPU `NvidiaTeslaT4`, internet on, the dataset attached, and in phase B the teachers kernel attached.

**Jobs**
- One kernel can run several jobs, separated by `@@TAG` (e.g. the EN and FR teachers). Each job's results are named `<run>_<TAG>`.

**Inside the kernel**
- Arrow datasets are found under `/kaggle/input`, whether extracted or as archives, and linked into `MTKD_DATA_DIR`.
- `@teachers/<file>` arguments resolve to the attached teachers kernel output.
- W&B is off, and tqdm noise is stripped from `run.log`.
- Experiment runs delete their `.pth` files. Lock runs (`--lock`) keep their checkpoints and run test.

**Data**
- `build-data` creates a one-time **CPU** kernel (`mtkd4ser-data`). It runs `load_dataset` on the private HF repo for `iemocap_session1–5` and `cafe`, using the Kaggle Secret `HF_TOKEN`, then `save_to_disk`s the result.
- Every GPU kernel attaches that kernel's output through `kernel_sources`.
- Result: no GPU time is spent on downloads, nothing is uploaded from the Mac, and the HF token lives in one Kaggle Secret.
- A Kaggle dataset still works if `"dataset"` is set in `settings.json`.
- **In practice we upload the Arrow data from the Mac** as the private dataset `ngnghung/mtkd4ser-phase1-arrow`. Kaggle Secrets aren't visible to kernel versions pushed from the CLI, so the HF data kernel would need a manual Save Version in the editor.
- `run.py` accepts uploaded folders whether they arrive extracted or as zips, with or without a top folder.
- CaFE folds 2–6 aren't on HF yet. They're needed only for the cross-fold check.

**Other commands**
- `submit` pushes with `--accelerator NvidiaTeslaT4` and a hard `--timeout` (training budget + 25 min per job).
- `fetch` downloads only `*.json` / `*.log`, logs GPU minutes to `quota.tsv` and prints the summary.
- `quota` prints usage over the last 7 days. The loop stops at 29 h, because the CLI doesn't report the remaining quota.

**Teacher logits are recomputed in each phase-B kernel** (about 1–2 min on a T4) instead of being shared. The cache key includes the checkpoint path and mtime, and both differ between kernels.

## 4. Protocol (`autoresearch/program.md`, `recipe_*.args`, `notes.md`, `rigor.py`)

**Template.** It's Karpathy's program.md loop, the same one miolini/autoresearch-macos uses: one idea, commit, fixed-budget run, read the metric, keep or reset, log, never stop.

**Seed check.** We added a multi-seed confirmation step, following the idea behind autoresearch-mlx's `rigor.py`:
- `autoresearch/rigor.py` runs a stratified bootstrap over the dev clips, averaged over seeds.
- A change is kept only if the 95% CI of the gain is above 0, or P(gain > 0) ≥ 0.95.
- This matters because CaFE dev has 84 clips: one clip moves FR UR by about 1.2 pt.

**Phases**
- **Phase A** tunes the teacher recipe per language: EN 30 min, FR 10 min. It ends with a lock run, `teachers_v1`.
- **Phase B** tunes the MTKD student (15 min) against the locked teachers. It's compared with an FT baseline of the same student.

**Rules.** The agent may edit only:
- the recipe files
- the model head
- the optimiser / augmentation / loss part of the Trainer
- `distill.py`

Data, splits, metrics, evaluation, checkpoint format, tests and the runner are fixed. CHANGE5's per-sample KD weighting and the `idx` invariant still apply.

## 5. Tests

- `tests/test_smoke.py` adds a `--SKIP_TEST 1` run. It checks there's no `test` key, that dev and history are present, and that the predictions count matches.
- `tests/test_ark.py` (new) builds kernels from the working tree and runs them offline against a fake `/kaggle` directory with the tiny backbone. It covers a two-job teacher lock run, then an MTKD run that resolves `@teachers/` paths. This catches runner bugs before they cost quota.

## Not done yet

- Kaggle account, token, `settings.json` and the Kaggle Secret `HF_TOKEN`: one-time steps for the user.
- The first Kaggle smoke kernel, which measures the real overhead per kernel.
