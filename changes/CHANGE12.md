# Change Summary (CHANGE 12): Kaggle only – Weights & Biases, TensorBoard and Google Colab removed

Training numbers don't change: metrics, weights, teacher logits, run names and checkpoint keys are identical. Existing checkpoints (`.pth`), teacher-logit caches (`teacher_cache/*.pt`) and results JSON files keep working. **No retraining needed.** Some commands do change (section 2). The pre-change state is tagged `pre-change12`.

## 1. Why

All training runs on Kaggle (CHANGE8, `autoresearch/kaggle/ark.py`). Weights & Biases, TensorBoard and the Colab notebook are no longer part of the workflow, but they were still in the code:
- **W&B** was always off on Kaggle (`ark.py` passed `--USE_WANDB 0`), yet it was the largest piece of code that never ran:
  - most of `checkpoints.py`, including a 98-line `resolve_checkpoint` that sat behind every checkpoint load and turned a missing path into guessed W&B artifact names;
  - all of `tracking.py`;
  - a second logging backend in the Trainer;
  - 6 flags.
- **TensorBoard** duplicated what the results JSON already stores: per-epoch train and dev metrics in `history`.
- **Colab** support was a notebook, `/content` defaults and docs. The docs called Colab "the main target", which sent readers and agents the wrong way.

## 2. What changes for you

| Before | After |
| :-- | :-- |
| `--USE_WANDB`, `--WANDB_PROJECT`, `--WANDB_ENTITY`, `--WANDB_NAME`, `--WANDB_RUN_ID`, `--WANDB_LOG_MODEL` | removed; passing one fails with argparse's "unrecognized arguments" |
| `--TEACHER_*_CKPT`, `--STUDENT_CKPT`, `--RESUME_CKPT`, `predict_video.py --model`: a path or a W&B artifact | a local `.pth` path; a missing file gives the same error as before |
| `SAVE_DIR/tb/` TensorBoard logs | not written; read the per-epoch `history` in `SAVE_DIR/results/<run>.json` |
| `SAVE_DIR` default `/content/checkpoints` on Colab, else `./checkpoints` | always `./checkpoints` (`ark.py` passes its own on Kaggle) |
| `notebooks/MTKD4SER_Google_Colab.ipynb` | removed |
| `mtkd4ser/tracking.py`, `checkpoints.resolve_checkpoint` (also re-exported from `pipeline`), `tracking.resolve_for_config` | removed |
| `wandb`, `tensorboard` in `requirements.txt` / `environment.yml` | removed |

The configs saved in new checkpoints and results JSON no longer contain the 6 `WANDB_*` keys. Everything that reads those configs uses `.get`, so old and new files work side by side.

These are unchanged:
- the Hugging Face Hub data path (`--HF_DATASET_REPO`, `data_prep/upload_to_hf.py`), which the Kaggle data kernel uses;
- `summarize_results.py`, `predict_video.py` and every `ark.py` command.

## 3. Where the code went

- **`checkpoints.py`** is now only the checkpoint file format: `checkpoint_payload`, `load_checkpoint`, `checkpoint_config` and `ensure_dir`.
- **`pipeline.Trainer`** has no logging backend. Console prints, the results JSON (`history`, `efficiency`, test or dev metrics) and the checkpoints are its outputs.
- **`teachers.teacher_checkpoints`**, `main.py`'s eval-only branch and `Trainer._try_resume` use the given path directly.
- **`ark.py` kernels** no longer pass `--USE_WANDB 0` or set `WANDB_MODE`.
- **`data_prep/reformat_datasets.py`** reads the raw data from `$IEMOCAP_IN` / `$CAFE_IN` or the folders next to the repo; the `/content` defaults are gone. `--create_archive` still writes the tar.gz, but no longer talks about Drive.

## 4. How "numbers unchanged" was checked

- **Golden check** (the CHANGE11 harness, kept outside the repo):
  - **Scenarios:** 20 `main.py` runs on CPU with a tiny seeded wav2vec2 and synthetic EN/FR data, covering every paradigm and routing, OOF teachers, resume, eval-only, `SKIP_TEST` and both leakage refusals.
  - **Baseline:** compared against the snapshot taken before CHANGE11.
  - **Filtered out:** only the intended differences: the removed config keys and flags, checkpoint file sizes (the config pickle is smaller), `tb/`, and the names of teacher caches built *during* the check (a teacher's file size is part of the key).
  - **Result:** everything else is equal for each of the three code commits (0 differences). That covers metrics, results JSON including `history`, checkpoint tensors, teacher-logit tensors, `run_name()` over 193 configs, dataset fingerprints and stdout.
- **Old outputs, new code.** On outputs written before CHANGE11, the new code hits the old teacher cache (2/2), and eval-only of an old student checkpoint reproduces its test metrics exactly.
- **Tests.** `python -m pytest -q tests`: 50 passed. That is 55 minus the five W&B resolver tests. `tests/test_ark.py` runs a generated Kaggle kernel offline, so it would catch a leftover `--USE_WANDB`.
- **Review.** An independent ML-correctness review of the three code commits found nothing beyond the intended removals. It checked the `history` learning rate (read at the same point as before), best-epoch selection, the time budget, checkpoint saving, resume, eval-only, teacher paths and cache keys, and the `ark.py` kernel command.

## 5. Rolling back

`git checkout pre-change12` gives the CHANGE11 state with W&B, TensorBoard and the notebook.
