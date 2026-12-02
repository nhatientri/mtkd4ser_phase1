# MTKD4SER: Multi-Teacher Knowledge Distillation for Speech Emotion Recognition

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers%20%26%20Datasets-yellow.svg)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An optimized, language-aware **Multi-Teacher Knowledge Distillation (MTKD)** framework for **Speech Emotion Recognition (SER)**. This codebase is engineered for research reproducibility. Training runs on **Kaggle GPUs (Nvidia T4, 16 GB)** through `autoresearch/kaggle/ark.py`; a laptop only needs to run the tests.

---

## Highlights

- **Per-sample language-aware distillation routing** (`--ROUTING`):
  - `language` *(oracle)*: each clip is distilled only from the teacher of its own language (`language_id`: 0 = EN, 2 = FR).
  - `uniform`: equal weight on every teacher (1/K).
  - `cosine`: per-sample cosine similarity between student and teacher logits, softmax over teachers / `COSINE_TAU`.
  - `confidence`: per-sample teacher confidence (1 − normalised entropy of its prediction), softmax / `CONF_TAU`.
- **Cached teachers**: teachers are frozen, so their logits are computed once, cached in `SAVE_DIR/teacher_cache/`, and the teachers leave GPU memory before the student trains. An MTKD epoch costs about the same as fine-tuning the student alone, whatever the routing mode.
- **Any student size**: distillation matches only the 4 output logits, so the student can be smaller than the teachers (`--BACKBONE`, `--NUM_LAYERS`).
- **Correct padding**: clips are padded per batch with an attention mask, so padding is ignored by attention and by the classifier's mean-pooling.
- **Per-language evaluation**: dev/test report UR for EN and FR separately; multilingual runs pick their best epoch on the mean per-language dev UR.
- **Speaker-independent splits**: leave-one-session-out on IEMOCAP, leave-two-speakers-out on CaFE (6 folds).
- **Results and efficiency logging**: every run writes `SAVE_DIR/results/<run>.json` (test UR overall/EN/FR, per-epoch train/dev `history`, parameters, sec/epoch, samples/s, peak GPU memory, test ms/clip); `summarize_results.py` tabulates them.

---

## Repository Structure

```
mtkd4ser_phase1/
├── main.py                 # CLI entry point: wires data → teachers → router → model → Trainer
├── mtkd4ser/               # library code (imported as `from mtkd4ser.<module> import ...`)
│   ├── config.py           # Config dataclass; every field is a --FLAG; run naming
│   ├── constants.py        # labels and language ids (single source of truth)
│   ├── data.py             # IEMOCAP / CaFE / combined loaders, CSV → HF split, waveform preparation, OOF split
│   ├── models.py           # SERModel wrapper (normalisation + attention mask), checkpoint loading
│   ├── distill.py          # per-sample KD loss and the 4 routers
│   ├── teachers.py         # teacher checkpoints, fold/OOF leakage checks, cached train-set teacher logits
│   ├── pipeline.py         # one Trainer for FT / KD / MTKD
│   ├── runtime.py          # seeding, device choice, CUDA autocast / sync
│   ├── checkpoints.py      # checkpoint file format and loading
│   ├── utils.py            # loader columns, collate (padding + mask), metrics (incl. per-language UR)
│   └── inference.py        # emotion timeline + subtitles for any video / audio file
├── summarize_results.py    # compare finished runs (accuracy + efficiency)
├── predict_video.py        # emotion from a video or audio file (uses mtkd4ser/inference.py)
├── data_prep/              # one-time dataset preparation (run in this order)
│   ├── reformat_datasets.py    # raw audio → 16 kHz mono, 4 classes, speaker-independent splits
│   ├── export_to_hf_dataset.py # CSV splits → Hugging Face Arrow datasets
│   └── upload_to_hf.py         # push Arrow datasets to a private HF Hub repo
├── autoresearch/           # Kaggle autoresearch loop: protocol, recipes, ark.py runner, rigor.py
├── changes/                # CHANGE1.md … CHANGE12.md: change log (design decisions, fixed bugs)
└── tests/                  # pytest: routing/loss, batching/metrics, teachers, split leakage, offline smoke run
```

Losses (λ = `LAMBDA_KD`, T = `TEMPERATURE`):

```
FT    loss = CE
KD    loss = (1-λ)·CE + λ·T²·KL(teacher ‖ student)
MTKD  loss = (1-λ)·CE + λ·mean_b Σ_k w[b,k]·T²·KL(teacher_k[b] ‖ student[b])     w from the router
```

---

## Installation

```bash
git clone https://github.com/username/mtkd4ser_phase1.git
cd mtkd4ser_phase1
pip install -r requirements.txt        # or: conda env create -f environment.yml && conda activate ser
python -m pytest -q tests              # unit tests + an offline end-to-end smoke run (~1-2 min on CPU)
```

---

## Dataset Preparation

4 classes: `0` anger, `1` happiness (+ excitement), `2` neutral, `3` sadness.

```bash
python data_prep/reformat_datasets.py --iemocap_in /path/to/IEMOCAP_full_release --cafe_in /path/to/CaFE_48k --out_dir ./data
python data_prep/export_to_hf_dataset.py --data_dir ./data --out_dir ./data/hf_datasets [--all_cafe_folds]
python data_prep/upload_to_hf.py --repo_id <user>/mtkd4ser-phase1 [--all_sessions] [--all_cafe_folds]   # for the Kaggle data kernel
```

Loaders look for, in order: local Arrow (`data/hf_datasets/`), the reformatted CSV splits, then the HF Hub repo
(`--HF_DATASET_REPO`). `MTKD_DATA_DIR` overrides the `data/` location.

---

## Usage

Run names encode the setup, e.g. `FT_Monolingual_EN_S1_wav2vec2-base_seed42` or
`MTKD_language_Multilingual_ENFR_S1F1_distilhubert_seed42`. Checkpoints: `SAVE_DIR/<run>.pth` (best) and `<run>_last.pth`.
A run starts fresh unless you pass `--RESUME 1` or `--RESUME_CKPT <path>`.

### 1. Teachers and baselines
```bash
python main.py --PARADIGM FT --LANGUAGE EN --SESSION 1          # English teacher
python main.py --PARADIGM FT --LANGUAGE FR --CAFE_FOLD 1        # French teacher
python main.py --PARADIGM FT --LINGUALITY Multilingual          # multilingual FT baseline (no teachers)
```

### 2. MTKD
```bash
python main.py --PARADIGM MTKD --LINGUALITY Multilingual --ROUTING language \
    --TEACHER_EN_CKPT checkpoints/FT_Monolingual_EN_S1_wav2vec2-base_seed42.pth \
    --TEACHER_FR_CKPT checkpoints/FT_Monolingual_FR_F1_wav2vec2-base_seed42.pth
# ablations: --ROUTING uniform | cosine | confidence     language-balanced sampling: --BALANCE_LANG 1
```

### 3. Smaller students (fast iteration)

| Student | Params | Approx. training compute per clip vs. full student* |
| :--- | ---: | ---: |
| `--BACKBONE facebook/wav2vec2-base` | ~95M | 1× |
| `--BACKBONE facebook/wav2vec2-base --NUM_LAYERS 6` | ~52M | ~0.6× |
| `--BACKBONE facebook/wav2vec2-base --NUM_LAYERS 4` | ~38M | ~0.45× |
| `--BACKBONE ntu-spml/distilhubert` | ~24M | ~0.35× |
| `--BACKBONE mfcc-cnn` (not pretrained, CHANGE13) | ~0.3M | ≪ 0.1× |

\*Estimated from FLOPs (frozen CNN front-end forward + transformer forward/backward); measure the real numbers with
`summarize_results.py`. Smaller students usually need a slightly higher learning rate (e.g. 5e-5 – 1e-4).
`mfcc-cnn` is a baseline without pretraining (MFCC features + a small CNN, `mtkd4ser/mfcc.py`). It trains from
scratch, so use a much higher learning rate (about `--LEARNING_RATE 1e-3`); `--NUM_LAYERS` doesn't apply to it.
Choose routing methods on a small student, then confirm the winner with the full-size one.

### 4. Evaluate and compare
```bash
python main.py --PARADIGM MTKD --LINGUALITY Multilingual --TRAINING 0 --STUDENT_CKPT <path>
python summarize_results.py --SAVE_DIR checkpoints            # one row per run
python summarize_results.py --SAVE_DIR checkpoints --group    # mean ± std over seeds and folds
```

For reportable numbers, run all IEMOCAP sessions (`--SESSION 1..5`) and CaFE folds (`--CAFE_FOLD 1..6`) with 2–3 seeds.

### Useful flags
`--AMP 1` fp16 on CUDA · `--ACCUM_STEPS` gradient accumulation · `--WARMUP_RATIO` · `--MAX_DURATION` clip length cap ·
`--SELECT_METRIC auto|UR|UR_lang_mean|WR` · `--SAVE_ALL_EPOCHS 1` keep every epoch (≈1.1 GB each for wav2vec2-base) ·
`--TIME_BUDGET_MIN 20` stop after 20 min of training, with warmup/decay
following the clock instead of `N_EPOCHS` (fixed-compute comparisons, see `changes/CHANGE7.md`).

### Cloud autoresearch on Kaggle
An agent (Claude Code) can improve the recipe on its own, following Karpathy's *autoresearch* loop: change one thing, run a fixed-time training on a Kaggle T4, keep the change only if dev improves (checked over several seeds), and repeat. Teachers are tuned first (phase A), locked, and then the MTKD student is tuned (phase B). The agent never sees test metrics: it passes `--SKIP_TEST 1`, so the results JSON holds only dev metrics, per-epoch `history`, the dev confusion matrix and per-clip predictions.

- **Protocol:** `autoresearch/program.md`.
- **Recipes:** `autoresearch/recipe_*.args`.
- **Journal:** `autoresearch/notes.md`.
- **Runner:** `autoresearch/kaggle/ark.py`. It runs `build`, `submit`, `status`, `fetch`, `show` and `quota`. It packs the committed code into one Kaggle script, so there's no GitHub push per experiment.
- **Seed and bootstrap check:** `autoresearch/rigor.py`.
- **One-time setup:**
  1. Run `pip install kaggle`, then save your token to `~/.kaggle/access_token` (or run `kaggle auth login`).
  2. Fill in `username` in `autoresearch/kaggle/settings.json`.
  3. Upload the data as a **private** Kaggle dataset: `kaggle datasets create -p data/hf_datasets -r zip --ignore-patterns combined`, with a `dataset-metadata.json` in that folder. Set `"dataset"` in `settings.json`.
     - Alternative: `ark.py build-data`, a CPU kernel that pulls from HF. It only works when the version is saved from the Kaggle editor, because CLI-pushed versions can't see the `HF_TOKEN` secret.
- **Background:** see `changes/CHANGE8.md`.

---

### Emotion from a video (inference)
`predict_video.py` takes any video or audio file that ffmpeg can read and prints which emotion the speech carries. It shows one row per speech segment, then an overall emotion (the duration-weighted mean of the segment probabilities).

```bash
python predict_video.py talk.mp4                                   # timeline + overall emotion
python predict_video.py talk.mp4 --json out.json --csv out.csv     # save the results
python predict_video.py clip.wav --segment fixed --window 4        # fixed 4 s windows instead of speech detection
python predict_video.py talk.mp4 --subtitles                       # outputs/talk_emotions.srt + outputs/talk_emotions.mp4
python predict_video.py talk.mp4 --srt talk.srt --video-out talk_sub.mp4
```

**Output folder.** Every file the tool writes goes to `outputs/` at the repo root, which git ignores and which is created when needed. Use `--out-dir <folder>` (or `$MTKD_OUT_DIR`) to change it. A bare file name given to `--json`, `--csv`, `--srt` or `--video-out` lands in that folder; a path that names a folder (`./x.json`, `~/Desktop/x.mp4`) is used as given.

**Subtitles.** Each speech segment becomes one subtitle shown while it plays, with its time range and the emotion in its own colour: `0:06.7–0:12.4  Neutral (98%)`. Add `--no-time-in-subtitles` to show the emotion alone.
- `--srt` writes a SubRip file for VLC, QuickTime, YouTube or an editor.
- `--video-out` writes an MP4 with the subtitles burned into the picture. If ffmpeg lacks libass, it adds a soft track that players can toggle instead.
- An audio-only input gets a plain dark picture, or its cover art (MP3/M4A album or thumbnail image) when it has one.

- **Model:** `--model <checkpoint>` takes any `.pth` written by `main.py`, a teacher included. The default is `$MTKD_MODEL`, else `checkpoints/models/ckpt/cv_f1_MTKD.pth`: the multilingual DistilHuBERT student, which needs no language flag. Get it from Kaggle with `kaggle kernels output ngnghung/mtkd4ser-cv-f1 -p checkpoints/models --file-pattern 'cv_f1_MTKD\.pth$'`.
- **Requires** `ffmpeg` on the PATH (macOS: `brew install ffmpeg`).
- **What it hears:** the voice only, not the picture. It knows 4 classes (anger, happiness, neutral, sadness) and was trained on acted English and French speech, so expect lower accuracy on noisy or music-heavy audio. Measured test UR of the default model on unseen speakers: about 0.66 for English and 0.81 for French (fold 1).

---

## License

This project is licensed under the [MIT License](LICENSE).

## Chrome extension

The unpacked extension analyzes the audio of the selected Chrome tab and shows a smoothed emotion estimate in a side panel next to the page. It updates about every 2 seconds and keeps a timeline that you can export as CSV or SRT. By default the model runs inside Chrome (onnxruntime-web), so audio never leaves the browser. A local Python server is available as an option in the panel. Design notes: [chrome-extension/DESIGN.md](chrome-extension/DESIGN.md).

1. Prepare the model once. This calibrates the checkpoint on its own dev split and exports it to ONNX. It needs `pip install onnx onnxruntime onnxscript`:

   ```bash
   conda activate ser
   python export_extension_model.py --calibrate --onnx
   ```

2. Copy the browser runtime into the extension (needs Node.js):

   ```bash
   cd chrome-extension
   npm install --no-save onnxruntime-web@1.31.1 && npm run vendor
   ```

3. In Chrome 116 or later, open `chrome://extensions`, turn on **Developer mode**, choose **Load unpacked**, and select the `chrome-extension` folder. After pulling or editing the extension's files, press the reload arrow on its card there. Chrome doesn't pick up a changed manifest (permissions, the keyboard shortcut, how the toolbar click works) until you do.
4. Play a few seconds of clear English or French speech in a regular tab. Click the **Speech Emotion** toolbar button on that tab, or press **Option+Shift+E** (Alt+Shift+E on Windows/Linux), to open the side panel. Then click **Start analysis**.
5. The first estimate arrives after about 6 seconds of audio plus model processing time. The panel identifies the captured tab, and analysis stays with that tab when you switch tabs. Click **Stop analysis** to end. Closing the captured tab also ends capture. The timeline stays available for export until the next start. Its times are seconds since Start, not the video's own time.

Before relying on it, run the manual acceptance check in [chrome-extension/EVALUATION.md](chrome-extension/EVALUATION.md). To use another checkpoint without exporting it, choose **Local Python server** under **Model runs** and start `python serve_extension.py --model /path/to/checkpoint.pth` (add `--extension-id <id from chrome://extensions>` to accept only this extension). Developer check of the in-browser model: open `chrome-extension://<extension id>/selftest.html`.

The model was trained on acted English and French speech. On held-out tests it gets about 65% unweighted recall across four classes, and real web audio will usually do worse. Treat estimates on music, mixed audio, and everyday conversation as exploratory.
