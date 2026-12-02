# Change Summary (CHANGE 13): MFCC baseline student (`--BACKBONE mfcc-cnn`)

A new model option; nothing existing changes. Every Hugging Face backbone, existing checkpoint (`.pth`), teacher-logit cache, results JSON and run name keeps working. **No retraining needed.**

## 1. Why

Every model so far is a pretrained self-supervised speech model (wav2vec2, WavLM, DistilHuBERT). Two questions need a model without pretraining:
- **How much does pretraining add?** A classic MFCC model trained on the same labelled clips gives the floor that the pretrained students should be measured against.
- **Does distillation help a weaker student more?** The cross-fold check (`autoresearch/notes.md`) found MTKD = FT for DistilHuBERT, partly because the EN teacher is barely stronger than that student. A much weaker student leaves a larger gap for the teachers to fill.

The hypothesis, predictions and evidence are in `autoresearch/notes.md` (C001_mfccFT / C002_mfccMTKD), written before the code.

## 2. What it is

`mtkd4ser/mfcc.py`, `MFCCClassifier` (about 0.3M parameters, all trained from scratch):

| Step | What it does |
| :-- | :-- |
| MFCC features | `torchaudio.transforms.MFCC`: 40 coefficients from 64 mel bands, 25 ms window, 10 ms hop, plus Δ and ΔΔ → 120 numbers per frame. Always fp32, with CUDA autocast turned off for this step. |
| Normalise | per clip and coefficient, zero mean / unit variance over the clip's real frames |
| Small network | 4 × (Conv1d 128 channels, kernel 5 → LayerNorm over channels → ReLU → Dropout 0.1) |
| Pick the emotion | mean over the real frames → Linear → 4 logits |

**Padding never changes a clip's logits:**
- Features are computed per clip on its unpadded audio.
- Padded frames are zeroed before every convolution and left out of the normalisation and pooling.
- LayerNorm is used instead of BatchNorm, so no statistic depends on the other clips in the batch.

`tests/test_mfcc.py` checks this directly: a clip alone and the same clip padded in a batch give the same logits.

## 3. How it plugs in

`models.build_model("mfcc-cnn")` wraps `MFCCClassifier` in `SERModel` with the waveform normalisation turned off, because the model normalises its own features. `MFCCClassifier.forward` returns an object with `.logits`, as Hugging Face models do. Everything downstream therefore works unchanged:
- FT, KD and MTKD students;
- the teacher cache;
- checkpoints and rebuilding from `model_config = {"backbone": "mfcc-cnn", "num_layers": None}`;
- `run_name` (`…_mfcc-cnn_seed42`);
- `summarize_results.py`;
- `predict_video.py`.

`--NUM_LAYERS` with `mfcc-cnn` raises a clear error instead of being silently ignored. torchaudio was already a dependency, so there are no new packages.

## 4. Using it

```bash
python main.py --PARADIGM FT --LINGUALITY Multilingual --BACKBONE mfcc-cnn --LEARNING_RATE 1e-3
python main.py --PARADIGM MTKD --LINGUALITY Multilingual --ROUTING language --BACKBONE mfcc-cnn \
    --LEARNING_RATE 1e-3 --TEACHER_EN_CKPT <path> --TEACHER_FR_CKPT <path>
```

The learning rate matters: 3e-5 / 5e-5 suit fine-tuning pretrained models, but a network trained from scratch needs about 1e-3.

## 5. Tests

- `tests/test_mfcc.py`: output shape and size, padding invariance, checkpoint round trip, `--NUM_LAYERS` rejected.
- `tests/test_smoke.py`: an FT and an MTKD run with `--BACKBONE mfcc-cnn`, fully offline (nothing is downloaded).
