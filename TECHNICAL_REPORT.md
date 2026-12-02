# MTKD4SER Technical Report

MTKD4SER assigns English and French speech to one of four categories (anger, happiness, neutral, and sadness). Its main research question is whether one model can learn to recognize emotion better by studying the predictions of two specialists, one trained on English and one on French. To answer that, the project compares a model trained on human labels alone with a student trained on both labels and teacher predictions. Either trained model can label segments of a new audio or video recording.

## 1. System architecture

```mermaid
flowchart LR
    Prep["Dataset preparation"] --> Data["Dataset loader"]
    Train["Training entry point"] --> Data
    Train --> Teachers["Teacher supervision"]
    Train --> Models["Speech models"]
    Train --> Loop["Training loop"]
    Data --> Loop
    Teachers --> Loop
    Models --> Loop
    Loop --> Loss["Loss and metrics"]
    Loop --> Artifacts["Saved models and experiment results"]
    Artifacts --> Summary["Results summary"]
    Artifacts --> Media["Media inference"]
    Media --> Models
    Cloud["Kaggle experiment runner"] --> Train
```

The system has three main workflows. Data preparation turns recordings into speaker-independent datasets. Training consumes those datasets and produces a saved model and evaluation results. Media inference loads a saved model and turns new recordings into emotion timelines. The experiment runner repeats the training workflow under controlled settings.

## 2. Dataset preparation and batching

```mermaid
flowchart LR
    EN["IEMOCAP · English"] --> Prep["Reformat corpora"]
    FR["CaFE · French"] --> Prep
    Prep --> CSV["16 kHz mono WAVs and split CSVs"]
    CSV --> Arrow["Export local Arrow datasets"]
    Arrow --> Hub["Optional Hugging Face Hub upload"]
    CSV --> Load["Load selected dataset folds"]
    Arrow --> Load
    Hub --> Load
    Load --> Decode["Decode and truncate waveforms"]
    Decode --> Collate["Pad each batch and build attention masks"]
```

IEMOCAP has five outer folds. The selected session supplies the test set, one designated speaker from another session supplies development data, and the remaining speakers supply training data. CaFE has six outer folds. Each fold holds out a speaker pair for testing and another pair for development. Dataset preparation checks that the three splits share no speakers. Multilingual runs concatenate corresponding English and French splits, so the fold identifiers remain meaningful when the corpora are combined.

For each corpus, the loader tries local Arrow, then local split CSVs, then the configured Hugging Face Hub dataset. Decoding produces unpadded float32 waveforms at 16 kHz and limits each clip to a configurable maximum duration (20 seconds by default). Every row carries its emotion label, language ID, speaker ID, and row index. The collator pads each batch to its longest waveform and marks valid samples in an attention mask. The row index lets the trainer retrieve the correct teacher predictions even when batches are shuffled or language-balanced.

## 3. Model architecture

```mermaid
flowchart LR
    Audio["Waveform batch and attention mask"] --> Select{"Backbone"}
    Select --> Norm["Waveform normalization when configured"]
    Norm --> Encoder["Pretrained speech encoder"]
    Encoder --> Head["Audio classification head"]
    Select --> Features["MFCCs, deltas, and delta-deltas"]
    Features --> Conv["Temporal CNN and masked pooling"]
    Conv --> Linear["Linear classification head"]
    Head --> Logits["Four emotion logits"]
    Linear --> Logits
```

The standard path uses Hugging Face Transformers to load a pretrained audio classifier backbone such as wav2vec 2.0 or DistilHuBERT. The wrapper applies masked waveform normalization when the backbone requests it and passes the mask into the model. The builder freezes the convolutional feature encoder where the model exposes that capability. The model can use fewer transformer layers, while the four-output classification interface stays the same.

The MFCC-based CNN trains from scratch. It extracts mel-frequency cepstral coefficients (MFCCs) and their first and second temporal differences using torchaudio. A temporal CNN processes the features, which are pooled over valid frames before a linear classifier. Both paths return the same four logits, so a compact student can learn from a teacher with a different internal architecture.

A third path, the frozen probe, keeps a pretrained encoder (wav2vec 2.0, WavLM, HuBERT, or Whisper) fixed and trains only a linear classifier on the mean and standard deviation of its last-layer frames, pooled over valid frames. The representation studies used it to compare frozen encoders, and frozen Whisper-medium features supplied the Whisper teacher targets in the later distillation experiments. Probe checkpoints store the full frozen encoder together with the classifier.

## 4. Training lifecycle

```mermaid
flowchart TD
    CLI["Parse config and seed runtime"] --> Paths{"Training run?"}
    Paths -->|Yes| Validate["Resolve and validate teacher checkpoints for KD or MTKD"]
    Paths -->|No| EvalData["Prepare selected folds"]
    EvalData --> Saved["Restore specified model checkpoint"]
    Saved --> Test["Evaluate test split"]
    Validate --> Data["Prepare folds and train rows"]
    Data --> Paradigm{"Training paradigm"}
    Paradigm -->|FT| Train["Build model and train"]
    Paradigm -->|"KD or MTKD"| Cache["Prepare teacher logits and router"]
    Cache --> Train
    Train --> Dev["Score development split and save checkpoints"]
    Dev --> Stop{"Training complete?"}
    Stop -->|No| Train
    Stop -->|Yes| Best["Restore best development checkpoint"]
    Best --> Export{"Skip test?"}
    Export -->|Yes| DevJSON["Write development results"]
    Export -->|No| Test
    Test --> TestJSON["Write test results"]
```

A run configuration specifies the dataset folds, model, training method, and optimization settings. The trainer builds batches, can balance sampling across languages, and updates trainable parameters with AdamW. It supports gradient accumulation, gradient clipping, and CUDA mixed precision. Learning-rate warmup and decay can follow optimizer steps or elapsed training time. Training stops at the epoch limit, when the time budget runs out, or when development scores stop improving for the configured patience.

The trainer saves the best and latest checkpoints. Checkpoints include model weights, architecture metadata, training configuration, and optimizer, scheduler, and scaler state. The same checkpoint format supports evaluation, resuming training, and media inference. Restoring a Transformers-based model also requires access to its base model through local storage or the Hugging Face Hub.

## 5. Multi-teacher distillation

```mermaid
flowchart LR
    T["Frozen teacher checkpoints"] --> C["Cache train logits by row and teacher"]
    Batch["Batch waveform and attention mask"] --> S["Student model"]
    Batch --> Index["Batch row indices"]
    Index --> L["Gather teacher logits"]
    C --> L
    S --> R["Router"]
    L --> R
    Lang["Language IDs for language routing"] --> R
    R --> KL["Weight per-clip, per-teacher KL"]
    L --> KL
    S --> KL
    S --> CE["Cross-entropy"]
    Y["Emotion labels"] --> CE
    CE --> Loss["Combined student loss"]
    KL --> Loss
```

| Paradigm | Supervision |
| --- | --- |
| Fine-tuning (`FT`) | Emotion labels through cross-entropy. A monolingual FT checkpoint can serve as a teacher. |
| Knowledge distillation (`KD`) | Emotion labels plus softened predictions from one frozen teacher. |
| Multi-teacher knowledge distillation (`MTKD`) | Emotion labels plus softened predictions from English and French teacher streams. A router weights each stream per clip. |

For standard distillation, the loss is `(1 − λ) × CE + λ × KD`. The distillation calculation divides logits by temperature `T`, computes `T² × KL(teacher ‖ student)` for each clip and teacher, applies that clip's router weights, then averages across the batch. With `B` batch clips and `K` teacher streams, student logits have shape `[B, 4]`, teacher logits have shape `[B, K, 4]`, and router weights have shape `[B, K]`.

| Router | How it assigns weights |
| --- | --- |
| Language-based | Uses the clip's known language ID to select its matching teacher. Falls back to uniform weights when no teacher matches. |
| Uniform | Assigns every teacher equal weight. |
| Cosine similarity | Applies a softmax to student–teacher logit similarities scaled by a routing temperature. |
| Confidence-based | Computes confidence as one minus normalized entropy of each teacher's prediction at temperature 1, then applies a softmax scaled by a routing temperature. |

Frozen teachers normally score the training clips before model optimization begins. The cache uses checkpoint metadata and the dataset fingerprint to distinguish runs. The trainer gathers cached rows by index and updates the student alone. Evaluation and media inference run the trained model independently of the teachers and router. The mixup experiment runs frozen teachers during training on the same mixed waveforms fed to the student. The teacher-filter and label-gate options can suppress individual teacher contributions. When all routed contributions for a clip are suppressed, its loss reduces to ordinary cross-entropy. The French transfer experiment adds unlabelled MLS speech and uses a routed soft or hard teacher target for its cross-entropy term.

### Speaker separation in teacher supervision

Training checks a teacher's stored fold metadata against the student's outer folds where they overlap. Older checkpoints with missing run configuration trigger a warning because the check depends on that metadata. Optional out-of-fold (OOF) teachers address a second question within the training split. Each same-language training clip receives predictions from the teacher that was trained with its speaker group withheld. The trainer checks that each teacher corresponds to the expected speaker group.

```mermaid
flowchart LR
    Outer["Outer split keeps development and test speakers apart"]
    Outer --> Train["Training speakers only"]
    Train --> Seen["All groups except group k"]
    Train --> Held["Held-out speaker group k"]
    Seen --> Teacher["Fit teacher k"]
    Teacher --> Score["Generate teacher logits for group k"]
    Held --> Score
    Score --> Student["Train student on outer training split"]
```

## 6. Evaluation and experiment workflow

Unweighted recall (`UR`) averages recall across emotion classes present in the evaluated split. `WR` weights class recall by support. Evaluation also reports accuracy, macro F1, and probability-based calibration metrics when probabilities are available. For multilingual development data, the default selection metric averages per-language UR with each language weighted equally. The saved experiment summary records run configuration, scores, and, for training runs, epoch history and efficiency measurements.

```mermaid
flowchart LR
    Recipe["Experiment settings and code version"] --> Build["Package the experiment"]
    Build --> Run["Kaggle job with attached data and checkpoints"]
    Run --> Fetch["Retrieve run outputs"]
    Fetch --> Results["Result JSON and logs"]
    Results --> Rigor["Seed checks and bootstrap analysis"]
    Results --> Fold["Paired FT and MTKD fold comparison"]
```

Experiments tune the monolingual teachers first, then hold their checkpoints fixed while tuning the student. Exploratory runs use development scores and a fixed training-time budget. Final comparisons evaluate on held-out test speakers. The Kaggle runner packages a versioned snapshot of the code, runs it with the required data and checkpoints, and retrieves the results. Comparisons across random seeds and paired folds help show how sensitive the results are to the experimental setup.

The main held-out comparison uses five paired English and French test folds, two seeds per fold, matched update counts, and a DistilHuBERT student. Scores are unweighted recall with equal weight given to each language, and brackets are paired fold-and-seed bootstrap 95% intervals against human labels alone.

| Student supervision | EN UR | FR UR | Mean UR | Difference in mean |
| --- | --- | --- | --- | --- |
| Human labels only | 62.13 | 67.40 | 64.76 | reference |
| Two fine-tuned specialists, language-routed | 62.14 | 66.35 | 64.24 | −0.52 [−3.13, +1.69] |
| One bilingual fine-tuned teacher | 63.26 | 64.27 | 63.77 | −0.99 [−3.23, +1.14] |
| Frozen Whisper-medium heads, both languages | 64.24 | 64.58 | 64.41 | −0.35 [−3.49, +2.79] |
| Whisper heads, English only | 63.66 | 60.42 | 62.04 | −2.72 [−5.38, −0.37] |
| Whisper heads, French only | 62.07 | 65.10 | 63.59 | −1.18 [−2.92, +0.41] |
| Human labels + Oréau French data | 62.33 | 62.92 | 62.62 | −2.14 [−4.26, +0.54] |
| Whisper heads + Oréau French data | 64.45 | 65.52 | 64.98 | +0.22 [−3.56, +3.64] |

No recipe improved the mean over human labels with an interval that excludes zero. Whisper distillation raised English recall by +2.12 points [+1.03, +3.30]. Distilling English alone lowered French recall by −6.98 points [−12.09, −2.92], and French distillation helped French only when English distillation was also active (interaction +6.46 [+1.25, +11.67]). Matching Whisper's pooled features for French instead of its class scores did not recover French recall (−0.42 [−2.60, +1.56] against English-only distillation).

An earlier comparison with one seed per fold gave 62.85% for both fine-tuning and specialist distillation, with three of five folds favoring distillation and a fold-bootstrap interval of −4.59 to +3.54 points. The two-seed comparison above supersedes it.

## 7. Audio and video inference

```mermaid
flowchart LR
    File["Audio or video file"] --> Decode["FFmpeg extracts mono 16 kHz audio"]
    Decode --> Segment["Energy-based speech detection or fixed windows"]
    Segment --> Predict["Checkpoint model predicts each segment"]
    Predict --> Timeline["Emotion timeline with probabilities"]
    Timeline --> Overall["Duration-weighted overall prediction"]
    Timeline --> Outputs["Terminal, JSON, CSV, SRT, or subtitled MP4"]
    Overall --> Outputs
```

The inference tool uses FFmpeg to extract the audio track. By default it detects speech using waveform energy. It batches the segments and passes them through the saved model. Each segment receives a four-class probability distribution. The overall prediction uses a duration-weighted average of those distributions. Video frames can carry the rendered subtitles, while the classifier takes waveform input. The reported confidence is the model's top softmax score, and inference on noisy or music-heavy media can differ from results on the acted English and French benchmark clips.

## 8. Technology stack

| Technology | Role in this codebase |
| --- | --- |
| Python 3.10+, argparse, dataclasses | Command-line tools, run configuration, and experiment orchestration. |
| PyTorch and torchaudio | Tensor operations, data loading, training, checkpoint serialization, and MFCC extraction. Training can select CUDA, Apple MPS, or CPU. |
| Hugging Face Transformers | Pretrained speech backbones and model metadata, plus the default step-based learning-rate schedule. |
| Hugging Face Datasets, Arrow, and Hub | Dataset loading, audio decoding, split export, and optional remote storage. |
| NumPy, pandas, SciPy, and scikit-learn | Signal preparation, experiment tabulation, and scoring. |
| FFmpeg | External executable for decoding media and generating subtitled video. |
| Kaggle CLI and GPU runtime | Remote experiment submission, execution, and artifact retrieval. |
| pytest | Unit tests for core behavior and offline integration coverage using local fixtures. |
