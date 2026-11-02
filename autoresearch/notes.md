# autoresearch notes

The memory of the search across sessions. Before each run, write the hypothesis. After each run, write what was learnt. Keep it short.

## Current best
- Phase A EN: 0.7796 dev UR (A001 baseline, 3-seed mean, sd 0.015). JSONs in runs/A001_baseline.
- Phase A FR: **0.8472** dev UR, WavLM-base-plus (A003 s42 + A004 s43/s44; mean of 0.833/0.833/0.875). Commit 5140199.
  - Previous: 0.7569 with wav2vec2-base (A001).
- **Teachers LOCKED** (tag `teachers-v1`, kernel `ngnghung/mtkd4ser-teachers`, files `teachers_v1_EN.pth` and `teachers_v1_FR.pth`):
  - EN wav2vec2-base: dev 0.7516. This draw is lower than the A001 seed mean of 0.780, because time-budget runs aren't bit-reproducible (s/epoch varies 200–225).
  - FR WavLM-base-plus: dev 0.8750.
  - Test numbers are recorded only in results.tsv, for the human.
- **Phase B, FT-only student** (B001, DistilHuBERT, 15 min): UR_lang_mean **0.6798** (0.676/0.684/0.680, sd 0.004); EN 0.697, FR 0.663. This is the bar MTKD must beat.
- **Phase B, MTKD baseline** (B002, language routing, λ=0.25, T=5): UR_lang_mean **0.6829** (0.682/0.675/0.691); EN 0.696, FR 0.670. That is **+0.3 vs FT-only (CI [−1.5, +2.1]), not significant.**

## Learnings
- 2026-10-23 S000_smoke (infra check, wav2vec2-base L2, EN S1, 3 min): works end-to-end on a Kaggle T4.
  - 60 s/epoch over 3965 clips, 2.7 GB peak memory, dev UR 0.594 after 3 epochs.
  - Overhead is about 5 min per job (boot, pip, model download, decode, dev evals). Wall time was 8.1 min.
  - Dev confusion: happiness is often predicted as neutral (54/166), and neutral splits toward happiness and sadness.
  - Infra fixes needed on the way: read-only /kaggle/input (MTKD_CACHE_DIR), and datasets 3.x vs new torchvision (VideoReader).

- A001 baseline (wav2vec2-base FT, 138 min wall for 6 jobs):
  - **EN** (225 s/epoch → 8 epochs in 30 min, 3.5 GB peak):
    - Train UR reaches 0.93 while dev peaks around epoch 5–8. Dev swings by ±2–5 pt from one epoch to the next, so the single best epoch is a noisy pick.
    - The best epoch is often the last (7–8), so the run may still be budget-bound.
    - Neutral is predicted as happiness (34/135), and happiness as neutral (seed 43: 42/166).
    - Memory headroom is large (3.5 of 15 GB), so a larger batch or a larger backbone fits.
  - **FR** (11 s/epoch → 56 epochs):
    - The best epoch is 8–18, so 10 min is far more than needed and overfits. A 4–5 min budget would save quota.
    - Neutral is the weak class (6–7/12 correct, the rest go to happiness), and sadness → happiness is 6–7/24.
    - One FR neutral clip moves UR by 2.1 pt.
- **A002_layersum** (`LAYER_SUM 1`, seed 42) → **DISCARD**.
  - EN 0.7907: +1.1 vs the baseline mean but only +0.1 vs the same seed (bootstrap P(gain>0)=0.52).
  - FR 0.7292: −2.8.
  - Conclusion: last-layer pooling isn't the bottleneck for wav2vec2-base here.
- **Protocol note:** screen against the **same-seed** baseline as well as the 3-seed mean. Seed noise on EN dev is ±1.5 pt, so a gain against the mean alone can be pure seed luck.
- **A003_wavlm** (WavLM-base-plus for both languages, seed 42):
  - **EN 0.7433, −4.6 vs the same seed (P=0.009) → discard for EN.** WavLM is 257 s/epoch and peaks at 13.5 GB (tight on a T4). Dev peaked at epoch 5 and then fell.
  - **FR 0.8333, +7.3.** Neutral is now 10/12 correct (was 6–7).
- **A004_wavlmFR** (FR-only seeds 43/44): 0.833 and 0.875. 3v3 bootstrap +9.0 pt, CI [+1.0, +17.1] → **KEEP: the FR teacher is now WavLM-base-plus.**
  - WavLM FR peaks later (epoch 21–34, vs 8–18 for wav2vec2). The 10-min budget is still enough.
- **Lesson:** the best backbone differs per language here. EN (IEMOCAP, conversational) prefers wav2vec2-base under a 30-min budget. FR (CaFE, acted) prefers WavLM.
- **A005_lrEN** (EN LR 6e-5, seed 42) → **DISCARD**.
  - 0.7749: −1.5 vs the same seed (P=0.19), −0.5 vs the 3-seed mean.
  - Train UR reaches 0.98 while dev stays at 0.76–0.78. **EN overfits; it is not budget-bound.** The late best epoch was just dev noise.
  - Next: regularisation or augmentation, not more speed.
- **A006_specaugEN** (EN MASK_TIME_PROB 0.15 + MASK_FEATURE_PROB 0.1, seed 42) → **DISCARD**.
  - 0.7590: −3.0 vs the same seed (P=0.04).
  - Train UR still reaches 0.95, so heavier masking doesn't cure the overfitting; it just costs signal.
  - Heavier masking of wav2vec2 inputs hurts emotion cues, which are prosodic and spread out over time.
- **EN status:** 4 ideas tried, 0 kept (layer sum, WavLM, LR×2, SpecAugment). The baseline EN recipe is strong for a 30-min budget.
- **A007_bs16EN** (EN batch 16, seed 42) → **DISCARD**.
  - 0.7639: −2.6 vs the same seed (P=0.06), −1.6 vs the 3-seed mean. Peak memory 6.0 GB.
- **Caution on "same seed":** once a change alters the training dynamics, the same seed doesn't give a paired comparison. The seed-42 baseline (0.7895) was also the best of the three baseline seeds. Trust the 3-seed mean comparison more.
  - Against the mean, EN candidates fell in −2.0…+1.1. **Nothing beat the baseline beyond the seed noise (sd 1.5).**
- **A008_freeze4EN** (EN FREEZE_LAYERS 4, seed 42) → **DISCARD**.
  - 0.7183: −6.1 vs the 3-seed mean (P=0.001). 150 s/epoch (12 epochs), 56.9M trainable params.
  - Underfits: dev peaks at only 0.72. The lower layers need adapting for emotion.
- **Phase A stop rule hit:** 6 consecutive EN discards (A002, A003-EN, A005, A006, A007, A008).
  - Locked recipe: **EN = baseline wav2vec2-base, LR 3e-5, batch 8; FR = WavLM-base-plus** (commit 9cf965a recipe).
  - EN ideas left untried: XLS-R-300m (too slow and heavy for a 30-min T4 budget), layer-wise LR decay, unfreezing the CNN.
- **B003_lambda05** (λ_KD 0.5, seed 42) → **DISCARD**: 0.6846, +0.2 vs B002 (P=0.58).
- **Why KD ≈ FT so far:**
  - The KD loss is correctly T²-scaled and larger than CE (2.9→0.30 vs 1.17→0.15), so it isn't vanishing.
  - The teachers saw these exact train clips and agree with the hard labels about 90% of the time. Soft targets add little beyond the labels.
  - Teacher-logit caching costs about 6 min per kernel (155 s EN + 212 s FR). Seeds in one kernel share it.
- **FR is the gap:** teacher dev 0.875 vs student FR 0.66–0.69. FR is only 336 of the 4301 train clips (8% of batches).
- **B004_balMTKD / B005_balFT** (BALANCE_LANG 1, seed 42) → **DISCARD both**.
  - MTKD 0.6620 (−2.1 vs the B002 mean); FT 0.6612. FR drops to 0.615 in both.
  - Oversampling 336 FR clips with replacement overfits FR. Under balancing, KD vs FT is +0.1, so KD still adds nothing.
- **B006_confidence / B007_uniform** (seed 42) → **DISCARD both**.
  - confidence 0.6726 (−1.0 vs the B002 mean, P=0.28); uniform 0.6736 (−0.9, P=0.28).
  - The confidence router ends up near-uniform (EN 0.53 / FR 0.47). Each teacher is confident even on the other language's clips, so confidence doesn't identify the right teacher.
  - **Research finding:** the language oracle ≥ cross-lingual mixing for this student. Mixing costs about 1 pt (within noise but consistent).
- **Phase B tally:** every KD variant so far is within ±1 pt of FT-only. Suspected bottleneck: student capacity (DistilHuBERT has 2 layers).
- **B008_w2vL3 / B009_w2vL3FT** (wav2vec2-base L3 student, 30.8M, seed 42) → **DISCARD**.
  - MTKD 0.6469 (−3.6 vs the DistilHuBERT B002 mean); FT 0.6386; KD effect +0.8 (noise).
  - A truncated wav2vec2 is a worse small student than DistilHuBERT, which was itself distilled to work at 2 layers. Capacity isn't the bottleneck.
- **B010/B011** (student LR 1e-4, MTKD and FT, 3 seeds each) → **DISCARD** (keep rule not met).
  - MTKD 0.7003/0.6829/0.6869 = **0.6900**; FT 0.6810/0.6802/0.6790 = 0.6801. Seed 42 was lucky.
  - MTKD LR 1e-4 vs MTKD LR 5e-5: +0.7 (CI [−1.6, +3.1], P=0.73).
  - **KD effect at LR 1e-4 (MTKD vs FT twin): +1.0 (CI [−1.2, +3.3], P=0.82).** The FT twin overfits (train UR 0.995) and KD seems to regularise it.
  - This is the most promising lead, but it isn't significant with 3 seeds.
- **Phase B stop rule hit:** 6 consecutive discards (B003, B004, B006, B007, B008, B010).

## Final summary (2026-10-24)
- **Teachers (tag teachers-v1):**
  - EN wav2vec2-base: dev 0.752, test UR 0.682.
  - FR WavLM-base-plus: dev 0.875, test UR 0.833. +9.0 pt dev vs wav2vec2-base, CI [+1.0, +17.1].
- **Student (DistilHuBERT, 23.7M, 4× smaller), dev UR_lang_mean:**
  - FT-only: 0.680.
  - MTKD (language routing, λ 0.25, T 5, LR 5e-5): 0.683, the recipe kept.
  - MTKD with LR 1e-4: 0.690 (best mean, not significant).
- **Routing:** language (0.683) ≥ uniform (0.674) ≈ confidence (0.673). The confidence router can't tell the right teacher apart, because both teachers are confident on every clip.
- **What didn't help:**
  - EN teacher: layer sum, LR×2, SpecAugment, batch 16, freezing.
  - Student: λ 0.5, language balancing (FR overfits), wav2vec2-L3 as the student.
- **Main limitation:** the teachers' logits are computed on clips the teachers were trained on (train acc ≈ 90%, max-prob ≈ 0.95), so the soft labels carry little extra information.
  - Next step (needs a human decision): out-of-fold teacher logits, i.e. teachers trained on K-fold splits of the train set, so each clip's soft label comes from a teacher that never saw it. Cost: about 4–5 extra teacher trainings.
- **Not done yet:** the cross-fold check (other IEMOCAP sessions / CaFE folds). It needs CaFE folds 2–6 uploaded and per-fold teachers, about 9 GPU-h.

## Hypotheses

- **OOF teachers** (CHANGE9; kernels `mtkd4ser-teachers-oof-en/-fr`):
  - EN dev 0.746/0.753/0.754/0.767 (mean 0.755, same as the full teacher). FR 0.844/0.740/0.771/0.802 (mean 0.789).
  - **B013_oofLR** (OOF + LR 1e-4, 3 seeds) → **DISCARD**:
    - 0.673/0.679/0.671 = 0.6744.
    - −1.6 vs the non-OOF B010 (P=0.11), −0.6 vs the FT twin.
  - **Why:** OOF own-language train accuracy is EN 0.680 and FR 0.774, but mean max-prob stays 0.964 / 0.948. The OOF teachers are overconfident and wrong on about a third of the EN clips, so KD transfers confident errors.
  - **The real ceiling:** the EN teacher's accuracy on unseen speakers (about 0.68–0.75) is barely above the DistilHuBERT student's own EN (about 0.70), so there is little to distil. Further KD gains need a stronger EN teacher, not a better distillation trick.
  - B012_oof (OOF + LR 5e-5) crashed on the Kaggle side (ERROR with an empty log) and was not rerun, to save quota for the cross-fold check.
- **Cross-fold check DONE** (2026-10-24; seed 42, test enabled, 5 folds S{k}F{k}). Full table: `autoresearch/crossfold_report.txt`.
  - Teachers, test UR:
    - EN wav2vec2-base 0.682/0.750/0.675/0.635/0.712, mean **0.691**.
    - FR WavLM 0.833/0.625/0.615/0.906/0.646, mean **0.725**.
  - Students (DistilHuBERT), test UR_lang_mean:
    - **FT 0.629 ± 0.078.**
    - **MTKD 0.629 ± 0.070.**
    - Δ = **+0.0 pt**, fold-bootstrap CI [−4.6, +3.5]; MTKD better on 3/5 folds.
  - By language:
    - EN: FT 0.615 → MTKD **0.632** (+1.7; better on 3/5, worse by ≤0.2 on the other 2).
    - FR: FT 0.642 → MTKD 0.625 (−1.7, std 0.13 because each fold has only 2 FR test speakers).
  - **Conclusion:** with these teachers, MTKD doesn't improve the 4×-smaller multilingual student on average. There is a small, fairly consistent EN gain. FR is dominated by fold/speaker variance.
  - The single-fold dev results (S1F1) overstated FR effects: the FR dev→test gap is up to 0.3.

### C001_mfccFT / C002_mfccMTKD – MFCC student (CHANGE13, written 2026-11-02, before any code)
- **Change:** a new student card, `--BACKBONE mfcc-cnn`. It computes 40 MFCCs + Δ + ΔΔ (25 ms window, 10 ms hop), normalises them per clip over real frames, runs 4 × Conv1d(128, k=5) blocks, mean-pools over real frames and outputs 4 classes (about 0.3M params, trained from scratch). Phase-B settings otherwise: S1F1, 15 min, 3 seeds, LR 1e-3.
- **Observed:** the KD ceiling is low because the EN teacher (about 0.69 test) is barely stronger than the 24M DistilHuBERT student (about 0.70 EN dev), so there is little to distil (see OOF above). A much weaker student leaves a larger teacher–student gap.
- **Mechanism:**
  - Q1: without pretraining, a small CNN on MFCCs learns emotion only from about 4k labelled clips. MFCCs also discard most pitch detail.
  - Q2: a larger teacher–student gap means the teachers' soft labels carry more information the student lacks.
- **Prediction:**
  - Q1 (C001, FT): dev UR_lang_mean ≥ 10 pt below B001 (0.680), i.e. ≤ 0.58.
  - Q2 (C002, MTKD vs C001): gain > +0.3, the gain DistilHuBERT got (B002), ideally ≥ +2 pt.
  - Secondary signal: the gain should come mostly from EN, where the teacher/student gap is largest.
- **Falsified if:** C001 is within 5 pt of B001 (MFCC nearly as good), or C002 − C001 has a CI that includes 0 with 3 seeds.
- **Detectable?:**
  - Q1: yes. The 3v3 CI half-width in phase B is about ±1.8 pt, far below a 10-pt gap.
  - Q2: only if the gain is ≥ 2 pt. Otherwise it needs the 5-fold check.
- **Evidence:**
  - Q1, **exploratory:** no directly comparable MFCC-CNN result with speaker-independent 4-class IEMOCAP and UA was found in a light search. Neumann & Vu 2017 (https://arxiv.org/abs/1706.00612) compare acoustic input features for a CNN on IEMOCAP, but the abstract gives no protocol or numbers. Similarity is unknown.
  - Q2, **analogous:** Kounadis-Bastian et al. 2024, Wav2Small (https://arxiv.org/abs/2408.13920) distil a WavLM/wav2vec2 teacher into tiny (72K-param) students. The abstract says training small models on human labels alone was unsuccessful. Setting: dimensional SER (A/D/V, CCC), MSP-Podcast, no head-to-head numbers in the abstract, so similarity is medium.
- **Tried before:** no (students so far: DistilHuBERT, wav2vec2-L3).
- **Outcome (2026-11-02, commit 5b91db4, 113 GPU-min for both):**
  - **Q1 HELD.** C001 dev UR_lang_mean 0.532/0.543/0.565 = **0.547**, **−13.3 pt vs B001** (rigor CI [−20.0, −7.0], P(gain>0)=0.001). EN 0.541, FR 0.552.
    - The curve shows heavy overfitting. Train UR reaches 1.00, but dev plateaus around 0.50–0.55 from about epoch 10. The model runs about 63 epochs in 15 min, vs 11 for DistilHuBERT.
    - Caveat: the best-dev pick is a max over about 63 noisy epochs (vs 11), which flatters MFCC. The true gap is likely a bit larger than 13 pt.
    - Confusion: happiness ↔ neutral and sadness → neutral/happiness dominate, like B001 but worse.
  - **Q2 FAILED.** C002 0.543/0.542/0.529 = **0.538**, **−0.8 pt vs C001** (CI [−4.5, +2.8], P=0.32), not significant. The prediction (> +0.3, ideally ≥ +2) did not hold.
    - **Secondary signal held in direction:** EN **+2.8** (CI [−0.1, +5.9], P=0.97, just short of significance), FR **−4.5** (CI [−10.7, +1.8], P=0.09).
    - This is the same split as DistilHuBERT in the cross-fold check (EN +1.7, FR −1.7), but about twice as large on both sides.
    - In C002, FR dev falls over training (about 0.50 at epoch 9–15, about 0.35–0.40 by the end), while FT's FR stays around 0.50–0.55.
  - **Learned:**
    - A weaker student did not make MTKD pay off overall. The EN teacher helps more when the gap is larger (supports the "EN gap" mechanism), but the FR teacher actively hurts, so the two cancel.
    - The FR harm now looks systematic, not just fold noise: it appears with both students.
  - **Next ideas** (each needs its own hypothesis):
    - (a) KD from the EN teacher only: FR clips get CE only. This isolates whether the FR teacher's soft labels are the problem.
    - (b) Calibrate or soften the FR teacher (it was trained on these exact clips, so its train-set logits are near one-hot and overconfident).
    - (c) Regularise the MFCC student (SpecAugment-style masking, a smaller network) before using it as a KD testbed.

## Needs human
