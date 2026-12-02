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

### D001_kddiag – why does the FR teacher hurt? Teacher soft-label quality + student–teacher agreement (written 2026-11-06, before any code)
- **Change:** measurement only; no model, loss or data change.
  - New metrics: macro-F1 always. When probabilities are available, also NLL, Brier score, ECE (15 bins) and mean confidence. Per-clip dev probabilities are saved from now on.
  - Teacher diagnostics, per teacher, on its own-language train clips. These are the exact soft labels the students were trained on (teachers-v1 cache, S1F1):
    - agreement with the hard label;
    - mean max-prob at T=1;
    - **off-label mass at the KD temperature**, 1 − p_T(true class) at T=5: the part of the KD target that the hard label doesn't already give.
  - Teachers-v1 dev predictions, used for student–teacher top-1 agreement (fidelity). The students come from the saved dev predictions of B001/B002 (DistilHuBERT) and C001/C002 (MFCC), so **no student is retrained**. The FT twin is the independent-student control from Stanton et al.
- **Observed:**
  - MTKD vs FT splits by language with both students: EN +1.7 / FR −1.7 (5-fold, DistilHuBERT) and EN +2.8 / FR −4.5 (C002 vs C001).
  - Teacher gap recovered (5-fold test) = (MTKD − FT) / (teacher − FT): EN (0.632 − 0.615) / (0.691 − 0.615) ≈ +22%; FR (0.625 − 0.642) / (0.725 − 0.642) ≈ −20%. The FR student gets worse although its teacher is 8 pt better.
  - At their saved checkpoints the teachers fit their train clips very differently: FR (WavLM) train acc 0.973 (epoch 20, 336 clips) vs EN (wav2vec2) 0.893 (epoch 6). Both were measured in train mode, so the eval-mode cache is likely even closer to the labels.
  - C002's FR dev decays over training (≈0.50 → 0.35–0.45 by the last epoch) while C001's stays at 0.47–0.51. Both reach FR train UR 1.0.
- **Mechanism (H_memo):**
  - The FR teacher memorised its 336 train clips, so its soft labels on those clips are near one-hot: overconfident relative to how it does on new speakers, and carrying almost nothing the hard label doesn't. On FR clips, KD therefore adds no information, only extra pressure (T-scaled) to fit 8 speakers, which speeds up FR overfitting.
  - The EN teacher fits only about 89% of its train clips, so its soft labels differ from the labels (happy/neutral ambiguity) and act as information or regularisation. Hence EN gains and FR loses.
  - **Rivals:**
    - **H_err:** the FR teacher passes on confident *errors*, as the OOF teachers did for EN (B013).
    - **H_cal:** the FR teacher is worse calibrated on new speakers than the EN teacher.
- **Prediction:**
  - P1 (core, train-set soft labels):
    - The FR teacher agrees with its own train labels on ≥ 97% of clips (≤ 10 errors).
    - Its mean off-label mass at T=5 is clearly lower than the EN teacher's: ≥ 30% lower, with the clip-bootstrap CI of the difference excluding 0.
  - P2 (H_cal, expected *not* to separate the teachers): on S1F1 dev, both teachers are overconfident (mean confidence > accuracy), and FR's ECE is not above EN's beyond the noise.
  - Secondary (fidelity, P3): on EN dev clips, MTKD students agree with the EN teacher more than their FT twins do (C001→C002 Δ > 0 with P(gain>0) ≥ 0.9; B001→B002 Δ ≥ 0). On FR dev clips, MTKD's agreement gain with the FR teacher is ≤ the EN gain.
  - Macro-F1 gives the same keep/discard verdicts as UR for B001→B002 and C001→C002 (|ΔF1 − ΔUR| ≤ 1 pt).
- **Falsified if:**
  - The FR off-label mass is ≥ the EN teacher's: the FR soft labels are as informative as EN's.
  - Or the FR teacher is wrong on > 5% of its own train clips: then H_err is live.
  - Or MTKD raises agreement with the FR teacher on FR dev at least as much as with the EN teacher on EN dev: the FR teacher's behaviour *is* being transferred, so the harm is in what is transferred.
- **Detectable?:**
  - P1: yes. 3965 EN / 336 FR train clips, so one FR clip = 0.3 pt and clip-bootstrap CIs are narrow.
  - P3 on EN: yes for Δ ≳ 2 pt. 481 dev clips, 3 vs 3 seeds, paired bootstrap as in rigor.py.
  - P3 on FR: low power. 84 dev clips, so one clip = 1.2 pt and only Δ ≳ 7 pt is detectable. A null on FR is weak evidence.
  - P2: ECE on 84 FR clips is very noisy, so it is descriptive only.
  - The decision rests on P1, with P3-EN as support.
  - Cost: macro-F1 and P3 joins are CPU-only on saved JSONs. The teacher numbers come for free from D002's MTKD kernel: per-language train-set stats are computed from the cache that run builds anyway, and `--TEACHER_DEV_DIAG 1` adds one teacher pass over dev. No separate kernel.
  - Note: the existing logs have only *pooled* stats (all 4301 train clips, both languages): EN teacher acc 0.900, max-prob 0.961; FR teacher acc 0.399 (it is scored mostly on EN clips), max-prob 0.939. Per-language numbers are new.
- **Evidence: analogous** (general KD; no SER-specific study found):
  - Menon et al. 2021, *A statistical perspective on distillation*, ICML (https://arxiv.org/abs/2005.10419): a teacher helps by supplying good estimates of the true class probabilities (a bias–variance trade-off), which is why more accurate teachers don't always distil better.
    - Setting: theory, plus image and retrieval experiments. Similarity: medium.
    - Implication: measure the teacher's probability quality, not its accuracy.
  - Cho & Hariharan 2019, *On the Efficacy of Knowledge Distillation*, ICCV (https://arxiv.org/abs/1910.01348): larger teachers often don't make better teachers, and stopping the teacher's training early mitigates it.
    - Setting: CIFAR-10 and ImageNet ResNets, capacity mismatch. Similarity: medium. It parallels a teacher trained to fit 97% of a 336-clip set.
  - Stanton et al. 2021, *Does Knowledge Distillation Really Work?*, NeurIPS (https://arxiv.org/abs/2106.05945): defines top-1 agreement and predictive KL as fidelity metrics, with an independently trained student as the control. Students often fail to match teachers, and closer matching doesn't always generalise better.
    - Setting: CIFAR-100 ResNets. Similarity: medium. It supplies the P3 method.
- **Tried before:** partly.
  - Teachers-v1 max-prob was measured pooled over both languages (≈0.95, with ≈90% label agreement; "Why KD ≈ FT" above), and per language only for the OOF teachers (B013).
  - Never per language for teachers-v1, never on dev, and never student–teacher agreement. Next ideas (a) and (b) above are interventions; this experiment decides between them.
- **If P1 holds, the next step:** idea (a), KD from the EN teacher only. H_memo predicts FR returns to FT level while the EN gain stays. Idea (b), softening or early-stopping the FR teacher, comes second.
- **Outcome (2026-11-06, commit 614edc2; teacher stats from D002_MTKD3f, students from B001/B002/C001/C002 and D002; `kd_diag.py`):**
  - **P1 FAILED, so H_memo is rejected.**
    - On fold 1 (the teachers all B/C runs used), the FR teacher agrees with 96.4% of its train labels (12 errors; predicted ≥ 97% / ≤ 10), but its off-label mass at T=5 is **0.503 vs EN 0.523**, only 4% lower. The prediction was ≥ 30% lower.
    - In eval mode the EN teacher is just as fitted: 94.1% agreement, not the 89% seen in train mode.
    - At T=5 with 4 classes, both teachers put about half their KD target off the label. FR soft labels are not closer to the hard labels than EN's.
  - **The per-fold FR teachers differ a lot.**
    - Fold 2's FR teacher is *under*confident: mean conf 0.50 on its own train clips, off-label 0.705 (uniform would be 0.75), 36/336 errors, which trips the "> 5% errors" falsifier.
    - Fold 3's FR teacher is soft: conf 0.72, off-label 0.664.
    - The FR Δ was −8.3 on fold 2 and +5.2 on fold 3, so softness doesn't line up with harm. With 3 folds, nothing follows from this.
  - **P2 held: calibration does not single out FR.**
    - On fold-1 dev both teachers are overconfident (EN conf − acc +0.16, FR +0.13).
    - On folds 2–3 the FR teachers are underconfident (−0.42, −0.21).
    - "The FR teacher is overconfident" is false on 2 of 3 folds.
  - **P3 held (secondary).**
    - MTKD students agree *more* with the EN teacher on EN dev: MFCC +4.6 pt (P = 0.92), DistilHuBERT +1.6 (P = 0.79).
    - They agree *less* with the FR teacher on FR dev: MFCC −4.0, DistilHuBERT −1.6.
    - KD transfers EN-teacher behaviour to new speakers but not FR-teacher behaviour, although the FR soft labels carry as much off-label mass.
    - On the 3-fold D002 pair (1 seed each): EN +0.3, FR +1.2, both null.
  - **Macro-F1:**
    - It tracks UR on the D002 folds (|ΔF1 − ΔUR| ≤ 0.5 pt) and B001→B002 (0.09).
    - On C001→C002 it is off by 1.19 pt (prediction ≤ 1): F1 +0.35 vs UR −0.84, with EN F1 +3.9. The EN teacher reduces the MFCC student's false alarms.
    - No verdict differs.
  - **Learned:**
    - The FR harm is real in direction but **not** explained by memorised or overconfident FR soft labels.
    - What is consistent is that the student doesn't follow the FR teacher on new FR speakers. Possible reasons:
      - FR is 8% of the train clips, so its KD signal is small;
      - the student's FR behaviour is shaped by EN;
      - the FR teachers, trained on 8 speakers, encode speaker-specific cues that don't transfer.

    These are untested.
  - **Next:** idea (b) loses its motivation. Idea (a), EN-only KD, is still the cleanest test of "is the FR KD term harmful?". But the FR effect (−1.7 pt UR_fr ≈ −0.85 pt UR_lang_mean) is far below what D002's honest CI (±3.9) can detect, so a run would almost surely be inconclusive. The lever with effects of several points is still a stronger EN teacher.

### D002_folds – decide on 1 seed × 3 folds instead of 3 seeds × fold 1 (written 2026-11-06, before any code)
- **Change:** the phase-B decision protocol only; no model change.
  - Baseline and candidate each run seed 42 on S1F1, S2F2 and S3F3. These are 3 jobs per kernel, the same as 3 seeds today. Folds 2–3 use the cross-fold teachers (`mtkd4ser-teachers-f2/-f3`).
  - `rigor.py` pools the folds. The metric is the mean over folds of each fold's UR_lang_mean, and the bootstrap resamples clips within each (fold, language).
  - New `crossfold.py screen` builds such kernels from any recipe.
  - The first use re-runs the FT and MTKD baselines (B001/B002 recipes) this way.
- **Observed:**
  - Seed-to-seed spread of the phase-B students is small: B001 0.676/0.684/0.680 (sd 0.4 pt), B002 0.682/0.675/0.691 (0.8), B011 0.681/0.680/0.679 (0.1).
  - Even so, the 3v3 clip-bootstrap CI is wide: B002 vs B001 [−1.5, +2.1], half-width ≈ 1.8 pt.
  - The width therefore comes from the dev set: 481 EN clips from **one** speaker and 84 FR clips from two. Extra seeds re-measure the same 3 people.
  - The cross-fold check showed how speaker-dependent effects are. Per-fold MTKD − FT on test ranged from −8.9 to +4.3 pt, and FR dev→test gaps reached 0.3.
  - With a ±1.8 pt CI, the loop could only keep gains of ≳ 2 pt. 1 keep in ~20 ideas; both phases ended on the 6-discard rule.
- **Mechanism:** the decision CI is dominated by dev-clip sampling, not seed noise. At the same GPU cost, three folds give about 3× the dev clips (≈ 1600 EN + 252 FR) and 9 dev speakers instead of 3. That should shrink the CI by ≈ √3, and speaker-specific wins average out instead of being kept.
- **Prediction:**
  - Pooled 3-fold MTKD-vs-FT CI half-width of **1.0–1.3 pt** (vs 1.8).
  - Secondary: the spread of the per-fold Δs is larger than the 0.4–0.8 pt seed sd, i.e. speakers, not seeds, are the bigger noise source.
- **Falsified if:** the pooled half-width is ≥ 1.5 pt. That would mean the extra folds bring as much fold-to-fold disagreement as they remove sampling noise. In that case, keep the old protocol.
- **Detectable?:** yes. The half-width is computed directly (2000 resamples, Monte-Carlo error < 0.05 pt), and 1.8 vs ≤ 1.3 is a clear gap.
  - Caveat: the bootstrap covers clip sampling within the chosen folds, not the choice of folds itself.
- **Cost:** FT kernel 3 × 15 min + overhead ≈ 55 GPU-min. MTKD kernel ≈ 75 GPU-min, since each fold builds its own teacher cache (~6 min).
  - Future MTKD candidates cost ≈ +12 GPU-min vs today for the same reason. FT candidates cost the same.
  - D003 may cut both by about a third.
- **Evidence: analogous.**
  - Bouthillier et al. 2021, *Accounting for Variance in Machine Learning Benchmarks*, MLSys (https://arxiv.org/abs/2103.03098). Data sampling, initialisation and hyperparameters all add variance to benchmark comparisons. Varying more of these sources (e.g. the data split, not just the seed) brings an imperfect estimator closer to the ideal one at far lower compute.
  - Setting: 5 deep-learning tasks, not SER. Similarity: medium.
- **Tried before:** no. The 5-fold check (crossfold_report.txt) was a one-off test report with test enabled, not a dev decision protocol.
- **Revision before any run (2026-11-06, after D004's offline outcome):**
  - **The yardstick above was wrong.** A clip-only CI ignores seed noise (D004: it adds +0.8–1.4 pt of half-width) and the speaker-to-speaker spread of the gain. That spread is exactly what fold-1 decisions miss.
  - Measured offline on the existing cross-fold runs (seed 42, best-epoch dev, MTKD − FT per fold): +0.9, −4.6, +2.6, −0.4, +1.8, so the **sd over folds is 2.8 pt** (EN 3.2, FR 5.9). The fold-1 seed-pair gains were +0.6, −0.8, +1.1 (**sd ≈ 1.0**). **The secondary prediction held:** speakers move the gain about 3× more than seeds do.
  - Random-effects reading: per-fold gain variance 2.8² ≈ speaker effect² + seed² (≈1.0²) + clips² (≈0.9–1.0²), so the speaker effect sd is σ_f ≈ 2.4 pt. The standard error of "the gain on new speakers" is then:
    - 3 seeds × fold 1: √(σ_f² + seed²/3 + clips²) ≈ **2.6 pt**, although its reported CI implies ≈ 1.3;
    - 1 seed × 3 folds: √(2.8²/3) ≈ **1.6 pt** at the same cost;
    - 5 folds: ≈ 1.25.
  - **New primary claim:** at equal cost, 3 folds cut the standard error of the speaker-generalising gain by about 40%, and the old protocol was about 2× overconfident about it.
  - Consequence: honest CIs get *wider* than the old reported ones (about ±3 pt with 3 folds). The loop can then only confirm gains that are about 3 pt or larger, or that hold consistently across folds. This is a property of the data (12 FR speakers, 1 EN dev speaker per fold), not a fixable budget problem.
  - `rigor.py` now resamples folds as level 1, so the CI is about new speakers (`--fixed-folds` conditions on the chosen ones).
  - **Prediction for the new runs** (FT and MTKD × S1–S3, seed 42):
    - Per-fold dev gains scatter with sd 1.5–4 pt.
    - The all-level rigor CI half-width is 2.5–4.5 pt and contains 0, consistent with the cross-fold Δ ≈ 0.
  - **Falsified if:** the per-fold sd is < 1.5 pt, i.e. folds agree as well as seeds do, in which case the old protocol was fine. Or if the CI excludes 0.
  - The runs are still needed:
    - They are the 3-fold baselines for future candidates.
    - They carry D001 (teacher stats on 3 folds instead of 1, and the student–teacher agreement P3 on folds 2–3).
    - They test D003.
  - Proposed loop rule (program.md): screen = 3 folds × 1 seed; confirm = add folds 4–5 and require a 5-fold rigor KEEP.
- **Outcome (2026-11-06, D002_FT3f vs D002_MTKD3f, seed 42, commit 614edc2, 86 GPU-min):**
  - **The revised prediction HELD.**
    - Per-fold dev gains: S1F1 −1.0, S2F2 −4.2, S3F3 +2.7, so **sd 3.4** (predicted 1.5–4).
    - All-level rigor: −0.82 pt, CI [−4.64, +3.06], so **half-width 3.85** (predicted 2.5–4.5), and it contains 0. P(gain>0) = 0.32, DISCARD.
    - With `--fixed-folds` the half-width is 2.15, vs 2.62 for 3 seeds × fold 1 with seeds resampled. Even about the chosen speakers, folds give a tighter CI at equal cost.
  - **The structure is clear:**
    - EN Δ is +0.2 / 0.0 / +0.1 (sd 0.1): MTKD = FT on EN, on every fold.
    - FR Δ is −2.1 / −8.3 / +5.2 (sd 6.8). All the fold-to-fold variation is FR: 84 clips, 2 speakers per fold.
  - Absolute levels, FT 3-fold mean: 0.689 (S1F1 0.678, close to B001 s42 0.676).
  - **Seed-43 replicate (`runs/D002s43`, 6 jobs in one kernel, 2 at a time, commit ad57b77):**
    - Per fold (seed 42 → 43, UR_lang_mean):

      | | S1F1 | S2F2 | S3F3 |
      | :-- | :-- | :-- | :-- |
      | FT | 0.678 → 0.675 | 0.694 → 0.667 | 0.695 → **0.766** |
      | MTKD | 0.668 → 0.672 | 0.652 → 0.632 | 0.722 → 0.750 |

    - 2 seeds × 3 folds rigor: MTKD **−1.30 pt, CI [−4.66, +2.23]**, P = 0.22.
    - **MTKD hurts on S2F2 with both seeds:** −4.2 / −3.5 pt, from FR −8.3 / −6.2. S2F2's FR teacher is the underconfident one in D001: train conf 0.50, off-label 0.705 (uniform = 0.75), 36/336 errors. **A reproducible harm tied to one specific teacher.** This is n = 1 teacher, so it is an observation for a new hypothesis, not a finding.
    - **Seed noise depends on the fold:** FT S3F3 moves 7.1 pt between seeds (FR 0.771 vs 0.865). The "seed ≈ 1 pt" estimate came from fold 1 only. On the 84-clip FR dev, seeds alone can move UR_lang_mean by several points.
  - **New baselines for phase B decisions:** `runs/D002_FT3f`, `runs/D002_MTKD3f`, plus seed 43 in `runs/D002s43`. They ran in parallel (D003), which is about 10% fewer epochs than sequential, so compare candidates run the same way.

### D003_2gpu – run two jobs at once if the Kaggle kernel has two T4s (written 2026-11-06)
- **Change:** the generated kernel lists its GPUs (`nvidia-smi -L`, printed to the log). With ≥ 2, it runs the jobs two at a time, one per GPU (`CUDA_VISIBLE_DEVICES`). Otherwise it runs them one after another, as now.
  - Teacher-cache files are written atomically (temp file + rename), so two jobs on the same fold can't corrupt a shared cache. The file format and key are unchanged.
- **Observed:** kernels request `machine_shape NvidiaTeslaT4`, which Kaggle offers as "T4 ×2", but the code only ever uses `cuda:0`. 3-job kernels take 52–60 min wall time.
- **Mechanism:** if quota is charged per session wall time, a second idle GPU is free compute. Two parallel jobs then cost half the GPU-min per job.
- **Prediction:**
  - (1) The log lists 2 × Tesla T4.
  - (2) A 3-job kernel finishes in 2 rounds instead of 3, about ⅓ less wall time and quota.
  - (3) Secondary, the key one for a time-budget protocol: per-epoch training time of a parallel job is within +10% of sequential (DistilHuBERT ≈ 82 s/epoch in B002). The budget then still buys the same amount of training.
- **Falsified if:**
  - Only 1 GPU is listed: nothing changes, because the kernel falls back to sequential.
  - Or epochs are > 10% slower: CPU contention on the 4 vCPUs. Parallel runs would then get less training per budget and not be comparable to sequential ones, so turn it off.
  - Or Kaggle's quota page charges more than wall time: the user checks it.
- **Detectable?:** per-epoch seconds are logged every epoch, and historical spread is about ±6% (EN 200–225 s). So +10% shows up across ~30 epochs.
- **Evidence: exploratory.**
  - Kaggle's docs don't state how T4 ×2 sessions are charged.
  - Community reports say P100 and T4 ×2 share one ~30 h pool, charged by session duration. These are unverified aggregator pages.
  - The change is self-checking and falls back safely.
- **Tried before:** no.

### D004_hierboot – rigor.py resamples seeds as well as clips (written 2026-11-06)
- **Change:** `rigor.py` adds a hierarchical bootstrap level. Within each fold, every resample draws that side's seeds with replacement, then clips within (fold, language). With one fold and seed resampling off, it reproduces the old numbers exactly.
- **Observed:** the current bootstrap averages seeds and then resamples clips only. A side's seed-to-seed spread therefore never enters the CI.
  - That is harmless for the phase-B students (sd 0.1–0.9 pt) but not for the EN teacher (sd 1.5 pt) or the MFCC student (C001 sd 1.7 pt).
  - With about 20 decisions so far, an over-narrow CI also raises the chance of a false keep.
- **Mechanism:** resampling at each level of a nested design (seed, then clip) keeps the error rate at its nominal level, where ignoring a level makes the CI too narrow.
- **Prediction (offline, CPU only, on saved JSONs):**
  - B002 vs B001 and B010 vs B002: CI half-width grows by ≤ 0.5 pt.
  - C002 vs C001: it grows more (> 0.5 pt).
  - No past verdict flips: every discard stays discarded, and A004 (WavLM FR, the only keep) stays KEEP with P(gain>0) ≥ 0.95.
- **Falsified if:** a past verdict flips, or the widening for the student comparisons is > 0.5 pt (seed noise would then matter more than estimated).
- **Detectable?:** yes. It is deterministic given the RNG seed, with 2000 resamples.
- **Evidence: analogous.**
  - Saravanan, Berman & Sober 2020, *Application of the hierarchical bootstrap to multi-level data in neuroscience*, NBDT (https://arxiv.org/abs/2007.07797). Resampling sequentially over the levels of a hierarchy keeps the Type-I error within bounds and retains more power than summarising methods.
  - Setting: neuroscience multi-level data. Similarity: medium (the same statistical structure).
- **Tried before:** no.
- **Outcome (2026-11-06, D002 kernels):**
  - **(1) HELD:** both kernels list 2 × Tesla T4 and ran 2 jobs at a time.
  - **(2) HELD:** FT 3-job kernel 37.6 min wall vs 52.0 for B001's 3 sequential jobs (−28%). The MTKD kernel took 48.7 min while building 3 per-fold teacher caches plus the dev pass.
  - **(3) BORDERLINE:**
    - Parallel jobs ran 90 s/epoch vs 82 s for the job running alone in the same kernel: **+9.8%**, right at the 10% falsification line. Parallel jobs got 10 epochs instead of 11.
    - Keep D003 on, but only compare runs made the same way (both parallel or both sequential). rigor now warns when training speed differs by > 10%.
    - Whichever job has the GPU to itself for part of the time (FT: F2 at 82 s/epoch; MTKD: F1) gets ~10% more training. It depends on which job finishes first, so it can differ between kernels and adds a little noise to 3-fold comparisons.
  - Quota per wall-minute is unverified on Kaggle's side (check the account page). `quota.tsv` logs wall time.

- **Outcome (2026-11-06, offline on the saved JSONs, 2000 resamples, seed 0):**
  - **Exact reproduction held:** with `--no-seed-resample` the new rigor prints the old numbers to the digit for all 7 past comparisons.
  - **Verdicts held:**
    - all 6 discards stay DISCARD;
    - A004 (WavLM FR) stays KEEP: CI [+0.02, +17.74], P = 0.975 (was [+0.97, +17.11], P = 0.985).
  - **The widening prediction FAILED.** The student comparisons widen by **+0.84 to +1.35 pt**, not ≤ 0.5:
    - B002 vs B001: 1.79 → 2.62;
    - B010 vs B002: 2.35 → 3.35;
    - B010 vs B011: 2.24 → 3.58;
    - B013 vs B010: 2.58 → 3.42;
    - B011 vs B001: 2.40 → 3.32.
  - C002 vs C001 widens +1.55 (3.64 → 5.19), more than the students, as predicted.
  - **Learned:**
    - Seed noise per run is about 1 pt, not the 0.4–0.8 pt the 3-seed sds suggested; 3-value sds are themselves very noisy.
    - Every past 3v3 decision had a CI about 40–60% too narrow. None would have flipped, but the B010 "most promising lead" (P = 0.82 → 0.72) was weaker than recorded.
    - This also undercuts D002's premise that seeds are cheap noise; see the D002 revision.

### D005_budgets – shorter time budgets where models peak early (written 2026-11-06; deferred)
- **Change:** FR teacher `--TIME_BUDGET_MIN` 10 → 5; MFCC student 15 → 7.
- **Observed:**
  - The FR teacher runs 53–78 epochs, with train UR 1.000, its best epoch at 5–39, and dev dropping 10–20 pt after the peak.
  - MFCC runs 62–64 epochs, with train UR 1.0 and its best epoch at 15–35.
  - Caveat: WavLM FR's best epochs (20–34 of 57) lie beyond 5 min of the *old* schedule. A shorter budget compresses the whole LR schedule, so the best epoch should move earlier, but that is untested.
- **Prediction:**
  - FR teacher 3-seed dev mean within noise of A004 (0.847). Only a loss of ≥ ~8 pt is detectable with 84 clips.
  - MFCC FT 3-seed mean within ±2 pt of C001 (0.547).
  - Savings: about 5 / 8 GPU-min per job.
- **Falsified if:** rigor shows a significant loss for either.
- **Evidence:** our own curves only; no paper searched, since this is a compute setting, not a modelling claim.
- **Status: deferred.** Phases A and C are closed and no FR-teacher or MFCC run is planned. Apply it, with its 3-seed check, the next time either reopens: a stronger EN teacher would reopen phase A, and MFCC idea (c) would reopen C.

### A009_wavlmLargeEN – a stronger EN teacher: WavLM Large (written 2026-11-06, before any run; reopens phase A)
- **Change:** EN teacher backbone `facebook/wav2vec2-base` (95M) → `microsoft/wavlm-large` (317M). To fit a T4 and get a comparable number of epochs, two settings change with it: BATCH 8 → 2 with ACCUM 4 (same effective batch) and TIME_BUDGET 30 → 90 min. Everything else follows recipe_A EN (LR 3e-5, warmup 0.1, MAX_DURATION 20).
- **Observed:**
  - The EN teacher is the ceiling. Test UR is 0.691 (5-fold) vs the FT student's EN 0.615, and the student gains nothing on EN dev over 3 folds (D002: EN Δ +0.1).
  - P3 (D001): students *do* follow the EN teacher (agreement +1.6 / +4.6 pt), so a better EN teacher has a channel to the student.
  - Phase A tried 6 base-size EN tweaks and kept none.
  - D002 (re-cut by language): on EN alone, 3 folds give a CI half-width of **±1.5 pt**. EN effects are measurable; it is FR that is noisy (±7.3).
- **Mechanism:** a larger model pretrained on 94k h of more varied audio (podcasts, YouTube, parliament speech, not just audiobooks) should encode the paralinguistic cues of IEMOCAP's conversational speech better, giving more accurate EN soft labels on new speakers.
- **Prediction:**
  - **Stage 1 (teacher, fold 1, EN dev, 481 clips, 1 speaker):** dev UR **+3 to +7 pt** over the base recipe's 3-seed mean (A001 0.780, seed sd 1.5).
    - Secondary: the curve peaks within the budget (best epoch < last), and train UR stays below 0.98. Large models overfit no less, so this checks the budget is not the limit.
  - **Stage 2 (only if stage 1 confirms ≥ +4 pt):** lock WavLM-Large EN teachers on folds 1–3 and rerun the MTKD 3-fold screen.
    - Student **UR_en +1 to +2 pt** vs D002_MTKD3f, from the teacher-gap-recovered fraction (≈0–22%) times a larger gap.
    - Secondary: agreement with the EN teacher rises further.
- **Falsified if:**
  - Stage 1: the 3-seed rigor CI includes 0, or the gain is < +2 pt.
  - Inconclusive rather than falsified: best epoch = last epoch with dev still rising (budget-bound), or OOM. Rerun once at batch 1 × accum 8.
  - Stage 2: UR_en Δ ≤ 0 with the CI excluding +2.
- **Detectable?:**
  - Stage 1: yes, for ≥ +3 pt. Screen 1 seed against the 3-seed mean (threshold +3 pt, 2 sd), then confirm with 2 more seeds and rigor, whose seed-resampled CI is about ±3.
  - Stage 2: borderline. The predicted +1–2 pt vs ±1.5 means a null there is weak evidence.
- **Evidence: analogous, with one contradicting result of our own.**
  - Chen et al. 2022, *WavLM*, IEEE JSTSP (https://arxiv.org/abs/2110.13900), Table I, SUPERB ER (IEMOCAP 4 classes, 5-fold, **frozen** upstream + weighted layer sum):

    | Model | ER |
    | :-- | --: |
    | wav2vec2 Base | 63.43 |
    | HuBERT Base | 64.92 |
    | WavLM Base+ | 68.65 |
    | wav2vec2 Large | 65.64 |
    | HuBERT Large | 67.62 |
    | **WavLM Large** | **70.62** |

    Pretraining: Libri-Light 60k + GigaSpeech 10k + VoxPopuli 24k h. **No IEMOCAP**, so there is no leakage.
    - Setting: frozen model, accuracy (not UR), the same corpus and protocol family. Similarity: medium-high.
  - Wang et al. 2021, *A Fine-tuned Wav2vec 2.0/HuBERT Benchmark for SER, SV and SLU* (https://arxiv.org/abs/2111.02735): full fine-tuning reaches 73.0% WA speaker-independent on IEMOCAP. The abstract doesn't say whether this is a large or base model, so it only supports that fine-tuning beats frozen. Similarity: medium.
  - **Contradiction:** A003 (our own, fine-tuned, 30 min) found WavLM-base-plus **−4.6 pt** on EN vs wav2vec2-base, although SUPERB ranks it +5.2 above. It peaked at epoch 5 and then fell. So the SUPERB ranking does not carry over directly to our fine-tuning under a time budget. Stage 1 is exactly the test of whether scale overcomes that.
- **Tried before:** partly. A003 tried WavLM *base+* (EN discard). XLS-R-300m was listed but never run ("too slow for 30 min"). No large EN model was run.
- **Cost:**
  - Stage 1 screen: ≈ 100 GPU-min.
  - Confirm with 2 seeds in parallel: ≈ 100.
  - Stage 2: 3 locked teachers (2 GPUs, ≈ 200) + MTKD screen (≈ 55).
  - Total ≈ 7–8 GPU-h of the ~30 h/week; about 3.3 h used this week.

- **Outcome (2026-11-06, commit 28f492f, 199 GPU-min): stage 1 FAILED → DISCARD, stage 2 cancelled.**
  - Seeds 42/43/44: 0.760 / 0.745 / 0.753 = **0.753** vs A001 0.780. rigor (seeds resampled): **−2.69 pt, CI [−6.08, +0.77], P(gain>0) = 0.06**. The prediction was +3 to +7.
  - Not budget-bound: best epochs 5/6/3 of 11, at 491 s/epoch and 12.9 GB peak (no OOM).
  - All seeds peak early and then flatten or decline while train UR stays ≤ 0.89. Seed 42 falls from 0.760 to 0.64–0.65.
  - Seed-42 confusion: neutral → happiness 37/135, sadness → happiness 23/113, so happiness is over-predicted.
  - D003 note: parallel s43/s44 ran at the same 491 s/epoch as s42 alone. A GPU-bound model loses nothing to sharing a kernel, unlike DistilHuBERT (+10%).
  - **Learned:** this is the second WavLM result (after A003 base+) where the SUPERB frozen-model ranking does not carry over to full fine-tuning under our recipe. The early peak with only moderate train fit points at the fine-tuning recipe, not at capacity. See A010.

### A010_wavlmLargeLR – WavLM Large EN teacher with LR 1e-5 (written 2026-11-06, before the run)
- **Change:** A009's recipe with LEARNING_RATE 3e-5 → **1e-5**. Nothing else changes.
- **Observed:** in A009, all 3 seeds peak at epochs 3–6 of 11 and then degrade (s42: 0.760 → 0.65) with train UR only 0.87–0.89. That is the signature of features being damaged early rather than of memorisation. The LR at the peak is still ≈1.8e-5 (with linear decay).
- **Mechanism:** with a randomly initialised head, large updates to a 317M pretrained encoder distort features that generalise to new speakers. A smaller LR keeps more of them while the head catches up.
- **Prediction:**
  - Dev UR 3-seed mean **0.775–0.81**, i.e. −0.5 to +3 vs A001, and **+2 to +6 vs A009**.
  - Secondary: the best epoch moves later (≥ 7 of 11), and the last-epoch dev stays within 2 pt of the best (no decline).
- **Falsified if:** the mean ≤ 0.760 (no better than A009), or the curves still peak early and decline.
- **Detectable?:** vs A009, a +2–6 pt effect against a seed-resampled 3v3 CI of about ±3.4 (A009 vs A001) is detectable at the upper half only. Beating A001 by ≥ 3 (the bar for stage 2) would be detectable.
- **Evidence: analogous.** Kumar et al. 2022, *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution*, ICLR (https://arxiv.org/abs/2202.10054).
  - With strong pretrained features and a large shift, full fine-tuning with a fresh head distorts the features: across 10 shift datasets it scores about 7% lower OOD than linear probing. Linear probing first, then fine-tuning (LP-FT), fixes most of it.
  - Setting: vision and NLP shift benchmarks. Ours is speaker shift. Similarity: medium.
  - A lower LR is a weaker version of the same remedy. LP-FT itself needs a code flag and is the next step if the lower LR helps only partly.
- **Tried before:** A005 *raised* the base EN LR (6e-5, discard). No lower LR was tried, and none on a large model.
- **Cost:** 3 × ~100 GPU-min. s42 + s43 run in parallel on lane 2; s44 goes on lane 1 after D002s43.

- **Outcome (2026-11-06, commit 550ca56, 200 GPU-min): FAILED → DISCARD.**
  - Seeds 42/43/44: 0.712 / 0.689 / 0.692 = **0.698**.
    - vs A001: **−8.20 pt, CI [−12.49, −4.01]**.
    - vs A009: **−5.51 pt, CI [−9.04, −1.83]**. Lower LR is significantly *worse*.
  - **The secondary signal held:** best epochs moved to 9 / 9 / 11 (of 10–11), and dev no longer declines. But train UR ends at only **0.73–0.75**: at 1e-5 the model is **undertrained in 90 min**, i.e. budget-bound.
  - **Learned:**
    - 3e-5 peaks at about 0.75 and then degrades; 1e-5 is still climbing at 0.70. The best LR in between would likely land around 0.76, below wav2vec2-base's 0.78. **The WavLM-Large-teacher line is closed for T4-sized budgets** (A009, A010).
    - The SUPERB (frozen) ranking does not survive our fine-tuning setup for either WavLM size.
    - What might still work is LP-FT (train the head first) or layer-wise LR decay. Either needs code, and with a 90-min budget per run it is no longer cheap.
  - D003 note: the parallel s42/s43 ran at 540 s/epoch vs 491 for s44 alone (+10%). In A009 the parallel jobs showed no slowdown, so contention varies between Kaggle machines.
  - Infra note: a DNS blip made the lane watcher read `status` → "…Error…" as finished, so it tried to fetch and submit B014 while offline. Nothing was lost, and B014 was submitted by hand. Watchers must match `KernelWorkerStatus.(COMPLETE|ERROR|CANCEL)`, not the bare word "error".

### B014_kdEN – KD from the EN teacher only; FR clips get plain CE (written 2026-11-06, before the code)
- **Change:** new flag `--KD_TEACHERS en`. Teachers not listed get router weight 0. A clip left with no teacher gets the FT loss, CE with weight 1 (per sample: (1 − λ·Σw)·CE + λ·KD). EN clips are unchanged from MTKD, and FR clips are trained exactly as in FT. Protocol D002: 3 folds × seeds 42/43, compared with D002_MTKD3f + D002s43 (MTKD) and D002_FT3f + D002s43 (FT).
- **Observed:**
  - MTKD hurts S2F2 with both seeds (−4.2 / −3.5 pt UR_lang_mean), all from FR (−8.3 / −6.2).
  - S2F2's FR teacher is the near-uniform, underconfident one (train conf 0.50, off-label 0.705 of a possible 0.75, 11% train errors; D001).
  - EN Δ(MTKD − FT) ≈ 0 on every fold, so whatever MTKD loses comes through the FR KD term.
- **Mechanism:** on S2F2 the FR KD target is close to uniform, so the KD term pulls the student's FR outputs toward "unsure" and fights the CE term on 8% of the batches. Removing it restores the FT signal for FR. On EN nothing changes.
- **Prediction:**
  - **S2F2:** UR_lang_mean back to the FT level, i.e. +3 to +4 pt vs MTKD (FR +6 to +8), with both seeds.
  - S1F1 / S3F3: within ±2 pt of MTKD. S3F3 may lose some, since its FR KD looked helpful with seed 42 (+5.2).
  - **Overall:** ≈ FT (Δ vs FT within ±1), +1 to +2 vs MTKD.
  - Secondary: EN agreement with the EN teacher stays at the MTKD level.
- **Falsified if:** S2F2 stays ≥ 3 pt below FT with both seeds, i.e. the harm doesn't come from the FR KD term.
- **Detectable?:**
  - S2F2 alone: the MTKD−FT gap was −4.2 / −3.5 with only 0.7 pt between seeds, so a ~4 pt recovery is visible with fixed-fold rigor on S2F2.
  - The overall +1–2 pt vs MTKD is **not** detectable (3-fold, 2-seed all-level CI ≈ ±3.4). The claim here is about S2F2 and the mechanism, not a keep.
- **Evidence: analogous.** Zhang, Chen & Wang 2022, *Confidence-Aware Multi-Teacher Knowledge Distillation* (CA-MKD, https://arxiv.org/abs/2201.00007).
  - Label-free multi-teacher weighting can mislead the student when some teachers predict poorly. Weighting each teacher per sample by the cross-entropy of its prediction against the ground truth fixes this and beats prior multi-teacher KD.
  - Setting: image classification, several architectures. Similarity: medium.
  - Dropping a teacher is the hard version of their soft weighting. If this holds, CA-MKD-style weighting is the next step.
- **Tried before:** listed as idea (a) after C002 and in D001 but never run. The confidence router (B006) weighted teachers by their own confidence, not by agreement with the label, and was near-uniform.
- **Cost:** 6 jobs in one kernel, ≈ 70 GPU-min.
- **Extension B014b (written before it runs): folds 4–5, seed 42, FT + MTKD + KD-EN (6 jobs).**
  - This gives 5 folds for all three arms and 5 FR teachers for the teacher-quality question. MTKD jobs record `teacher_diag`.
  - **Prediction (H_weakFR):** across the 5 folds, the FR teacher's own-train confidence (`teacher_diag.train.fr.fr.conf`) is positively related to MTKD's FR Δ vs FT. Folds with an underconfident FR teacher (conf < 0.8) show FR Δ < 0, and KD-EN removes it. Folds with a confident FR teacher show no consistent FR Δ.
  - **Falsified if:** a confident FR teacher (conf ≥ 0.9) also shows FR Δ ≤ −5 pt, or KD-EN doesn't recover the folds that were hurt.
  - With 5 points this is descriptive (rank order), not a test.
- **Outcome B014 (2026-11-06): partly held. Harm on S2F2 comes mostly from the FR KD term, but it doesn't fully recover.**
  - S2F2 KD-EN vs MTKD: +2.85 / +2.54 pt by seed (mean +2.70; predicted +3 to +4). FR 0.760 / 0.688 vs MTKD 0.698 / 0.656 (+4.7; predicted +6 to +8).
  - Falsifier not triggered: S2F2 KD-EN − FT = −1.3 / −0.9 (not ≥ 3 pt below FT).
  - S1F1 +1.06, S3F3 −0.37 vs MTKD (within ±2, as predicted).
  - Overall 3 folds × 2 seeds: vs MTKD +1.13, CI [−1.61, +3.88] (fixed folds [−1.09, +3.50]); vs FT −0.17, CI [−3.15, +2.72]. As predicted: ≈ FT, not significant.
  - Secondary (EN agreement) not measured: B014 ran without `--TEACHER_DEV_DIAG`.
- **Outcome B014b (folds 4–5, seed 42): H_weakFR partly held. Confidence is not the variable, label agreement is (post hoc).**

  | Fold | FR teacher train conf | agree | off-label | FR Δ MTKD−FT | FR Δ KD-EN−MTKD |
  | :-- | --: | --: | --: | --: | --: |
  | 1 | 0.986 | 0.964 | 0.503 | −1.0 | +1.0 |
  | 2 | 0.503 | 0.893 | 0.705 | **−7.3** | +4.7 |
  | 3 | 0.721 | 0.985 | 0.664 | +2.6 | +0.5 |
  | 4 | 0.974 | 0.982 | 0.534 | −1.0 | −3.1 |
  | 5 | 0.993 | 1.000 | 0.471 | 0.0 | −4.2 |

  - Folds 1–3: 2 seeds; folds 4–5: 1 seed.
  - Falsifier not triggered: no confident FR teacher has FR Δ ≤ −5. KD-EN recovers the one hurt fold, but only partly.
  - The prediction "conf < 0.8 ⇒ FR Δ < 0" **fails on S3F3**. Its teacher is as soft (conf 0.72) but right on 98.5% of its train clips, and MTKD's FR Δ there is +2.6. Only S2F2's teacher is soft **and** wrong (11% of train clips), and only S2F2 is hurt. That points at H_err (D001) rather than uniformity. Post hoc, one hurt fold: this is a hypothesis for B015, not a finding.
  - On folds 4–5 (accurate teachers), dropping FR KD costs −2.05 / −1.90 pt UR_lang_mean (FR −3.1 / −4.2). The CI [−3.75, −0.20] has one seed per side, so it is clip-only and too narrow (D004). FT's FR seed swing on S3F3 was 9.4 pt.
  - **5 folds (8 runs per arm):**
    - MTKD vs FT −0.66, CI [−3.11, +1.54];
    - KD-EN vs FT −0.77, CI [−2.66, +1.32];
    - KD-EN vs MTKD −0.11, CI [−2.17, +2.09].
  - **Learned:** MTKD = FT on 5 folds. The FR KD term looks slightly helpful with an accurate FR teacher and harmful with one that is wrong on its own train clips. Dropping it trades one for the other, so it nets ≈ 0. Next: keep FR KD where the teacher is right (B015).

### B015_gate – KD only where the teacher's top-1 matches the label (written 2026-11-06, before the code)
- **Change:** new flag `--KD_GATE label`. A (clip, teacher) pair whose teacher top-1 ≠ the clip's label gets KD weight 0, and the clip gets (1 − λ·Σ w·gate)·CE + λ·KD (same objective as `--KD_TEACHERS`, with a (B,K) mask). Everything else is recipe B.
  - With language routing, only the routed teacher matters. The gate removes KD on 3.6% / 10.7% / 1.5% / 1.8% / 0% of FR train clips on folds 1–5 (1 − agree), and on 100 − EN agree % of EN clips.
- **Observed:** B014/B014b above.
  - Harm only on the fold whose FR teacher is wrong on 11% of its train clips (S2F2).
  - Dropping FR KD everywhere recovers S2F2 partly (+4.7 FR) but costs 3–4 pt FR on the accurate-teacher folds 4–5 (1 seed).
- **Mechanism (H_err):** a wrong teacher top-1 gives a KD target that puts most of its mass off the label. With λ = 0.25 at T = 5 this pulls the student toward the teacher's error on that clip. Gating removes exactly those targets and keeps the dark knowledge on the clips where the teacher is right.
- **Prediction:**
  - **S2F2:** ≥ KD-EN level, i.e. ≥ +2.5 pt vs MTKD with both seeds (FR ≥ +4).
  - **Folds 4–5:** within ±1 of MTKD (the gate barely changes anything there), so ≥ +1.5 vs KD-EN.
  - Overall 5-fold: ≥ MTKD and ≥ KD-EN by ~+0.5 to +1.5. Not detectable (CI ±2.1); the decisive part is the S2F2 + folds-4–5 pattern.
  - **Competing hypothesis (H_uniform):** if the near-uniform targets on S2F2 (conf 0.50 even on correct clips) are the problem, the gate leaves S2F2 at the MTKD level.
- **Falsified if:** S2F2 gains ≤ +1 pt vs MTKD with both seeds. That would mean the errors aren't what hurts, supporting H_uniform.
- **Detectable?:**
  - S2F2: the MTKD seed difference is 2.0 pt and KD-EN's 2.3. A +2.5 recovery with both seeds was visible in B014; a null (≤ +1) is distinguishable from it.
  - Overall: not detectable. Seeds 42 + 43 on all 5 folds are needed for a 2 × 5 comparison. Lane 2 adds seed 43 on folds 4–5 for FT / MTKD / KD-EN, so every arm has 2 seeds × 5 folds.
- **Evidence: analogous.**
  - Wen, Lai & Qian 2019, *Preparing Lessons: Improve Knowledge Distillation with Better Supervision* (https://arxiv.org/abs/1911.07471). Teacher outputs are imperfect; their Knowledge/Logits Adjustment rectifies incorrect teacher predictions using the ground-truth label and improves KD.
    - Setting: CIFAR-100, CINIC-10, Tiny ImageNet. Similarity: medium.
    - Our gate is the cruder version: drop rather than repair.
  - CA-MKD (Zhang et al. 2022, https://arxiv.org/abs/2201.00007) weights teachers per sample by their CE against the label. Gating is its hard 0/1 limit.
- **Tried before:** no. The confidence router (B006) used teacher confidence without labels. OOF teachers (B013) made teachers *more* wrong on train.
- **Cost:**
  - Lane 1: 8 jobs (gate F1–F5 s42 + F1–F3 s43), ≈ 95 GPU-min.
  - Lane 2: 8 jobs (FT / MTKD / KD-EN / gate on F4–F5 s43), ≈ 95 GPU-min.
- **Outcome B015 (2026-11-06): prediction FAILED. Gating the wrong teacher answers does nothing; H_err not supported.**
  - S2F2 gate vs MTKD: +1.19 / −0.42 by seed (mean +0.38; predicted ≥ +2.5 with both seeds). The strict falsifier ("≤ +1 with both seeds") is missed by seed 42's +1.19, but the mean is at the MTKD level. KD-EN on S2F2 was +2.70.
  - Folds 4–5 vs MTKD: −0.38 / +0.07 (within ±1, as predicted).
  - **All arms, 5 folds × 2 seeds (10 runs each):**

    | Arm vs FT | Gain | 95% CI |
    | :-- | --: | :-- |
    | MTKD | −0.54 | [−3.02, +1.93] |
    | KD-EN | −0.60 | [−2.55, +1.53] |
    | gate | −0.61 | [−2.91, +1.64] |

    Gate vs MTKD −0.07, CI [−1.58, +1.45]. Per fold, MTKD vs FT: S1 −0.62, S2 −3.81, S3 +0.52, S4 +0.93, S5 +0.28.
  - Seed 43 confirms folds 4–5: dropping an accurate FR teacher costs −1.74 / −1.93 pt vs MTKD (both seeds same sign).
  - **Learned:** on S2F2 the harm comes from the 89% of clips where the teacher is right but near-uniform (conf 0.50), not from its 11% errors. That favours H_uniform.
  - Why is that teacher near-uniform? Its dev UR jumps to 0.95 at epoch 5 of 54, so dev selection on the 2-speaker CaFE dev kept a checkpoint taken just after the uniform phase. Train UR reached 1.0 later.
  - Fold 3's teacher was also selected early (epoch 7, conf 0.72); folds 1/4/5 at epochs 20/14/22 (conf ≥ 0.97).

### B016_lastFR – fully trained FR teacher (last epoch) instead of the dev-selected early one on folds 2–3 (written 2026-11-06, before the run)
- **Change:** on S2F2 and S3F3 only, `--TEACHER_FR_CKPT @teachers/teachers_f{2,3}_FR_last.pth`: the final checkpoint of the same teacher run, already in the `mtkd4ser-teachers-f{k}` kernel output.
  - No new training and no test data involved: choosing "last" instead of "best dev" uses no extra information.
  - Recipe B otherwise.
  - Jobs:
    - S2F2 MTKD-last, seeds 42/43/44;
    - S2F2 FT and MTKD (best teacher), seed 44, to get 3 seeds on S2F2;
    - S3F3 MTKD-last, seeds 42/43/44.
- **Observed:** B015 above.
  - The S2F2 FR teacher is the epoch-5 checkpoint (conf 0.50, off-label 0.705). MTKD vs FT on S2F2 is −3.81 with 2 seeds.
  - The gate didn't help, so the harm is the uniformity of the targets.
- **Mechanism:**
  - The epoch-5 FR targets at T = 5 are nearly uniform. With λ = 0.25 they act as heavy label smoothing on FR clips and pull the student's FR logits flat.
  - The fully trained teacher has train conf near 1 and off-label ≈ 0.5 at T = 5, like folds 1/4/5, where MTKD ≈ FT.
- **Prediction:**
  - **S2F2:** MTKD-last vs MTKD ≥ +3 pt (3 seeds), i.e. at FT level (within ±1.5). FR ≥ +5.
  - Secondary: `teacher_diag.train.fr.fr.conf` ≥ 0.95 and off-label ≤ 0.55 for the last teacher.
  - **S3F3:** within ±2 of MTKD. Its early teacher wasn't harmful, and the last one has lower dev UR (0.64 vs 0.93 at its peak).
- **Falsified if:** S2F2 MTKD-last gains ≤ +1 vs MTKD on the 3-seed mean. That would mean the teacher's state isn't the cause, so the cause is something specific to fold 2's student/data.
- **Detectable?:** the S2F2 MTKD−FT gap was −4.2 / −3.5 (seeds 42 / 43), with seed differences of ~2 pt. A +3 recovery over 3 seeds is visible with fixed-fold rigor on S2F2; a null (≤ +1) is distinguishable from it.
- **Evidence: mixed.**
  - Cho & Hariharan 2019, *On the Efficacy of Knowledge Distillation* (https://arxiv.org/abs/1910.01348): early-stopped teachers make **better** teachers (ESKD) because fully trained ones are too confident for small students. ImageNet / CIFAR, ResNets. This argues against our prediction. Their "early" is a moderately trained teacher, though, not one that has just left the uniform phase.
  - Menon et al. 2021, *A Statistical Perspective on Distillation* (https://arxiv.org/abs/2005.10419): a good teacher approximates the Bayes class probabilities. A teacher at conf 0.50 with 11% train error is far from that, as is a memorising one.
  - Label: **contradicted in direction by the closest study (ESKD) in a different setting**, so this is a real test.
- **Tried before:** no. The last-epoch checkpoints were never used as teachers.
- **Cost:** 8 jobs, one lane, ≈ 95 GPU-min.

### B017_funmatch – mixup with teachers run online on the same mixed audio ("function matching") (written 2026-11-06, before the run)
- **Change:** new flag `--MIXUP 1`.
  - Each train clip is mixed with a random clip **of the same language** in its batch: x' = λ·x_i + (1 − λ)·x_j, λ ~ U(0, 1), mask = union. Mixed-label CE.
  - With teachers, the teachers run **online** on the same mixed audio (language routing: each teacher only on its own language's clips) instead of using the cached clean-clip logits. λ_KD = 0.25 and T = 5 as in recipe B. Evaluation is unchanged.
  - Arms (3 folds × seeds 42/43): **MIX-MTKD** (recipe B + MIXUP) and **MIX-FT** (FT recipe + MIXUP). They are compared with each other and with the existing FT / MTKD runs (D002 + D002s43).
- **Observed:**
  - EN KD adds ≈ 0 on EN on every fold (D002; 5-fold MTKD = FT, B015).
  - The EN teachers nearly memorise their train clips: train agree 0.91–0.98, conf 0.95–0.99, off-label at T = 5 0.46–0.55. Their dev agreement is only 0.69–0.76.
  - So on the cached train-clip targets, the KD term is close to label smoothing. There is no augmentation anywhere in the pipeline, so the student only ever sees those memorised clips.
  - FR clips are ~8% of a batch, so they are mostly paired with themselves (unmixed). This is mainly an EN intervention.
- **Mechanism:** on mixed inputs the teacher is no longer certain (they aren't memorised points). Its targets then carry its real similarity structure between classes, and the student matches the teacher's function at new support points rather than at memorised ones.
- **Prediction:**
  - MIX-MTKD − MIX-FT: **EN +1 to +3 pt** (3-fold mean, 2 seeds); UR_lang_mean +0.5 to +2.
  - Secondary (mechanism): mean routed-teacher max-prob on mixed train clips (`history[*].train.t_conf`) ≤ 0.85, vs 0.95–0.99 on cached clean clips.
  - MIX-FT vs FT: unknown direction, since mixup alone may help or hurt in a 15-min budget. Recorded, not predicted.
  - Teacher passes cost training time (≈ 1.3–1.6× per step), so MIX-MTKD gets fewer epochs in the same 15 min. This counts against it; it is a real cost.
- **Falsified if:** MIX-MTKD − MIX-FT ≤ 0 on EN (3-fold mean), or t_conf ≥ 0.95 (the targets didn't get softer, so the mechanism is absent).
- **Detectable?:** the EN-only 3-fold CI was ±1.53 (D002), so a +2 EN gain is about at the edge; overall (±3.4) it is not. Seeds 42 + 43 planned; folds 4–5 only if EN ≥ +1.5.
- **Evidence: analogous.** Beyer et al. 2022, *Knowledge distillation: A good teacher is patient and consistent* (https://arxiv.org/abs/2106.05237).
  - Precomputed ("fixed") teacher targets lead to strong overfitting on small datasets. Teacher and student seeing the same augmented views plus aggressive mixup (λ ~ U[0, 1]), i.e. "function matching", works best on Flowers102 / Pets / Food101 / SUN397 / ImageNet.
  - Setting: vision, BiT-R152x2 → ResNet-50. Similarity: medium.
  - **Caveat:** their gains need very long schedules ("patient", 1k–10k+ epochs). We train ~10 epochs in 15 min, so the effect may be much smaller here.
- **Tried before:** no. All KD so far used cached teacher logits on clean clips. OOF teachers (B013) attacked the same memorisation problem by holding out speakers and failed because the OOF teachers were weak.
- **Cost:** 12 jobs over two kernels, ≈ 70 GPU-min each.
- **Outcome B016 (2026-11-07): prediction held in size, but it is not significant, and the S2F2 harm itself weakened with a third seed.**
  - S2F2 MTKD-last vs MTKD (3 seeds): +3.12 pt, CI [−1.65, +7.93], P = 0.91 (fixed fold; predicted ≥ +3). By seed: +5.3 / +4.2 / −0.2.
  - FR: 0.771 vs 0.719 (+5.2; predicted ≥ +5). vs FT: +0.50, CI [−3.07, +3.75] (at FT level, as predicted).
  - **Secondary held:** the last FR teachers have train conf 0.998, agree 1.000, off-label 0.408 (vs 0.503 / 0.893 / 0.705 for the epoch-5 teacher).
  - S3F3 MTKD-last vs MTKD −1.54, CI [−6.46, +3.28] (within ±2, as predicted).
  - **But:** seed 44 MTKD with the epoch-5 teacher was *not* hurt on S2F2 (0.693 vs FT 0.696). The 3-seed S2F2 MTKD − FT is now −2.62, CI [−7.42, +1.79], so the "reproducible harm" (D002s43) was 2 of 3 seeds.
  - **Learned:**
    - Consistent with the near-uniform early teacher causing the S2F2 losses, but not proven at this resolution.
    - In our setting the early-stopped teacher was not the better teacher, contrary to ESKD's direction. That's 1 fold, so weak evidence.
    - Practical rule worth adopting: check teacher train conf/agree (`teacher_diag`) before distilling. Prefer the last checkpoint when dev (2 FR speakers) picks an epoch right after the uniform phase.
- **Outcome B017 (seed 42, 3 folds): DISCARD. Mechanism absent and compute doubled; seed 43 cancelled.**
  - MIX-MTKD vs MIX-FT: −5.88, CI [−9.63, −2.02]. vs MTKD: −3.96, CI [−6.80, −0.99].
  - EN Δ vs MIX-FT +2.3 / −1.7 / +1.7 (mean +0.8, so the EN falsifier isn't triggered). FR −8.3 / −15.6 / −13.5.
  - **Secondary failed:** t_conf on mixed train clips is 0.93–0.95 (predicted ≤ 0.85). Within-language mixes stay "easy" for the teachers, so the targets barely soften.
  - Online teachers took 150–180 s/epoch vs 82–90 (≈ 2×, more than the 1.3–1.6× assumed), giving only 5–6 epochs in 15 min. Students were undertrained (train UR 0.65–0.71). FR, with ~8% of clips, collapsed the most.
  - Beyer et al.'s "patient" requirement is exactly what our budget can't give. A function-matching test would need ≥ 2× budget and stronger mixing (e.g. across languages, or with noise). Not worth it while the targets stay at 0.94 confidence.
  - Side result: MIX-FT vs FT (seed 42) +1.10, CI [−2.26, +5.07]. Train UR 0.74–0.77 vs 0.95 for FT, i.e. much less fitting of the train clips. S3F3 +4.7. Followed up in B018.

### B018_mixFT – mixup for the FT student alone, 5 folds × 2 seeds (written 2026-11-07, before the run)
- **Change:** `--MIXUP 1` on the FT recipe, with no teachers (mixed-label CE). Runs for seed 42 on folds 4–5 and seed 43 on folds 1–5, so with B017's seed 42 on folds 1–3 there are 10 runs. Compared with the 10 FT runs (D002_FT3f, D002s43, B014b, B015_f45s43).
- **Observed:** B017 MIX-FT: +1.10 vs FT (1 seed × 3 folds), train UR 0.74–0.77 vs 0.95–0.96 for FT at the same epoch count (82–90 s/epoch, same speed). FT fits its train clips almost perfectly within 15 min. No augmentation exists in the pipeline.
- **Mechanism:** convex combinations of clips regularise the student against memorising its ~4–5k train clips (and their label noise), which should help on unseen speakers.
- **Prediction:**
  - UR_lang_mean +1 to +2 vs FT (5 folds × 2 seeds).
  - Secondary: the train–dev gap shrinks (train UR ≈ 0.75 vs ≈ 0.95), and calibration on dev improves (ECE down), since mixup is known to reduce overconfidence.
- **Falsified if:** gain ≤ 0 over 10 vs 10 runs.
- **Detectable?:** **underpowered.** The 5-fold × 2-seed CI is about ±2.2, so +1–2 can't be confirmed; this measures whether the lead survives. A keep would need the CI to exclude 0.
- **Evidence: analogous.**
  - Zhang et al. 2018, *mixup: Beyond Empirical Risk Minimization* (https://arxiv.org/abs/1710.09412): convex combinations of training examples improve generalisation and reduce memorisation of corrupt labels.
  - MixSpeech (Meng et al. 2021, https://arxiv.org/abs/2102.12664): weighted mixing of speech features improves low-resource ASR. Different task (ASR, features rather than waveforms). Similarity: low–medium.
- **Tried before:** only B017's side arm (above).
- **Cost:** 7 jobs, one lane, ≈ 95 GPU-min.
- **Outcome B018 (2026-11-07): FAILED on UR, held on calibration. DISCARD.**
  - MIX-FT vs FT, 5 folds × 2 seeds: −1.14 pt, CI [−3.54, +1.22], P = 0.18 (fixed folds [−3.19, +0.93]).
  - Per fold: S1 −1.53, S2 +0.70, S3 −0.82, S4 −3.49, S5 −0.57. EN 0.647 vs 0.664, FR 0.700 vs 0.705, macro-F1 0.652 vs 0.666.
  - B017's +1.1 lead was one seed on S3F3, i.e. noise.
  - **Secondary:** the train–dev gap shrank as predicted (train UR at the best epoch 0.73 vs 0.87). Calibration improved a lot: dev ECE 0.083 vs 0.197, NLL 0.87 vs 1.22, conf 0.73 vs 0.86.
  - **Learned:** mixup makes the student much better calibrated but not more accurate within 15 min; it underfits instead. Worth noting if calibrated probabilities matter downstream (e.g. `predict_video.py` confidences). It is not a UR lever.

**Phase B/D status after B014–B018 (2026-11-07):** no change beats FT on 5 folds × 2 seeds. Every |gain| ≤ 1.2 pt with CIs of about ±2.3:
  - MTKD, KD-EN, label gate and mixup-FT;
  - the last-epoch FR teacher (fold 2 only);
  - mixup + online teachers (harmful, at 2× cost).

The KD ceiling here is set by the teachers:
  - the EN teachers memorise their train clips and are only a few points better than the student on unseen speakers;
  - the FR teachers are selected on 2 dev speakers.

Remaining levers need more than a 15-min budget (stronger teachers, patient function matching) or more FR data.

### B019_lastFR5 – last-epoch FR teacher on every fold, as the default teacher protocol (written 2026-11-07, before the run)
- **Change:** `--TEACHER_FR_CKPT @teachers/<fold teacher>_FR_last.pth` on all 5 folds (MTKD recipe B otherwise). New jobs: folds 1, 4, 5 × seeds 42/43 (6 jobs). Together with B016's folds 2–3 × seeds 42/43, that makes 10 runs, compared with the 10 MTKD and 10 FT runs already on disk.
- **Observed:** B016 put S2F2 back at FT level (+3.1 vs MTKD). The fold 1/4/5 FR teachers were selected at epochs 20/14/22 with train conf ≥ 0.97, so their last checkpoints should give similar targets.
- **Mechanism:** a fully trained FR teacher gives confident, label-consistent targets on every fold. That removes the near-uniform-target harm the 2-speaker dev selection causes on some folds.
- **Prediction:** MTKD-last vs MTKD about +0.5 to +1 pt overall (fold 2 about +3, the others about 0); vs FT about 0 to +0.5. Secondary: FR teacher train conf ≥ 0.97 on every fold.
- **Falsified if:** MTKD-last is below MTKD by ≥ 1 pt, or any of folds 1/4/5 loses ≥ 3 pt FR vs MTKD.
- **Detectable?:** **no** (CI about ±2.3). This is a protocol choice made on mechanism plus a no-harm check, not a keep claim.
- **Evidence:** our own B016. ESKD ([Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348)) points the other way (early-stopped teachers can teach better), so the label is **contradicted / own-data only**.
- **Tried before:** B016 (folds 2–3).
- **Cost:** about 85 GPU-min.
- **Outcome B019 (2026-11-07): prediction held. Adopted as the teacher protocol (no keep claim).**
  - MTKD-last vs MTKD, 5 folds × 2 seeds: **+0.82 pt**, CI [−1.68, +3.59], P = 0.74 (fixed folds [−0.89, +2.57]); predicted +0.5 to +1.
    - Per fold: S1 +0.33, S2 +4.78, S3 −0.90, S4 −1.08, S5 +0.96.
  - vs FT: +0.28, CI [−1.96, +2.44] (predicted 0 to +0.5). MTKD-last = FT; the fold-2 harm is gone (S2 vs FT +0.97).
  - Falsifier not triggered: FR Δ vs MTKD on folds 1/4/5 is −0.5 / −2.1 / +1.6 (none ≤ −3). EN Δ +1.2 / −0.1 / +0.4; S3 EN −2.8 (FR +1.0).
  - **Secondary held:** the last FR teachers have train conf 0.998, agree 1.000, off-label 0.41 on every fold.
  - **Learned:** removing the fold-2 harm doesn't turn MTKD into a gain. With label-consistent teachers everywhere, MTKD ≈ FT (+0.3), which supports the "soft labels repeat the labels" explanation. From now on the last-epoch FR teachers are the default (B021 uses them).
  - Infra note: `ark fetch` timed out after 4/6 files and B021 had already been submitted to the lane. The missing files were recovered with `kaggle kernels output ngnghung/mtkd4ser-ar/29` (a past version's output stays downloadable).

### B020_L1 – a 1-layer DistilHuBERT student: does KD pay when the student is much weaker? (written 2026-11-07, before the run)
- **Change:** `--NUM_LAYERS 1` for both FT and MTKD (recipe B otherwise, dev-selected teachers as in B002). Screen with seed 42 × 5 folds (10 jobs); add seed 43 only if the screen gain is ≥ +1.5.
- **Observed:** KD's EN gain grows with the student's gap to the teacher. MFCC student (about 15 pt behind): EN +2.8, P = 0.97 (C002). DistilHuBERT L2 (about 6 pt behind): EN +1.7 on test, about 0 on dev.
- **Mechanism:** a weaker student overfits less precisely and has more to learn from the teacher's class similarities (dark knowledge). With 2 layers, the student already nearly matches what the hard labels can teach.
- **Prediction:** L1 MTKD − L1 FT ≥ +2 pt UR_lang_mean (EN ≥ +3). Secondary: the L1 FT student is ≥ 3 pt below L2 FT (a real gap), and L1 MTKD's top-1 agreement with the teacher is higher than L1 FT's.
- **Falsified if:** gain ≤ +1 pt with L1 FT ≥ 3 pt below L2 FT.
- **Detectable?:** marginal. The 1-seed × 5-fold CI is about ±3, so only a ≥ 3 pt gain would be clear; seed 43 is added if the screen shows ≥ +1.5.
- **Evidence: analogous.** Wav2Small ([Wav2Small 2024](https://arxiv.org/abs/2408.13920)) distils a wav2vec2/WavLM-style emotion teacher into 72K–3M-parameter students from teacher outputs alone, motivated by "training small models using human annotations has been unsuccessful". That is a different task (A/D/V regression), similarity medium. I found no paper testing KD gain against the student–teacher gap in SER.
- **Tried before:** C002 (MFCC student); smoke test only for L1.
- **Cost:** about 140 GPU-min (screen).
- **Outcome B020 (2026-11-07, seed 42 × 5 folds): FAILED. A weaker student doesn't make KD pay; no seed 43.**
  - L1 MTKD vs L1 FT: **−0.32 pt**, CI [−2.45, +1.73], P = 0.38; predicted ≥ +2.
    - Per fold: S1 −1.1, S2 −2.9, S3 −0.9, S4 +0.9, S5 +2.4.
    - EN Δ by fold: −0.2 / +1.5 / −2.7 / +1.8 / +1.6 (mean +0.4; predicted ≥ +3).
  - **Secondary held (the gap is real):** L1 FT vs L2 FT −4.90, CI [−8.41, −1.52]; L1 MTKD vs L2 MTKD −4.85. L1 is 16.6M parameters, ~12% faster per sample.
  - Falsifier met: gain ≤ +1 while L1 FT is ≥ 3 pt below L2 FT.
  - **Learned:**
    - Within the pretrained-transformer family, losing a layer costs ~5 pt, and in-fold soft labels recover none of it.
    - C002's EN +2.8 for the MFCC student (trained from scratch, ~15 pt behind) is a different regime: no pretrained representation, so class similarities from the teacher may matter there. One student type and P = 0.97 doesn't make that a trend.
    - Again consistent with the targets, not the student, being the limit. B021 tests new targets on new audio.

### B021_transferFR – KD on unlabelled French speech (MLS) the teachers label (written 2026-11-07, before the run)
- **Change:** `--TRANSFER_FR 1500 --TRANSFER_SEG_SEC 4` (CHANGE15): 1,500 four-second segments of MLS French (read audiobooks, CC-BY 4.0) appended to train as unlabelled FR clips. The routed FR teacher's T=1 distribution is their CE target, plus the usual KD term.
  - Teachers: the last-epoch FR teachers of B019, so the fold-2 near-uniform teacher doesn't label the transfer set. Recipe B otherwise.
  - Arms, seed 42 × 5 folds: soft target (TFR) and hard target (TFRH, the self-training control).
  - Compared with MTKD-last (B019 + B016, same teachers, no transfer) and FT.
- **Observed:**
  - MTKD ≈ FT on 5 folds × 2 seeds, because the teachers' soft labels on their own train clips nearly repeat the labels (in-fold agree ≈ 0.9–1.0) and out-of-fold ones are confidently wrong (B013).
  - FR has 336 labelled train clips (8% of batches); FT's FR UR swings by up to 9 pt across seeds.
  - The FR teacher is the more accurate one on test (0.725 vs student FR 0.64).
- **Mechanism:** on clips without labels, the teacher's prediction is information FT cannot use. 1,500 extra French segments (≈ 4.5× the labelled FR clips, from about 100 new speakers) carry the FR teacher's function to more speakers and recording conditions.
- **Prediction:**
  - TFR vs MTKD-last: UR_fr +2 to +5 pt, UR_en within ±1 (fewer EN passes per 15-min budget), UR_lang_mean +1 to +2.5.
  - Secondary: on transfer segments the FR teacher's top-1 shares are not degenerate (no class > 70%); TFR ≥ TFRH (soft labels add over hard ones).
- **Falsified if:** UR_fr gain ≤ +1 and UR_lang_mean gain ≤ 0 vs MTKD-last. If the teachers label > 70% of the segments as one class, that is a domain-mismatch failure, not a test of the idea.
- **Detectable?:** marginal. The 1-seed × 5-fold CI is about ±3 on UR_lang_mean, wider on FR. This is a screen: seed 43 follows if the UR_lang_mean gain is ≥ +1.5.
- **Evidence: analogous.**
  - [Noisy Student (Xie et al. 2020)](https://arxiv.org/abs/1911.04252): a teacher labels a large unlabelled pool and a noised student trains on labelled + pseudo-labelled data; +2.0 top-1 on ImageNet. Image classification, equal-or-larger student. Similarity: medium.
  - [Wav2Small 2024](https://arxiv.org/abs/2408.13920): small SER students trained only on a large SER teacher's outputs instead of human labels. A/D/V regression. Similarity: medium.
  - [Beyer et al. 2022](https://arxiv.org/abs/2106.05237): distillation works when the student sees the teacher's function on more inputs than the labelled set (consistent views, long schedules).
  - Domain gap: read audiobooks vs acted Quebec French emotion. No SER paper found on this exact transfer.
- **Tried before:** no (B017 used mixed labelled clips, not new audio).
- **Cost:** 10 jobs, about 150 GPU-min.
- **Outcome B021 (2026-11-07, seed 42 × 5 folds, ≈180 GPU-min): INCONCLUSIVE. The transfer set was domain-mismatched, so the idea wasn't really tested; no seed 43.**
  - TFR vs MTKD-last: **+0.51 pt**, CI [−1.77, +2.91], P = 0.67 (screen threshold +1.5 not met).
    - Per fold: S1 −0.1, S2 +1.6, S3 +1.2, S4 +1.5, S5 −1.6.
    - vs FT: +0.79, CI [−1.63, +3.46].
  - By language vs MTKD-last: **FR +1.7** (0.0 / +4.2 / +1.0 / +3.1 / 0.0; predicted +2 to +5); **EN −0.6** (S5 −3.2). Transfer runs got 9 epochs vs 11–12 in the 15-min budget, so EN was seen fewer times.
  - TFRH (hard targets) vs MTKD-last +0.32 (FR +1.2, EN −0.6). TFR vs TFRH +0.19, CI [−1.16, +1.27]: soft ≈ hard.
  - **Secondary failed, so the domain-mismatch clause applies:** on MLS segments the FR teachers say "neutral" for 75–83% at conf 0.976–0.990; anger ≤ 2%, happiness 7–12%, sadness 9–15%. The EN teachers, which aren't used for these FR-routed clips, say "happiness" for 77–85%. Read audiobooks are mostly calm, and the teachers are overconfident out of domain. The student mostly learns "French speech ≈ neutral", plus a little more French acoustics.
  - **Learned:**
    - Extra French audio moved FR in the predicted direction on 3 of 5 folds, but at the lower edge and not significantly, while costing EN epochs.
    - Soft labels add nothing over hard ones when the teacher is 0.98 confident, which is consistent with every earlier result.
    - A fair test needs **expressive** unlabelled French (acted or spontaneous emotional speech; no such public set found on the Hub today) and either a bigger time budget or a fixed number of EN steps, so EN isn't diluted.

### B022_bilingual – two specialists versus one bilingual teacher (written 2026-11-27, before training)

- B015's label gate barely changed the specialist baseline. B019's final French checkpoints removed the fold-2 loss, and the specialist student averaged +0.28 points against fine-tuning on dev (95% CI [−1.96, +2.44]). The older cross-fold test also averaged near zero with the earlier teacher protocol.
- A French specialist receives a much larger share of French examples during fine-tuning. Predict a 0–2 point advantage for the specialist student in mean language UR, with a larger French than English difference. The secondary prediction is higher held-out French UR for the French specialist than for the pooled teacher. A negative primary estimate contradicts the directional prediction. A 95% interval spanning zero leaves superiority unresolved.
- Bijoy et al. (Interspeech 2025) offer analogous evidence. Their cosine-routed multilingual student improved on English and Finnish while losing French UR against pooled student fine-tuning. Their study covers three languages and compares different training arms. [Paper](https://arxiv.org/abs/2506.08717)
- Each arm trains a 23.7M DistilHuBERT student with seeds 42 and 43 on each of the five paired speaker-held-out folds S1F1–S5F5. The students see the same fold's pooled training rows in the same seeded order for ten complete epochs. They use the Phase B optimizer, batch 8, a step-based schedule with 10% warmup, and FP32 so gradient scaling cannot skip optimizer updates. The trainer selects by dev mean language UR and scores the paired test split after selection. Both distillation arms use λ=0.25 and T=5. The specialist arm uses the known training language through LanguageRouter. Student prediction takes the waveform and audio padding mask.
- One seed-42 WavLM Base Plus teacher per fold fine-tunes on the exact union of the specialists' clips using the Phase A optimizer and a 40-minute training budget. The trainer selects by dev mean language UR. The specialist arm reuses the same-fold, seed-42 English wav2vec2-base best-dev and French WavLM Base Plus final checkpoints (30 and 10 training minutes respectively, per B019). The teacher diagnostic uses the known corpus to choose the English or French specialist. Training times exclude validation, I/O and teacher-logit caching. The comparison covers these practical teacher setups, including their architectures and checkpoint rules. A common-backbone comparison or a two-bilingual-teacher ensemble is a possible follow-up.
- The primary contrast is specialist KD minus bilingual KD on the equal-weight mean of English and French test UR. Report both pairs against FT, language-specific scores, fold effects, and 95% intervals with paired resampling of folds and seeds. Effects around 1–2 points may be too small to resolve with five fold pairs, especially on French.
- Run `python -m autoresearch.bilingual_control build-teachers a` and `python -m autoresearch.bilingual_control build-teachers b` for the pooled-teacher batches, then `python -m autoresearch.bilingual_control build-students 1 2 3 4 5` for the student and teacher diagnostic jobs. Use `ark.py submit` and `fetch` with the printed run names, waiting for the corresponding pooled teacher batch before submitting each student kernel. `python -m autoresearch.bilingual_control report` reads all five complete folds. The kernels pack commit `72cb095`. The two Kaggle Arrow data sources were last updated on October 23 and 24, 2026. The student update counts from the split audit are 5,380 / 5,410 / 5,240 / 5,310 / 5,130 on S1F1 through S5F5.
- Kaggle reached its two-session GPU limit on November 27 after S1F1–S3F3 had run. It accepted S4F4 and S5F5 on November 29 using the original archived code and configurations.
- **Outcome on November 29, 2026.** All 30 student runs completed ten epochs on Tesla T4s with the expected optimizer step count per fold. The primary mean test UR was 64.76% for FT, 63.77% for bilingual KD, and 64.24% for specialist KD. Specialists gained +0.48 points over bilingual KD (paired fold/seed 95% CI [−0.89, +2.13]), with fold differences of +2.55, −0.94, +1.11, −0.16, and −0.17 points. The interval leaves superiority unresolved. The French difference was +2.08 points [−0.42, +5.52], and the English difference was −1.13 [−1.81, −0.38]. Specialist KD was −0.52 points [−3.13, +1.69] versus FT. Bilingual KD was −0.99 [−3.23, +1.14] versus FT.
- The known-language specialist pair scored 69.08% EN and 80.21% FR, compared with 68.90% EN and 73.54% FR for the pooled WavLM Base Plus teachers. The 6.67-point French teacher difference corresponded to a smaller student difference. Pooled training used 200.04 GPU-min across five folds. The reused specialist runs used 200.06 GPU-min. [Full test report](bilingual_control_report.txt)

### A011_whisperProbe – frozen audio backbone comparison (written 2026-11-27, before training)

- **Change:** Compare frozen `openai/whisper-medium` with frozen `facebook/wav2vec2-base` on English and frozen `microsoft/wavlm-base-plus` on French. Each uses the same linear head and masked mean-plus-standard-deviation pooling of the last encoder layer. The classifier sees audio features. Use the existing four-class IEMOCAP and CaFE splits and metrics. Fit each language's teacher on its own corpus. Both arms use batch size 8, AdamW at 0.001 with the Phase A warmup and decay, and the existing Phase A 30-minute English and 10-minute French training budgets. Evaluate development clips only.
- **Observed:** A009 and A010 failed to improve the English specialist by fine-tuning WavLM Large. A003 and A004 found different useful backbones for English and French. B019's student stayed close to its fine-tuned control, motivating a check for better teacher features.
- **Mechanism:** Freezing multilingual Whisper preserves representations learned during speech recognition. Pooling variability as well as the mean may retain features related to delivery. The frozen controls use the same pooling so this experiment isolates the backbone under a common probe recipe.
- **Prediction:** Whisper improves English dev UR by 2–5 points over frozen wav2vec2-base and French dev UR by 2–5 points over frozen WavLM Base Plus. Secondary signal: neutral recall rises on English dev without a corresponding drop in neutral precision. Report macro-F1 alongside UR. Compare with the fine-tuned specialists where dev predictions are available to see whether Whisper would be a practical teacher upgrade.
- **Falsification and sensitivity:** A nonpositive paired estimate contradicts the directional prediction for that language. An interval crossing zero leaves superiority unresolved. Screen three speaker-held-out folds at seed 42, then confirm promising results on folds 4–5 with paired `rigor.py` analysis. The project observed substantially more variation across speakers than across seeds. An effect near two points may be unresolved, especially in French with 84 dev clips per fold. A run that exhausts its budget while dev is still improving is evidence about the time-bounded recipe.
- **Evidence, analogous:** [Goel et al., Interspeech 2024](https://www.isca-archive.org/interspeech_2024/goel24_interspeech.pdf) found Whisper-medium led their pretrained-encoder baselines on IEMOCAP and CaFE with a different head and weighted metrics under speaker-held-out evaluation. [D’asaro et al., CLiC-it 2024](https://aclanthology.org/2024.clicit-1.31/) found that a linear classifier on the last Whisper encoder layer worked well for several languages, including Canadian French, under their transfer setup.
- **Tried before:** This project has no recorded Whisper experiment. A001 and A004 used full fine-tuning for the existing English and French teacher backbones.

- **Three-fold screen (fetched 2026-11-29, commit `b305262`, seed 42):** Whisper beat both frozen controls in all folds. English (481/522/528 dev clips): mean dev UR 0.7291 vs 0.5763, **+15.28 points** (paired 95% CI [+10.76, +20.53], P = 1.000), and macro-F1 0.7335 vs 0.5651. French (84 clips per fold): UR 0.8854 vs 0.7049, **+18.06 points** (CI [+8.64, +29.31], P = 1.000), and macro-F1 0.8748 vs 0.6962. The gains exceeded the prediction and passed the three-fold screen.
- **Secondary signal:** English fold-mean neutral recall was 0.708 vs 0.519 and precision was 0.631 vs 0.463. The recall gain was concentrated in fold 3 (0.763 vs 0.145). Whisper ran at 13–14% of the controls' samples per second. English Whisper reached its best dev result in its final epoch on two folds. The French control reached the 100-epoch cap after 519–554 of its 600 allotted training seconds.
- **Existing teachers:** On fold 1, paired comparisons with the three historical fine-tuned seeds gave English −2.87 UR points (95% CI [−7.00, +1.25]) and French +1.74 (CI [−7.29, +10.53]). These comparisons use one Whisper seed and one speaker split and leave replacement unresolved. The screen shows stronger frozen features under the registered probe recipe.
- **Confirmation:** Run folds 4–5 with the same archived code, seed, budgets and matched controls (`A011_whisperProbeEN_f45` and `A011_whisperProbeFR_f45`). Use the combined five-fold paired contrasts for the decision.
- **Five-fold confirmation (fetched 2026-11-30, commit `b305262`, seed 42):** All 20 jobs across the screen and confirmation succeeded. English dev UR averaged 0.7355 vs 0.5894, **+14.61 points** (paired 95% CI [+11.10, +18.42]); macro-F1 was 0.7326 vs 0.5724 and accuracy was 0.7419 vs 0.5897. French dev UR averaged 0.8146 vs 0.6396, **+17.50 points** (paired 95% CI [+9.34, +26.41]); macro-F1 was 0.8009 vs 0.6245 and accuracy was 0.7976 vs 0.6214. P(gain > 0) was 1.000 in both comparisons. These are equal-weight fold means on speaker-held-out development data.
- **Decision:** Keep Whisper-medium as the stronger frozen backbone under this probe recipe. The French Whisper macro-F1 fell to 0.693 and 0.688 on folds 4 and 5, illustrating how much speaker splits affect absolute scores. The separate fold-1 contrasts with the existing fine-tuned specialists remain inconclusive. Teacher replacement and any distillation benefit remain unmeasured.

### A011_block6EN – read frozen wav2vec2-base after block 6 instead of block 12 (recorded 2026-12-01, after the run; exploratory)

- **Change:** Same A011 English probe and matched control jobs (archived commit `b305262`, seed 42, 30-minute budget), but `FrozenSpeechProbe` reads the output of transformer block 6. A forward hook on `encoder.layers[5]` was checked on the first batch against `hidden_states[6]` (exact match), and `last_hidden_state` against `hidden_states[12]`. Built by `a011_block6.py` from the A011 kernels' own job lists (`A011_block6EN`, `A011_block6EN_f45`).
- **Motivation:** A011's 14.6-point Whisper lead could come partly from reading wav2vec2 at its last layer, which is tuned for its pretraining objective. Middle layers may keep more paralinguistic information (no paper was searched for this run). No prediction was written before the run, so this result is exploratory.
- **Outcome (five dev folds, one seed):** block 6 averaged 63.50% UR vs 58.94% for block 12, **+4.56 points**, and improved all five folds (+2.36 to +6.58). Whisper (73.55%) still led block 6 by 10.05 points. [Report](a011_block6_report.txt)
- **Decision:** Keep as a finding about the frozen-probe control. The A011 Whisper gap is partly a layer-choice effect but most of it remains. No fine-tuned teacher changes.

### A012_sharedWhisper – one bilingual head vs two specialist heads on frozen Whisper (recorded 2026-12-01, after the run; plan in `recognition_hypotheses.txt`)

- **Change:** Frozen Whisper-medium features (mean + std pooling, 2048-d, 20 s cap) are cached once per clip. Training-only `StandardScaler` and logistic regression (C = 0.1) are fit on each fold's train speakers. Arms: two specialist heads routed by known corpus language, one pooled head, the pooled head with equal per-language loss weight, and a pooled head on the mean half of the features only. Five speaker-held-out dev folds. Kernel `A012_sharedWhisper` packs `b305262`.
- **Question:** Does Whisper's A011 advantage survive one classifier shared across languages, as a single-model bilingual teacher would need? No numeric prediction was written down.
- **Outcome (dev UR, five folds):** specialists 72.62% (EN 69.62, FR 75.62) and pooled 69.01% (EN 69.48, FR 68.54): pooled **−3.61 points** [−6.64, −0.75], almost all on French. Equal language loss recovered +1.12 [−0.44, +2.85], and mean-only pooling +2.06 [−1.09, +5.04]. [Report](shared_whisper_report.txt)
- **Decision:** Use per-language Whisper heads as teachers (B024). The specialist advantage relies on known-language routing. A learned router was not tested.

### B023_ema – exponential weight averaging of the DistilHuBERT student (recorded 2026-12-01; gate set beforehand in `recognition_hypotheses.txt`)

- **Change:** B022 label-only recipe (archived `72cb095`, 10 epochs, seed 42, S1F1–S3F3, dev only). An `AveragedModel` with EMA decay 0.995 follows the same trajectory, and raw and EMA weights are both evaluated after every epoch.
- **Gate:** Advance at ≥ +0.75 points mean dev UR and improvement on at least 2 of 3 folds.
- **Outcome:** 69.08% → 69.71%, **+0.63** [−1.51, +3.28], improved 2/3 folds (+0.86, −0.88, +1.90). EN +0.90 and FR +0.34. [Report](student_ema_report.txt)
- **Decision:** Screen fail. Discard.

### D006_decoding – inference-only changes on saved label-only students (recorded 2026-12-01, dev only, no training)

- **Change:** `student_decoding.py` reuses saved dev predictions of the FT students (seeds 42 and 43, five folds: `D002_FT3f`/`D002s43`, `B014b_f45`/`B015_f45s43`). Arms: prior correction with the training-speaker class prior (half or full strength), two-seed probability averaging, and both together.
- **Outcome vs seed-averaged single model (68.48% UR):** half prior −0.19 [−0.81, +0.28], full prior −0.69 [−1.59, +0.13]. Two-seed ensemble **+1.28** [−0.09, +2.67], with accuracy +1.17. Ensemble + half prior +1.13 [−0.29, +2.56]. [Report](student_decoding_report.txt)
- **Decision:** Discard prior correction. The training prior is only mildly imbalanced (18–32% per class), and errors concentrate on the common happiness/neutral classes, so a global prior explanation is weak. The ensemble is unresolved and doubles inference cost, so it is low priority.

### D007_frozenEnsemble – fixed mixtures of frozen-probe probabilities (recorded 2026-12-01, dev only, no training)

- **Change:** `frozen_ensemble.py` blends saved A011 dev probabilities at fixed weights: Whisper with 25% or 50% of wav2vec2 block 6 (EN) or WavLM Base Plus (FR). Five folds, seed 42.
- **Outcome:** EN 25% +0.52 [−0.63, +1.59] and 50% −0.24. FR 25% −0.00 and 50% −4.17 [−8.81, +0.30]. [Report](frozen_ensemble_report.txt)
- **Decision:** Discard. The weaker frozen encoders add nothing measurable to Whisper.

### B024_whisperKD – distil the per-language Whisper heads into the B022 student (recorded 2026-12-01, after the run; exploratory)

- **Change:** Teachers are the A012 specialist heads. Their logistic-regression decision scores on each fold's train clips are exported by kernel `b024-whisper-targets` (`b305262`) and replace the cached teacher logits. The student run is otherwise B022's MTKD arm exactly (`72cb095`, language routing, λ = 0.25, T = 5, 10 FP32 epochs, seeds 42/43, five folds, same update counts). Audio/label digests check that teacher rows and student rows match. Kernels `b024-a`/`b024-b`.
- **Motivation:** A011/A012 showed Whisper features far above the fine-tuned teachers' frozen controls. Whisper head dev UR was 69.62 EN / 75.63 FR. No numeric prediction was written before the run.
- **Outcome (held-out test, 10 fold-seed pairs):** Whisper MTKD 64.24 EN / 64.58 FR / 64.41 mean, accuracy 63.67. Against labels only, **EN +2.12** [+1.03, +3.30], FR −2.81 [−9.17, +2.81], mean −0.35 [−3.49, +2.79], and accuracy +1.88 [+0.77, +3.26]. Against the existing specialist MTKD: mean +0.17 [−1.97, +2.51], EN +2.11 [+0.52, +3.26]. [Report](whisper_distillation_report.txt)
- **Decision:** This is the first KD arm with a reliable English gain over labels alone. French losses cancel it in the equal-language mean, and S2F2 FR fell from 81.25 to 66.67. Keep as a candidate teacher. The French teacher (336 CaFE clips per fold) is the weak point.

### B025_oreau – add labelled French speech (Oréau) to the student, with and without Whisper KD (recorded 2026-12-01, after the run; exploratory)

- **Change:** 2×2 over {labels, Whisper KD} × {without, with Oréau}. Oréau comes from the `amu-cai/CAMEO` parquet (sha256-pinned) and was audited by `oreau_control.py audit`: 286 clips, 32 speakers, 72/72/71/71 per class, no decoded-waveform overlap with CaFE, and two conflicting duplicate rows dropped. The French Whisper head is still fit on CaFE train speakers only and labels Oréau with fixed weights (kernel `b025-oreau-targets`, `b305262`). The French pool grows from 336 to 622 clips. An original-size subset is sampled each epoch so update counts match B022/B024. Students `b025-{a,b}{42,43}` pack `72cb095`, with the same folds and seeds.
- **Motivation:** B024's French losses suggested the student lacks French data. B021 showed that audiobook speech was the wrong domain, and Oréau is acted emotional French. No numeric prediction was written before the run.
- **Outcome (held-out test, mean EN / FR / equal-language UR):** labels 62.13 / 67.40 / 64.76, Whisper 64.24 / 64.58 / 64.41, labels + Oréau 62.33 / 62.92 / 62.62, Whisper + Oréau 64.45 / 65.52 / **64.98**. With labels, Oréau hurt French by **−4.48** [−8.02, −0.73] and lowered French UR on all five folds. With Whisper KD it changed French by +0.94 [−1.88, +3.96]. The French interaction was **+5.42** [+0.73, +8.75]. Whisper + Oréau vs labels: mean +0.22 [−3.56, +3.64], EN +2.32 [+1.13, +3.48], FR −1.88 [−8.33, +4.06]. [Report](oreau_control_report.txt)
- **Decision:** Inconclusive on the primary mean. Whisper + Oréau is the highest observed bilingual mean, but no arm beats labels alone with an interval excluding zero. Adding Oréau's hard labels alone is harmful. Possible causes, untested: different labelling conventions from CaFE, and fewer CaFE clips seen per epoch. Teacher targets seem to buffer this. Untested next step: fit the French Whisper head on CaFE + Oréau.

### B026_whisperFeatKD – distil frozen Whisper's pooled features instead of its four class scores (written 2026-12-01, before any code)

- **Change (one):** Replace B024's logit KD term with a feature term. The student is trained with label CE + β · (1 − cos(P(h̄ₛ), z_W)). Here h̄ₛ is the student's masked mean of its last hidden layer (768-d). P is a linear 768→2048 projector, trained jointly and dropped at inference, so the deployed student is unchanged at 23.7M parameters. z_W is the frozen Whisper-medium pooled vector of the same clip: last encoder layer mean + std, 2048-d, 20 s cap, as in A011/A012. It is standardised with training-split statistics only. β = 1.0 is fixed in advance and not tuned. Everything else is B024's arm exactly: archive `72cb095`, five folds S1F1–S5F5, seeds 42/43, 10 FP32 epochs, the same update counts, and selection on dev mean language UR. The z_W vectors are exported once per fold by a `b305262` kernel, like `b024-whisper-targets`, and looked up through `idx` with the same audio/label digest checks. Only the new arm is trained. FT, existing MTKD and B024 are reused as paired controls.
- **Observed:** Distillation helped only when the teacher couldn't memorise its training clips. Fine-tuned teachers repeat the labels on their train clips, and KD = FT (B015–B021, B022). B024's linear Whisper heads gave EN +2.12 [+1.03, +3.30] but FR −2.81 [−9.17, +2.81]. The French head, fit on 336 clips, scored 75.6% dev UR on average but only 61–62% on folds 4–5. The student's French fell most on S2F2 (81.25 → 66.67), although that fold's head scored 92.7% on dev, so dev scores on 84 clips don't reveal which French targets will hurt. Meanwhile, the frozen Whisper features themselves are 15–17 points above the frozen controls (A011).
- **Mechanism:** With 4 classes, a teacher's softened scores carry at most 2 bits per clip, all filtered through a classifier fit to 8 French speakers. Regressing the 2048-d representation passes on what Whisper encodes about delivery directly, without the French head as a bottleneck. It also acts as a regulariser against the student fitting individual training speakers. Both effects should matter most for French.
- **Prediction:**
  - Primary contrast vs B024 (same teacher, logits → features), on equal-language mean test UR: **+1 to +3 points**, with the French gain larger than the English one.
  - Vs labels only: mean +1 to +2, and EN ≥ +1.5 (keeping most of B024's English gain).
  - Secondary (mechanism): on dev clips, cosine(P(h̄ₛ), z_W) is higher than in a label-only student given a projector fitted after training. The gap between train and dev UR is smaller for French than in the FT arm.
- **Falsified if:** the paired mean vs B024 is ≤ 0, or French vs B024 is ≤ 0 while English drops more than 1 point. If the mean rises but the secondary cosine doesn't, the gain is not attributed to feature transfer.
- **Detectable?:** Mostly not on the mean. With 5 folds × 2 seeds, paired mean intervals were about ±2.2 against MTKD and ±3.1 against FT (B024), and French about ±5–6. English intervals were about ±1.1–1.4, so an English change ≥ 1.5 is detectable. A mean effect under ~2.5 will probably be reported as unresolved. Adding a seed won't help much, because folds dominate the variance (D002, D004). Report the fold-by-fold contrasts and P(gain > 0) from `rigor.py`-style paired fold/seed bootstrap, as in B022/B024.
- **Evidence – analogous:**
  - [Multi-level KD for SER in noisy conditions (arXiv 2312.13556)](https://arxiv.org/pdf/2312.13556): a student matching several intermediate layers of a wav2vec 2.0 teacher improved SER. Setting: teacher on clean speech, distilled wav2vec 2.0 student on noisy speech. Similarity medium (feature-level, same model family as our student, but a noise-robustness goal and an English-only corpus).
  - [Vesper (arXiv 2307.10757, IEEE TAFFC 2024)](https://arxiv.org/abs/2307.10757v2): a 4-layer student distilled from WavLM Large with emotion-guided masking beat WavLM Base on IEMOCAP. Similarity low–medium (pretraining-scale distillation on large emotion data, not task-time KD on 5k clips).
  - [DQ-Whisper (arXiv 2305.10788)](https://arxiv.org/html/2305.10788v2): intermediate-layer distillation compresses Whisper for ASR. Similarity low (different task).
  - The searches found no paper distilling Whisper features into a small SER student, so this setting is untested.
- **Tried before:** No feature-level KD in this project. B024 used the same Whisper features, but only through 4-class logits. A012 showed that per-language heads beat a pooled head by 3.61, which is part of why the French head, not the features, looks like the bottleneck.
- **Cost:** one target-export kernel (~15 min, like `b024-whisper-targets`) + one 10-run student arm (~170 wall-min on 2×T4, like B024).

### B027, A013, and the French-only B026 contrast

- **GPU venue:** Use Kaggle for future GPU runs. The user approved the
  current local Metal A013 teacher screen as a one-time exception.
- **B027:** Reuse B024's archived recipe, caches, language router, five
  folds, and two seeds. Set `KD_TEACHERS=en` for the one new arm. The
  primary contrast for the French supervision question is French test
  UR versus B024. Report English UR, equal-language UR, and accuracy
  against B024 and the matching human-label baseline.
- **B027 outcome:** All ten Kaggle runs matched B024's cache, splits,
  settings and updates, with only the French logit KD term disabled.
  English-only scored 63.66% EN, 60.42% FR, 62.04% bilingual UR, and
  62.93% clip accuracy. Against labels alone, EN rose +1.53 points
  [+0.14, +2.85], FR fell −6.98 [−12.09, −2.92], and mean UR fell
  −2.72 [−5.38, −0.37]. Against both-language Whisper KD the French
  difference was −4.17 [−7.92, −0.31]. Removing French KD made French
  performance worse in this recipe. Report: `whisper_english_only_report.txt`.
- **A013:** Compare the CaFE-only French linear head with two joint
  CaFE–Oréau heads, one unweighted and one with equal total loss weight
  per corpus. Reuse the frozen A012 representation and C=0.1. Oréau uses
  five fixed speaker-disjoint splits with four classes in each. Score all
  heads on the same CaFE development clips and report Oréau out-of-fold
  UR separately. The five Oréau fits per CaFE fold share its dev
  speakers, so their scores do not count as independent CaFE folds.
- **A013 local outcome:** CaFE-only, joint unweighted, and joint
  equal-corpus loss scored 75.42%, 77.00%, and 76.92% on CaFE dev and
  48.58%, 93.36%, and 94.06% on Oréau speaker-out-of-fold UR. The
  unweighted CaFE effect was +1.58 points [−0.83, +4.17] with a
  descriptive paired fold bootstrap. All three heads use the same Metal
  feature extraction. The local CaFE-only control differs from the
  archived CUDA control by one correct prediction on fold 4. Strong
  Oréau transfer does not establish a gain for CaFE. Superseded by the
  Kaggle run below: the local MPS run used fp16 autocast and is not
  comparable, so its report was removed.
- **A013 Kaggle outcome:** CUDA reproduced the historical CaFE-only
  development scores on all five folds. CaFE-only, joint unweighted,
  and joint equal-corpus loss scored 75.62%, 76.88%, and 76.96% on
  CaFE dev, respectively, and 48.51%, 94.90%, and 95.17% on Oréau
  speaker-out-of-fold UR. The equal-corpus CaFE change was +1.33
  points [−0.67, +3.25], with gains in three folds, a tie in one, and
  a decline in one. Report: `joint_french_teacher_report.txt`.
- **B026 controlled contrast:** Keep B027's English KD and French CE.
  Add a French-only cosine feature term at beta=1, averaged over the
  whole batch, with a train-only projector dropped at inference. Use
  standardized frozen Whisper features from the original CaFE training
  rows only. Compare with B027 and B024 on their paired folds. The
  primary question is whether the features improve French UR over
  B027. B024 provides the French logit alternative. A positive result
  would motivate testing a within-class shuffled-feature control.
- **B026 outcome:** All ten matched Kaggle runs scored 64.01% EN,
  60.00% FR, 62.01% bilingual UR, and 63.16% clip accuracy. Adding
  French feature matching versus B027 changed French UR by −0.42
  points [−2.60, +1.56] and bilingual UR by −0.03 [−0.87, +0.85].
  French UR was −4.58 points [−7.61, −1.15] versus B024. This feature
  recipe did not recover the French loss, so the planned shuffled-target
  control is not needed to explain a gain. Report:
  `whisper_french_features_report.txt`.

### B028 — French-only Whisper logit distillation

- Add the French-only cell to the B022/B024/B027 supervision factorial.
  Train on Kaggle using B024's exact archive, rows, target cache, batch
  order, updates, folds and seeds. Set `KD_TEACHERS=fr` so English clips
  use full human-label CE. Evaluate equal-language test UR, English and
  French UR, clip accuracy and macro-F1.
- The main explanatory contrasts are French-only versus human labels,
  both-language KD versus English-only, and the paired difference
  between those effects. Report the bilingual mean against labels and
  fold-level French effects. All choices were registered before B028
  training or test scores.
- All ten Kaggle runs completed with B024-matched fold/seed pairs,
  cache fingerprints, settings and updates. French-only KD scored
  62.07% EN UR, 65.10% FR UR, 63.59% bilingual UR, and 61.54% accuracy.
  Against labels alone the French UR change was −2.29 points
  [−5.94, +0.83], and the bilingual mean change was −1.18
  [−2.92, +0.41]. Adding French KD when English KD was already active
  raised French UR by +4.17 [+0.31, +7.92]. The French interaction was
  +6.46 points [+1.25, +11.67]. Human labels had the highest bilingual
  mean UR among the four arms. Both-language KD had the highest clip
  accuracy and macro-F1. Report: `whisper_french_only_report.txt`.

## Needs human
