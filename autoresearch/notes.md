# autoresearch notes

The memory of the search across sessions. Before each run, write the hypothesis. After each run, write what was learnt. Keep it short.

## Current best
- Phase A EN: 0.7796 dev UR (A001 baseline, 3-seed mean, sd 0.015). JSONs in runs/A001_baseline.
- Phase A FR: **0.8472** dev UR, WavLM-base-plus (A003 s42 + A004 s43/s44; mean of 0.833/0.833/0.875). Commit 5140199.
  - Previous: 0.7569 with wav2vec2-base (A001).
- Phase B: —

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

## Hypotheses
## Needs human
