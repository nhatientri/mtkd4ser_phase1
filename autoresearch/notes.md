# autoresearch notes

The memory of the search across sessions. Before each run, write the hypothesis. After each run, write what was learnt. Keep it short.

## Current best
- Phase A EN: — (baseline not run yet)
- Phase A FR: —
- Phase B: —

## Learnings
- 2026-10-23 S000_smoke (infra check, wav2vec2-base L2, EN S1, 3 min): works end-to-end on a Kaggle T4.
  - 60 s/epoch over 3965 clips, 2.7 GB peak memory, dev UR 0.594 after 3 epochs.
  - Overhead is about 5 min per job (boot, pip, model download, decode, dev evals). Wall time was 8.1 min.
  - Dev confusion: happiness is often predicted as neutral (54/166), and neutral splits toward happiness and sadness.
  - Infra fixes needed on the way: read-only /kaggle/input (MTKD_CACHE_DIR), and datasets 3.x vs new torchvision (VideoReader).

## Needs human
