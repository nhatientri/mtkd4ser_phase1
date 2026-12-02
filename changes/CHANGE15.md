# Change Summary (CHANGE 15): unlabelled French transfer set (`--TRANSFER_FR`)

Opt-in. With the default `--TRANSFER_FR 0`, training, run names, teacher caches and results JSONs are unchanged. The hypothesis is B021 in `autoresearch/notes.md`, written before the run.

## Why

In-fold teachers mostly repeat the hard labels on the clips they were trained on (phase B, D001). Out-of-fold teachers are honest but confidently wrong (B013). So on labelled clips, KD has nothing to give that FT doesn't already have, and 22 variants confirmed MTKD ≈ FT. KD's structural edge is data **without** labels: there the teacher's prediction is the only signal FT can't use. French is the data-starved side, with 336 train clips from 8 CaFE speakers.

## What

- **Data:** `data.mls_french_segments` / `data.add_transfer_fr` download `french/9_hours-00000-of-00001.parquet` from `facebook/multilingual_librispeech`. That is MLS French, read audiobooks, about 2.2k clips, public, CC-BY 4.0. Its speakers are disjoint from CaFE.
  - The functions cut one random `TRANSFER_SEG_SEC`-second window from each of `TRANSFER_FR` randomly chosen clips (fixed seed, so the same segments every run).
  - The segments are appended to the prepared train split with `label = −1`, `language_id = FR`, and `idx` continuing after the last train row.
  - The split gets a deterministic fingerprint, so the teacher-logit cache is shared across runs.
  - `MTKD_TRANSFER_PARQUET` points at a local parquet instead, for offline tests.
- **Loss** (`distill.label_or_teacher_ce`, `pipeline.py`): labelled clips are unchanged. On an unlabelled clip, the CE term's target is the routed teachers' T = 1 distribution. With `--TRANSFER_TARGET hard` it is that distribution's top-1, a self-training control that separates "more data" from "soft labels". The clip then gets (1 − λ)·teacher-CE + λ·KD, like any labelled clip.
- **Metrics:** train metrics count labelled clips only. `teacher_diag.train.<teacher>.transfer_fr` reports the teachers' confidence and top-1 class shares on the transfer segments, so a teacher that labels everything "neutral" is visible.
- **Run name:** `_tfr<N>` (+ `h` for hard) is appended when `TRANSFER_FR > 0`.
- **Restrictions:** needs an FR teacher; doesn't combine with `--MIXUP`, `--KD_GATE` or OOF teachers (`main.py` raises).

## Tests

- `tests/test_distill.py::test_label_or_teacher_ce_uses_teacher_only_on_unlabelled_clips`
- The smoke test runs soft and hard transfer from a synthetic MLS-style parquet.
