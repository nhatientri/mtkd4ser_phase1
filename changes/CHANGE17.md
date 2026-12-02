# Change Summary (CHANGE 17): Chrome extension v0.2 (side panel, trimmed windows, calibration, ONNX export)

This doesn't change training. `main.py`, run names, caches and results JSONs are untouched. The design brief, with its goals, non-goals and open questions, is in `chrome-extension/DESIGN.md`.

## Why

v0.1 showed the label for the latest 4 s window in a popup. The label flickered, the popup closed when you clicked the page, there was no history, the model never said it was unsure, and v0.1 fed the model windows full of silence. Measuring that last problem changed the design (see "Window measurements").

## What

- **Side panel UI** (`sidepanel.*`; the popup is removed). It shows:
  - the smoothed current label with its 4 bars
  - a timeline with one cell per window (emotion colour, hatched for uncertain, dim for no speech)
  - the share of speech per emotion
  - CSV/SRT export of labels and scores, never audio; times are session time
  - model info and a persistent disclaimer

  The offscreen document pushes each result to the panel; the panel no longer polls. The toolbar badge shows the emotion's colour and abbreviation.
- **Pipeline** (`offscreen.js`):
  1. `pcm.js` posts a **6 s window every 2 s**, at the native rate, so playback isn't downsampled.
  2. `resample.js` converts it to 16 kHz with a windowed-sinc kernel table (about 17 ms per window).
  3. `vad.js` ports the frame-energy rule of `inference.speech_segments`, requires ≥ 1 s of speech, and returns the padded span from the first to the last speech run.
  4. **Only that span goes to the model.**
  5. The scores get a temperature-scaled softmax, then an EMA (α = 0.4) and hysteresis (a new label must lead for 2 windows) (`smoothing.js`).
     The display says "Uncertain" when the **newest window's** calibrated top probability is below the threshold, or while a label switch is pending.
     The threshold is fitted per window, so it is tested per window. Testing it on the EMA would lower coverage, because averaging disagreeing windows lowers the top probability.
     Windows that arrive while a request is running are skipped, speech or not, so results are always recorded in time order.
  6. The raw per-window probabilities are kept in the timeline, next to the smoothed ones.
- **Server** (`serve_extension.py`):
  - `/predict` also returns unrounded `log_probs`. Softmax is shift-invariant, so temperature scaling them is the same as scaling the logits.
  - `/health` returns the labels, model info, temperature, threshold and whether the model is calibrated, read from `<checkpoint stem>_meta.json` (or `--meta`).
  - `MAX_SECONDS` goes from 5 to 8. The security checks are unchanged.
- **`export_extension_model.py`:**
  - `--calibrate` fits T by NLL on the checkpoint's **own dev split**, never test. Clips are centre-cropped to ≤ 6 s and never padded, to match what the extension sends. It also picks the abstain threshold for a target coverage (default 80%), prints ECE and a risk–coverage table, and writes the meta file.
  - `--onnx` / `--int8` export a dynamic-length graph with `SERModel`'s normalisation inside it, check onnxruntime parity against PyTorch (fp32: max |Δp| < 1e-3; int8: top-1 agreement ≥ 98%), and write `fixtures.json` for a browser self-test.

## Window measurements (`cv_f1_MTKD.pth`, S1/F1 dev, 565 clips)

| Model input | Dev UR |
|---|---|
| Whole clip (training/eval condition) | 67.9 |
| 4 s, zero-padded/cropped (≈ v0.1: a ≤ 8 s window was sent whole, silence included) | 57.3 |
| 4 s, padded with −60 dB noise | 60.2 |
| 4 s, cropped, never padded | 64.7 |
| **6 s, cropped, never padded (chosen)** | **67.2** |
| 8 s, cropped, never padded | 67.9 |

For short clips padded to 4 s, accuracy fell from 66% to 48%. This is one fold and one seed. The padding effect (about 10 pp) is far above noise. The 6 s vs 8 s difference (0.7 pp) is not, so 6 s was chosen for its 2 s lower latency.

## Calibration (same checkpoint and dev split, ≤ 6 s crops)

T = 2.21: the model is overconfident. ECE goes from 0.215 to 0.045 and NLL from 1.134 to 0.824. The threshold for 80% coverage is 0.577.

| Coverage | Accuracy | UR |
|---|---|---|
| 100% | 68.3% | 67.2% |
| 80% | 75.9% | 74.5% |
| 60% | 79.7% | 78.7% |

**Caveats:**
- Dev clips are whole utterances, while the extension sends VAD-trimmed spans that can be cut mid-word or mix speakers. Pending label switches also show "Uncertain". So the real abstain rate on tab audio will differ from 20% and needs measuring.
- Dev is also the split used to pick this checkpoint's epoch, so these numbers are slightly optimistic.
- Measuring on real tab audio is Phase 4.

## In-browser backend (Phase 0 trial → Phase 3)

- **Export** (`--onnx`): dynamo exporter, opset 18, dynamic length 1–8 s, saved as one self-contained file (95 MB fp32).
  - HuBERT's weight-norm parametrisation on the positional conv is folded into plain weights first (`bake_parametrizations`). It must be done in place: a deepcopy shares the generated `ParametrizedConv1d` class, and removing the parametrisation from the copy breaks the original.
  - Parity with PyTorch on 300 dev windows: max |Δp| = 8e-6.
- **int8:** quantising every op (the convolutional feature encoder included) broke the model: top-1 agreement 53%, dev UR 65.6 → 44.8. Quantising only the MatMuls (per-channel uint8) gives 99.7% agreement and dev UR 68.4 vs 68.7 at 51 MB, so that is the recipe.
- **Chrome 158 on an Apple M1** (`selftest.html`, driven by puppeteer-core with a throwaway profile), times for one 6 s window:

  | Backend | Model | Load | Median / p95 |
  |---|---|---|---|
  | WASM ×1 | int8 | 636 ms | 1193 / 1445 ms |
  | WASM ×1 | fp32 | 518 ms | 1223 / 1244 ms |
  | WASM ×4 | int8 | 276 ms | 581 / 607 ms |
  | **WASM ×4** | **fp32** | 316 ms | **462 / 475 ms** |
  | WebGPU | fp32 | n/a | fails: ScatterND kernel with a zero-sized tensor |

  WASM threads need cross-origin isolation (manifest COOP/COEP keys). The CSP adds `'wasm-unsafe-eval'`.
- **Cross-origin isolation breaks tab capture.**
  - The automated tab test (below) found that with COOP + COEP (`require-corp` or `credentialless`), `getUserMedia` for the tab fails in the offscreen document with "Error starting tab capture".
  - With either header alone, the page isn't isolated, so capture works but there are no threads.
  - The manifest headers apply to every extension page, so the extension ships **without** isolation and runs **single-threaded WASM, fp32**: about 1.2 s per 6 s window, p95 1.24 s. That was measured on **one setup** (Apple M1, Chrome 158).
  - **That misses the 1 s gate but stays under the 2 s hop.** Windows that arrive while the model is still busy are skipped and recorded as "skipped" (shown in the timeline and the CSV). At ~1.2 s per window that should be rare on this machine, but it's possible on slower ones or during the first load. It adds about 1.2 s to the time from speech to label.
  - fp32 is the default because it is exact and, single-threaded, as fast as int8 (1223 vs 1193 ms median, p95 1244 vs 1445 ms). The local server stays as the faster option.
- **The in-browser backend is now the default.** The panel has a "Model runs" setting (in this browser, or the local Python server), stored in `chrome.storage.local` and passed to the offscreen document with Start. The browser model is loaded once and reused across sessions.
- **End-to-end in the real offscreen document** (measured while isolation was still on): each of the 8 dev fixtures is upsampled to 48 kHz, placed in 6 s of silence, then resampled, gated, trimmed and run through ONNX. All 8 give the same top-1 as PyTorch. Prep takes ~35 ms and the model 314–636 ms per window. The panel rendered a pushed session with no page errors.
- **Setup** (one time; outputs gitignored):
  - `python export_extension_model.py --calibrate --onnx`
  - `cd chrome-extension && npm install --no-save onnxruntime-web@1.31.1 && npm run vendor`

## Automated tab test (real capture)

**Setup.** puppeteer-core drives the user's Chrome 158 in a visible window, with a temporary profile and the audio played aloud. Muting with `--mute-audio` makes the capture silent, and headless Chrome captures silence too.
- The test page plays a 99.5 s track: 8 segments of dev clips (EN/FR, all 4 emotions, two clips each), separated by 3 s of silence.
- `page.triggerExtensionAction` opens the side panel.
- The real "Start analysis" button is clicked, with the in-browser backend.

**Limit.** A DevTools-triggered action is not a user gesture, so it doesn't grant activeTab. The test passes `--allowlisted-extension-id`, a Chrome testing switch that skips that check. So the grant from a real toolbar click is the one step not covered.

**Results.**
- Capture started and playback continued.
- 51 windows were analysed, with no page errors.
- Silence between segments showed as No speech.
- Labels followed the segments: Neutral → Anger → Sadness → Happiness → Neutral → …

**Scores** (34 windows lying mostly inside one segment):
- Raw per-window accuracy: 25/34.
- Displayed-label accuracy: 17/23, with 11 windows "Uncertain" (abstained or switch pending).
- These are dev clips, the split used to calibrate, so the numbers are optimistic.

**Errors seen:**
- FR anger read as happiness for its first windows.
- EN sadness read as happiness.
- The displayed label lags a change by about 2–4 s (hysteresis plus the 6 s window).

## Phase 4 protocol and first dev replay

- **Protocol:** `chrome-extension/EVALUATION.md`, written before the run. It covers the manual real-click acceptance check, metrics and scoring rules, a power note (a 2 pp UR gap can't be resolved with 40–120 clips, so paired agreement is the primary parity metric), predictions, and the decisions they trigger.
- **Harness:** `chrome-extension/tools/replay/` (`build_track.py` → `replay.mjs` → `score.py`), tested by `tests/test_replay_score.py`.
- **Dev replay 1 results:**
  - Agreement with offline was 82.5%.
  - UR went from 77.5 offline to 62.5 replayed.
  - Coverage was 49%.
  - False speech on music was 100%.
  - 0 windows were skipped.
- **Diagnosis:** windows that contain a whole clip agree with offline 92% of the time; windows with part of a clip, 72%. So the cost is the sliding window, not the capture or inference path. The next candidate is utterance segmentation. Details are in EVALUATION.md §6.
- **Review follow-ups:**
  - Skipped windows are now recorded as `skipped`.
  - `/predict` requires an Origin, and `serve_extension.py --extension-id` pins one extension.
  - The docs no longer claim that every window is analysed, and the 1.2 s figure is labelled as one setup.

## Real-gesture acceptance test (bug found and fixed)

- **New shortcut:** the extension's action now has a keyboard shortcut, Alt/Option+Shift+E (manifest `commands._execute_action`).
- **The test:** `tools/replay/acceptance.mjs` sends it as an OS-level keystroke, which is a genuine user gesture, and runs the six checks in EVALUATION.md §1 without Chrome testing switches.
- **Bug:** with `openPanelOnActionClick: true`, the gesture opened the panel without granting activeTab, so capture failed. v0.1's popup didn't have this problem. It was introduced by the move to the side panel, and the earlier automated runs hid it behind `--allowlisted-extension-id`.
- **Fix:** `background.js` handles `action.onClicked`, which carries the grant, and opens the panel with `sidePanel.open({windowId})` inside the gesture.
- **After the fix, 8/8 pass:**
  - shortcut registered
  - gesture grants activeTab
  - capture starts while playback continues
  - capture stays on its tab when another tab is in front
  - Stop, then CSV (one row per window) and SRT
  - closing the captured tab gives a clear note and keeps the timeline exportable
  - server selected but not running gives a clear message
  - no panel errors

## Second external review (all four findings valid, fixed)

1. **Skipped windows erased subtitles.** A window skipped while the model was busy was recorded before the in-flight result for the earlier window. The result was then appended after the skip, the CSV came out of order, and `toSRT` dropped the valid cue.
   - Fix: `Timeline.add` and the panel insert entries in window-end order (`insertByEnd`).
   - Covered by a Node test, plus a headless panel check of the same sequence.
2. **Stale estimate looked current.** During a skip, the panel now says "Model catching up: this is the last estimate, not the latest audio", and the legend has "Skipped (model busy)".
3. **The scorer could pass with missing results or the wrong model.**
   - `within_target` now also needs every clip to have produced model output, and the checkpoint Chrome ran (from `entries.json`) to match the track's.
   - The report shows `clips_missing`, `checkpoint_expected`, `checkpoint_ran` and `checkpoint_match`.
   - Tested in `tests/test_replay_score.py`.
4. **`acceptance.mjs` could print FAIL and still succeed.** It now exits nonzero when any check fails or the run crashes.

One intermittent failure was seen in 1 of 6 runs of the extension-related pytest files, right after a headless Chrome run. It didn't reproduce in 5 more runs, and the failing test wasn't captured.

## Not done yet

- **Manual check (optional):** a mouse click on the toolbar icon. The keystroke test covers the same `action.onClicked` path.
- **Phase 4:** replay held-out clips through a real tab, a hand-labelled set of real web clips, and flips per minute.
- **Optional:** a learned VAD, a language-ID warning, a Native Messaging launcher (less needed now that the server is optional), and WebGPU once onnxruntime-web handles this graph.

## Tests

- `tests/test_serve_extension.py`: `log_probs`, `/health` calibration and model fields.
- Reviewed by the `ml-reviewer` agent. It found out-of-order results with a slow server, the abstain rule applied to the EMA, a held label shown as confident while another class led, and `--onnx` resetting the calibration. All four are fixed, with Node tests for the first three.
- `tests/test_export_extension_model.py`:
  - temperature recovery
  - coverage threshold
  - crop-without-padding
  - weight-norm fold
  - ONNX round trip with int8 (skipped without onnxruntime)
- `chrome-extension/selftest.html?provider=wasm&threads=4&model=model.onnx`: in-browser parity and latency, one configuration per page load.
- `chrome-extension/tests/*.test.mjs` (`npm test`, Node ≥ 20, no dependencies):
  - resampler frequency and anti-aliasing
  - speech gate (silence, clicks, minimum speech, trim bounds)
  - softmax/temperature, EMA, hysteresis, abstain and reset
  - timeline summary and CSV/SRT
  - server predictor request format and errors
