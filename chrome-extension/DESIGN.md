# Speech Emotion in Chrome: design brief (v0.2)

Status: Phases 0–3 built and checked in Chrome as of 2026-12-02, including an automated test with real tab capture. In-browser inference is the default. Phase 4 (evaluation on real web audio) is next. This brief merges three earlier drafts. Reviewers: please push back on the **open questions** at the end.

## 1. What it is

A Chrome extension that listens to the current tab's audio (a video, a podcast) and shows a live estimate of the speaker's emotion: **anger, happiness, neutral or sadness**. The model is a small multilingual student (DistilHuBERT, about 23M parameters) distilled from English and French teachers. It works on **English and French speech only**.

**Goals**
- A steady, readable estimate next to the video, updated every ~2 s.
- Audio stays on the user's machine. Nothing is uploaded or stored.
- Honest output: calibrated confidence, plus "Uncertain" and "No speech" states.
- A session timeline that can be exported.

**Non-goals**
- Speaker identification, transcription, languages other than EN/FR, or more than 4 classes.
- Any judgement about real people (hiring, health, monitoring meetings). This is a research demo.
- The Chrome Web Store.

**Expectations.** Held-out unweighted recall is about **65%** (EN ≈ 62–64%, FR ≈ 65–67%) on *acted* studio speech (IEMOCAP, CaFE). Real tab audio (music beds, compression, several speakers) will do worse. Note that a student trained on human labels alone scores the same as the best distilled student, so the brief makes no claim that distillation makes the extension more accurate.

## 2. Architecture

```
tab audio (tabCapture → offscreen document, native rate, playback untouched)
  → AudioWorklet: 6 s window every 2 s
  → resample to 16 kHz (windowed sinc, ~17 ms per window)
  → speech gate: energy rule, ≥ 1 s of speech, else "No speech"
  → trim to the speech span (first to last speech run, ±0.25 s)
  → Predictor: ONNX in the browser (default, single-threaded WASM) | local Python server
  → softmax(scores / T) → EMA (α 0.4) → hysteresis (2 windows)
  → "Uncertain" if the newest window's top probability < threshold, or a label switch is pending
  → side panel (now / timeline / summary / export) + coloured toolbar badge
```

### Why trim, and why 6 s (measured)
Dev UR for one checkpoint, one fold, 565 clips:

| Model input | Dev UR |
|---|---|
| Whole clip (how the model was trained and evaluated) | 67.9 |
| 4 s window with silence padding (≈ v0.1) | 57.3 |
| 4 s, trimmed to the speech | 64.7 |
| **6 s, trimmed (chosen)** | **67.2** |
| 8 s, trimmed | 67.9 |

Padding with silence costs about 10 pp, far above noise. 6 s vs 8 s is within noise, and 6 s gives the label 2 s sooner.

### Calibration (dev split only)
The model is overconfident: the fitted temperature is **T = 2.2**, and ECE drops from 0.22 to 0.04. The "Uncertain" threshold (0.58) is set so 80% of dev windows get a label. On the labelled windows, dev UR rises from 67% to 75%. The threshold is tested on each window's own calibrated probabilities, as it was fitted; testing it on the EMA would abstain far more often. Tab audio differs from dev clips, so the real abstain rate still has to be measured.

### Two inference backends, one interface
`predict(16 kHz audio) → scores` (logits or log-probabilities, so the temperature applies to either).

| | In the browser (default) | Local server (option) |
|---|---|---|
| How | ONNX export (normalisation inside the graph, dynamic length) run with onnxruntime-web, single-threaded WASM | Python + PyTorch on 127.0.0.1. Accepts loopback requests with a `chrome-extension://` Origin and a custom header. `/predict` needs an Origin. Any extension is accepted unless `--extension-id` pins one. Other local processes can always reach loopback. |
| Setup | None for users (the model ships with the extension) | Run a Python command |
| Model swap | Exported models only | Any checkpoint |

Phase 0 results (Chrome 158, Apple M1, one 6 s window):
- **WASM ×4, fp32:** median 462 ms, p95 475 ms, parity |Δp| ≈ 1e-7. Would pass the ≤ 1 s gate, but threads need cross-origin isolation (COOP/COEP), and **that makes tab capture fail in the offscreen document**. So the extension can't use threads.
- **WASM ×1, fp32 (shipped):** median 1.22 s, p95 1.24 s, measured on one setup (M1, Chrome 158). Over the gate, but under the 2 s hop. Windows that arrive while the model is still busy are skipped and recorded as "skipped" (shown in the timeline and the CSV). At ~1.2 s per window that should be rare on this machine, but it's possible on slower ones or during the first load. It adds ~1.2 s before the label updates.
- **int8:** quantising only the MatMuls keeps 99.7% top-1 agreement at 51 MB. Single-threaded it is no faster than fp32, so fp32 (exact) is the default.

Automated tab test: real capture of a 99.5 s track of labelled dev clips, the in-browser backend, played aloud.
- Raw per-window accuracy 25/34; displayed label 17/23, with 11 windows "Uncertain".
- Silence showed as No speech, and there were no errors.
- The displayed label lags a change by ~2–4 s.
- The only step it can't cover is the activeTab grant from a real toolbar click. That needs a human click, so the test used a Chrome testing switch instead.
- **WebGPU** currently fails on this graph in onnxruntime-web (a ScatterND kernel with a zero-sized tensor).

### UI
- **Side panel** (not a popup, so it stays open):
  - **Now:** the smoothed label and 4 bars.
  - **Timeline:** one cell per window, coloured by emotion, hatched for uncertain, dim for no speech. Hovering a cell shows that window's raw output.
  - **Share of speech** per emotion.
  - **Export:** CSV with raw and smoothed probabilities, and SRT. Times are seconds since Start, not video time.
  - Model and calibration status.
- **Persistent disclaimer:** "Experimental · trained on acted English/French speech · often wrong · processed on this computer".
- **Toolbar badge** in the emotion's colour (ANG/HAP/NEU/SAD, "?" when uncertain).

### Privacy
- No audio is stored or exported.
- History lives in memory until the next session.
- The in-browser mode makes no network calls.
- Permissions: `tabCapture`, `offscreen`, `sidePanel`, `activeTab`, plus host access to `127.0.0.1` only.

## 3. Phases

| Phase | Content | Status |
|---|---|---|
| 0 | ONNX export, parity tests, browser latency trial | Done: WASM ×4 would pass, but isolation breaks capture; shipped single-threaded (~1.2 s per window) |
| 1 | Side panel, sliding windows, trimming gate, smoothing, timeline, export, push updates, badge | Built; tested in Chrome with real tab capture; the real toolbar click still needs a manual check |
| 2 | Temperature and abstain threshold from dev | Done (numbers above) |
| 3 | In-browser backend behind the same interface | Done; it is the default |
| 4 | Tab-replay of held-out clips (target: within 2 pp of offline UR), a small hand-labelled set of real web clips, flips per minute before/after smoothing | To do |
| 5 | Native Messaging launcher, learned VAD (Silero), language-ID warning | Optional |

## 4. Open questions for reviewers

1. Single-threaded WASM needs ~1.2 s per 6 s window on an M1, with a 2 s hop. How should it degrade on slower machines: a longer hop, a shorter window, the int8 model, or fall back to the server? Is there a way to get WASM threads without cross-origin isolation breaking tab capture (for example, capture in one context and inference in another)?
2. Are EMA plus hysteresis enough against flicker, or is a small temporal model over window embeddings (or an HMM over labels) worth it?
3. Calibration uses whole dev utterances, but the extension sees VAD-trimmed spans from a continuous stream. Should T and the threshold be refitted on sliding windows over concatenated dev audio?
4. Would per-class thresholds or conformal prediction sets ("anger or neutral") be more useful than one "Uncertain" state?
5. The energy gate passes steady music. Is a learned VAD worth its cost, and should "music" be its own state?
6. Is 4-class acted-speech SER useful enough on real web audio to show live at all? What wording avoids overclaiming?
7. Are there MV3 pitfalls with tabCapture + offscreen + side panel (service-worker suspension, tab switches, DRM audio that captures as silence)?
8. Ethics: is labelling the emotion of the person on screen acceptable, and what cues (wording, consent, an always-visible "listening" state) are needed?
