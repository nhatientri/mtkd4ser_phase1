# Change Summary (CHANGE 10): Emotion from a video (inference pipeline)

New files only, plus one test helper fix. Training, checkpoints and results are unchanged.

## What

`predict_video.py <file>` (repo root, beside `main.py`) prints which emotion the speech in a video or audio file carries.

The pipeline lives in `mtkd4ser/inference.py` and runs in four steps:

1. **`load_audio`** decodes the first audio stream of anything ffmpeg reads (mp4, mov, mkv, webm, wav, mp3 …) to 16 kHz mono float32. It goes through an `ffmpeg … -f f32le -` pipe, so there are no new Python dependencies. A clear error is raised when ffmpeg or the audio stream is missing.
2. **`speech_segments`** is an energy-based speech detector:
   - A frame counts as speech when it is 12 dB above the quiet floor (10th percentile) and within 45 dB of the loudest frame.
   - Frames within 10 dB of the loudest always count. Without this cap, audio with no pauses found no speech at all, because the floor was speech too.
   - Nothing above −60 dBFS means no speech.
   - **Files of 8 s or less are one utterance.** If any sound lasts at least 0.08 s, the whole file is analysed. This is how the models were trained and tested: whole clips, quiet edges included.
     - It fixes "No speech found" on short dataset clips. The first fix only padded the detected stretches; 28 of the 1,085 IEMOCAP test clips were still rejected, because one-word replies like "yeah" or "okay" have a loud core of only 0.09–0.21 s. With this rule, all 1,085 EN and all 84 FR test clips are found.
   - **Longer files:** gaps under 0.4 s are bridged, and loud cores under 0.25 s are dropped as clicks.
     - Each piece is padded by 0.25 s on both sides, because word onsets and endings are quieter than their peak.
     - Speech longer than 8 s is split into equal pieces.
   - `fixed_segments` is the alternative: plain windows.
3. **`EmotionPredictor`** rebuilds the model from any checkpoint through `models.load_model_from_checkpoint` (its `model_config` gives the backbone). It runs padded batches with the attention mask, so `SERModel` normalises over the real samples only, as in training.
4. **The result** holds:
   - per segment: start, end, emotion, confidence, and the 4 probabilities;
   - overall: the duration-weighted mean of the probabilities, plus each emotion's share of the speech time.

   It is printed as a table, and saved with `--json` / `--csv` if asked.

**Default model:** `$MTKD_MODEL`, else `checkpoints/models/ckpt/cv_f1_MTKD.pth`. That is the fold-1 multilingual DistilHuBERT MTKD student from the cross-fold check (test UR_lang_mean 0.734; EN 0.655, FR 0.813), downloaded from the Kaggle kernel `mtkd4ser-cv-f1`.
- A path that is not a local file is tried as a W&B artifact. A failed lookup is reported, not raised.
- Hugging Face's load report is silenced: the "newly initialised" classifier weights it lists are immediately replaced by the checkpoint's.

## Subtitles

Each speech segment becomes one subtitle cue, shown while it plays, e.g. `0:06.7–0:12.4  Neutral (98%)`.
- **Format:** the time range and the confidence are in the text. The emotion word is coloured per emotion (anger `#FF6B5B`, happiness `#FFD166`, neutral `#E6E8EB`, sadness `#8AB4FF`), and the word is always written, so the colour is never the only cue.
- **`--srt <file>`:** `inference.to_srt` writes SubRip cues with `HH:MM:SS,mmm` times.
- **`--video-out <file.mp4>`:** `inference.write_subtitled_video` writes the MP4.
  - When ffmpeg has libass, the subtitles are burned into the picture: Arial bold, outlined, bottom centre, H.264 + AAC.
  - Without libass, it adds a soft `mov_text` track instead.
  - An audio-only input gets a plain 1280×720 dark picture.
  - **Audio with cover art** (MP3/M4A album or thumbnail art) uses that image as a still picture, scaled to 720p. ffprobe reports such art as a `video` stream flagged `attached_pic`. Treating it as video made the MP4 muxer fail ("Could not find tag for codec h264 … not supported in container"), found on a user's MP3. `inference.video_streams` now separates real video streams from cover art, and a real video that also carries art maps its actual video stream.
  - A failure while writing the video prints a short message instead of a traceback; the `.srt`, `.json` and `.csv` written before it are kept.
  - The `.srt` is written to a temp folder and the filter runs from there, so input paths with spaces or colons need no filter escaping.
- **`--subtitles`:** writes both outputs, as `<input name>_emotions.srt` and `<input name>_emotions.mp4`. `--no-time-in-subtitles` drops the time range from the text.

On the 37 s test video the subtitled MP4 kept the input's duration and streams. The frames at 0:09 and 0:22 show `0:06.7–0:12.4  Neutral (98%)` and `0:20.0–0:24.8  Happiness (100%)`.

## Output folder

Every output goes to `outputs/` at the repo root, whatever the current directory. Before this, `--subtitles` wrote next to the input, which put files inside `data/` for dataset clips.
- The folder is ignored by git and created when needed.
- `--out-dir`, or `$MTKD_OUT_DIR`, changes it.
- A bare name given to `--json`, `--csv`, `--srt` or `--video-out` goes into that folder. A path that names a folder is used as given, with `~` expanded.

## Check

A 37 s MP4 (H.264 + AAC) was built from 6 IEMOCAP session-1 clips, which the fold-1 model never trained on, with 1.2 s silences between them.
- All 6 segments were found, with boundaries within 0.3 s.
- All 6 emotions were right.
- It ran in 14 s on the M1 (MPS), mostly model loading.

That is one small sample. On all 1,085 IEMOCAP session-1 test clips (unseen speakers), the pipeline gives UR_en 0.670, against 0.655 measured at training time.
- The pipeline reproduces the model's evaluation.
- The small difference is batching: sorted by length here, so less padding reaches the convolutional front end.

## Tests

`tests/test_inference.py` covers:
- the segmenter: bursts found, a short blip dropped, gaps bridged, long speech split, and fixed windows;
- end to end (skipped without ffmpeg): a tiny random model and a generated MP4, run through `predict_video.main`, with the JSON and CSV checked.
- subtitles: SRT cue format; `--subtitles` on a video (cue count, MP4 streams); audio-only input to video; the soft-track fallback.

`tests/test_ark.py` builds from an explicit commit instead of the literal `HEAD`. An untracked file under `mtkd4ser/` no longer trips the runner's uncommitted-files guard inside the test.
