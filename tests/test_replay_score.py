"""chrome-extension/tools/replay/score.py: the Phase 4 scoring rules on a hand-made run."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("replay_score", ROOT / "chrome-extension/tools/replay/score.py")
score_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score_mod)

A, N = [0.8, 0.1, 0.05, 0.05], [0.05, 0.1, 0.8, 0.05]


def test_score_rules(tmp_path):
    segs = [{"kind": "silence", "start": 0, "end": 2},
            {"id": 0, "kind": "speech", "start": 2, "end": 8, "label": "anger", "language": "EN"},
            {"kind": "silence", "start": 8, "end": 12},
            {"id": 1, "kind": "music", "start": 12, "end": 20, "label": None},
            {"kind": "silence", "start": 20, "end": 24},
            {"id": 2, "kind": "speech", "start": 24, "end": 30, "label": "neutral", "language": "FR"}]
    (tmp_path / "truth.json").write_text(json.dumps({"duration": 30, "checkpoint": "m.pth", "segments": segs}))
    (tmp_path / "offline.json").write_text(json.dumps([
        {"id": 0, "label": "anger", "language": "EN", "probs": A},
        {"id": 2, "label": "neutral", "language": "FR", "probs": A}]))   # offline gets clip 2 wrong
    off = 1.0  # session time = track time + 1
    w = lambda s, e, state, label=None, raw=None: {"start": s + off, "end": e + off, "state": state,
                                                   "label": label, "raw": raw, "smoothed": raw}
    entries = [w(2, 8, "uncertain", None, A), w(3, 9, "emotion", "anger", A),
               w(13, 19, "emotion", "neutral", N),          # inside music: a false speech detection
               w(14, 20, "skipped"),
               w(24, 30, "emotion", "neutral", N)]
    model = {"model": {"checkpoint": "m.pth"}}
    (tmp_path / "entries.json").write_text(json.dumps({"offset": off, "entries": entries, "model": model}))
    r = score_mod.score(tmp_path)
    assert r["clips_with_model_windows"] == 2
    assert r["UR_replay"] == 1.0 and r["UR_offline_same_clips"] == 0.5 and r["UR_gap_pp"] == -50.0
    assert r["coverage"] == round(2 / 3, 4) and r["displayed_accuracy"] == 1.0
    assert r["false_speech"]["music"] == {"rate": 0.5, "windows": 2}
    assert r["skipped_windows"] == 1
    assert r["label_delay_s"]["median"] == 6.5  # 7 s (clip 0) and 6 s (clip 2)
    assert r["run"]["checkpoint_match"] is True and r["clips_missing"] == 0


def _write(tmp_path, offline_probs, entries, ran="m.pth"):
    segs = [{"id": 0, "kind": "speech", "start": 0, "end": 6, "label": "anger", "language": "EN"},
            {"kind": "silence", "start": 6, "end": 10},
            {"id": 1, "kind": "speech", "start": 10, "end": 16, "label": "neutral", "language": "EN"}]
    (tmp_path / "truth.json").write_text(json.dumps({"duration": 16, "checkpoint": "m.pth", "segments": segs}))
    (tmp_path / "offline.json").write_text(json.dumps([
        {"id": 0, "label": "anger", "language": "EN", "probs": offline_probs[0]},
        {"id": 1, "label": "neutral", "language": "EN", "probs": offline_probs[1]}]))
    (tmp_path / "entries.json").write_text(json.dumps(
        {"offset": 0, "entries": entries, "model": {"model": {"checkpoint": ran}}}))


def test_verdict_fails_on_missing_clips_or_wrong_checkpoint(tmp_path):
    ok = {"start": 0, "end": 6, "state": "emotion", "label": "anger", "raw": A, "smoothed": A}
    _write(tmp_path, [A, N], [ok])                      # clip 1 never produced model output
    r = score_mod.score(tmp_path)
    assert r["UR_gap_within_2pp"] is True and r["clips_missing"] == 1 and r["within_target"] is False
    both = [ok, {"start": 10, "end": 16, "state": "emotion", "label": "neutral", "raw": N, "smoothed": N}]
    _write(tmp_path, [A, N], both, ran="other.pth")     # all clips scored, but Chrome ran another model
    r = score_mod.score(tmp_path)
    assert r["clips_missing"] == 0 and r["run"]["checkpoint_match"] is False and r["within_target"] is False
    _write(tmp_path, [A, N], both)
    assert score_mod.score(tmp_path)["within_target"] is True and r["label_delay_s"]["clips_never_shown"] == 0
