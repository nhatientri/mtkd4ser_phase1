"""
End-to-end smoke test, fully offline (~1-2 min on CPU):
a tiny random wav2vec2 + synthetic EN/FR audio → FT teachers → KD → MTKD (all routings,
including a smaller 1-layer student) → evaluation-only → summarize_results.

    pytest -q tests/test_smoke.py
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_tiny_backbone(path):
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
    cfg = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        conv_dim=(32, 32, 32), conv_stride=(5, 4, 4), conv_kernel=(10, 8, 8),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
        classifier_proj_size=16, num_labels=4, mask_time_prob=0.0, layerdrop=0.0,
    )
    Wav2Vec2ForSequenceClassification(cfg).save_pretrained(path)
    Wav2Vec2FeatureExtractor(do_normalize=True, return_attention_mask=True).save_pretrained(path)


def _make_data(data_dir):
    """Synthetic Arrow datasets with the same layout export_to_hf_dataset.py produces."""
    import soundfile as sf
    from datasets import Audio, Dataset, DatasetDict

    rng = np.random.default_rng(0)
    wav_dir = os.path.join(data_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    def split(name, n, lang, speaker):
        paths, labels = [], []
        for i in range(n):
            label = i % 4
            dur = rng.uniform(0.4, 1.5)
            t = np.arange(int(16000 * dur)) / 16000
            x = 0.3 * np.sin(2 * np.pi * (150 + 100 * label) * t) + 0.05 * rng.standard_normal(len(t))
            p = os.path.join(wav_dir, f"{name}_{lang}_{i}.wav")
            sf.write(p, x.astype(np.float32), 16000)
            paths.append(p)
            labels.append(label)
        d = Dataset.from_dict({"audio": paths, "label": labels, "language_id": [lang] * n,
                               "speaker_id": [speaker] * n})
        return d.cast_column("audio", Audio(sampling_rate=16000))

    hf = os.path.join(data_dir, "hf_datasets")
    DatasetDict({"train": split("tr", 24, 0, "en_a"), "dev": split("dv", 8, 0, "en_b"),
                 "test": split("te", 8, 0, "en_c")}).save_to_disk(os.path.join(hf, "iemocap_session1"))
    DatasetDict({"train": split("tr", 16, 2, "fr_a"), "dev": split("dv", 8, 2, "fr_b"),
                 "test": split("te", 8, 2, "fr_c")}).save_to_disk(os.path.join(hf, "cafe"))


def _make_mls_parquet(root):
    """A tiny parquet laid out like MLS French (audio = {bytes: FLAC, path}, speaker_id), 8 clips of 0.3–1.2 s."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    rng = np.random.default_rng(1)
    audio = []
    for i in range(8):
        buf = io.BytesIO()
        sf.write(buf, (0.1 * rng.standard_normal(int(16000 * (0.3 + 0.12 * i)))).astype(np.float32), 16000,
                 format="FLAC")
        audio.append({"bytes": buf.getvalue(), "path": f"{i}.flac"})
    path = str(root / "mls_fr.parquet")
    pq.write_table(pa.table({"audio": audio, "speaker_id": [str(i % 3) for i in range(8)]}), path)
    return path


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("soundfile")
    root = tmp_path_factory.mktemp("smoke")
    backbone = str(root / "tiny-w2v2")
    _make_tiny_backbone(backbone)
    _make_data(str(root / "data"))
    e = dict(os.environ, MTKD_DATA_DIR=str(root / "data"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             CUDA_VISIBLE_DEVICES="")
    return {"root": root, "backbone": backbone, "save": str(root / "ckpt"), "env": e}


def _run(env, *args):
    cmd = [sys.executable, os.path.join(PROJECT, "main.py"), "--BACKBONE", env["backbone"],
           "--SAVE_DIR", env["save"], "--N_EPOCHS", "2", "--BATCH_SIZE", "4", "--NUM_WORKERS", "0",
           "--LEARNING_RATE", "1e-3", *args]
    r = subprocess.run(cmd, env=env["env"], cwd=PROJECT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + "\n" + r.stderr[-5000:]
    return r.stdout


def _results(env, name):
    with open(os.path.join(env["save"], "results", f"{name}.json")) as f:
        return json.load(f)


def test_pipeline_end_to_end(env):
    tag = os.path.basename(env["backbone"])
    _run(env, "--PARADIGM", "FT", "--LANGUAGE", "EN")
    _run(env, "--PARADIGM", "FT", "--LANGUAGE", "FR")
    en = os.path.join(env["save"], f"FT_Monolingual_EN_S1_{tag}_seed42.pth")
    fr = os.path.join(env["save"], f"FT_Monolingual_FR_F1_{tag}_seed42.pth")
    assert os.path.isfile(en) and os.path.isfile(fr)

    # multilingual FT baseline – per-language metrics present
    _run(env, "--PARADIGM", "FT", "--LINGUALITY", "Multilingual")
    r = _results(env, f"FT_Multilingual_ENFR_S1F1_{tag}_seed42")
    assert {"UR_en", "UR_fr", "UR_lang_mean"} <= set(r["test"])

    # single-teacher KD
    _run(env, "--PARADIGM", "KD", "--LINGUALITY", "Multilingual", "--TEACHER_CKPT", en)

    # MTKD, every routing, smaller (1-layer) student
    for routing in ("language", "uniform", "cosine", "confidence"):
        out = _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", routing,
                   "--NUM_LAYERS", "1", "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr, "--BALANCE_LANG", "1")
        assert "avg teacher weights" in out
        r = _results(env, f"MTKD_{routing}_Multilingual_ENFR_S1F1_{tag}-L1_seed42")
        assert r["params_total"] < _results(env, f"FT_Multilingual_ENFR_S1F1_{tag}_seed42")["params_total"]
        assert r["efficiency"]["avg_epoch_train_sec"] is not None

    # MFCC baseline student (CHANGE13): no download, plugs into FT and MTKD like any backbone
    _run(env, "--PARADIGM", "FT", "--LINGUALITY", "Multilingual", "--BACKBONE", "mfcc-cnn")
    _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", "language", "--BACKBONE", "mfcc-cnn",
         "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr)
    r = _results(env, "MTKD_language_Multilingual_ENFR_S1F1_mfcc-cnn_seed42")
    assert r["model_config"] == {"backbone": "mfcc-cnn", "num_layers": None}
    assert r["params_total"] < 1_000_000

    # a teacher from another fold has seen this run's test speakers → refused before data loading
    cmd = [sys.executable, os.path.join(PROJECT, "main.py"), "--BACKBONE", env["backbone"], "--SAVE_DIR", env["save"],
           "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--CAFE_FOLD", "2",
           "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr]
    r = subprocess.run(cmd, env=env["env"], cwd=PROJECT, capture_output=True, text=True)
    assert r.returncode != 0 and "was trained with CAFE_FOLD=1" in r.stderr, r.stderr[-3000:]

    # second run reuses the teacher cache; CHANGE14 teacher diagnostics on train (always) and dev (flag)
    out = _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", "language",
               "--NUM_LAYERS", "1", "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr, "--SEED", "7",
               "--TEACHER_DEV_DIAG", "1", "--SKIP_TEST", "1")
    assert "using cached logits" in out
    r = _results(env, f"MTKD_language_Multilingual_ENFR_S1F1_{tag}-L1_seed7")
    diag = r["teacher_diag"]
    assert {"en", "fr"} <= set(diag["train"]["en"]) and 0.0 <= diag["train"]["fr"]["fr"]["offlabel_T"] <= 1.0
    assert len(diag["dev"]["en"]["probs"]) == r["dev"]["n"] == len(r["dev_predictions"]["probs"])
    assert {"F1", "ECE", "NLL", "Brier", "ECE_fr"} <= set(r["dev"])
    # the dev teacher pass (a cache miss above) must not change training: same seed without it → same student
    _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", "language", "--NUM_LAYERS", "1",
         "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr, "--SEED", "7", "--SKIP_TEST", "1", "--RUN_NAME", "nodiag_run")
    plain = _results(env, "nodiag_run")
    assert "dev" not in plain["teacher_diag"]
    # KD from the EN teacher only (B014): runs, and an unknown teacher key fails fast
    _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", "language", "--NUM_LAYERS", "1",
         "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr, "--SKIP_TEST", "1", "--KD_TEACHERS", "en",
         "--RUN_NAME", "kd_en_only")
    assert _results(env, "kd_en_only")["config"]["KD_TEACHERS"] == "en"
    # label-gated KD (B015): runs and is recorded in the config
    _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", "language", "--NUM_LAYERS", "1",
         "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr, "--SKIP_TEST", "1", "--KD_GATE", "label",
         "--RUN_NAME", "kd_gate_label")
    assert _results(env, "kd_gate_label")["config"]["KD_GATE"] == "label"
    # mixup with online teachers (B017) and mixup FT
    _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", "language", "--NUM_LAYERS", "1",
         "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr, "--SKIP_TEST", "1", "--MIXUP", "1", "--RUN_NAME", "mix_mtkd")
    h = _results(env, "mix_mtkd")["history"]
    assert 0.25 <= h[-1]["train"]["t_conf"] <= 1.0 and h[-1]["train"]["loss_kd"] > 0
    _run(env, "--PARADIGM", "FT", "--LINGUALITY", "Multilingual", "--SKIP_TEST", "1", "--MIXUP", "1",
         "--RUN_NAME", "mix_ft")
    # unlabelled French transfer set (B021), from a synthetic MLS-style parquet instead of the Hub
    tenv = dict(env, env=dict(env["env"], MTKD_TRANSFER_PARQUET=_make_mls_parquet(env["root"])))
    for target in ("soft", "hard"):
        _run(tenv, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--ROUTING", "language", "--NUM_LAYERS", "1",
             "--TEACHER_EN_CKPT", en, "--TEACHER_FR_CKPT", fr, "--SKIP_TEST", "1", "--TRANSFER_FR", "6",
             "--TRANSFER_SEG_SEC", "0.5", "--TRANSFER_TARGET", target, "--RUN_NAME", f"transfer_{target}")
        tres = _results(env, f"transfer_{target}")
        assert tres["history"][-1]["train"]["n_samples"] == 24 + 16 + 6
        tr = tres["teacher_diag"]["train"]["fr"]
        assert tr["transfer_fr"]["n"] == 6 and tr["fr"]["n"] == 16 and abs(sum(tr["transfer_fr"]["top1_share"]) - 1) < 1e-6
    assert plain["dev_predictions"]["probs"] == r["dev_predictions"]["probs"]

    # evaluation only (architecture rebuilt from the checkpoint's model_config)
    student = os.path.join(env["save"], f"MTKD_language_Multilingual_ENFR_S1F1_{tag}-L1_seed42.pth")
    out = _run(env, "--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--TRAINING", "0",
               "--STUDENT_CKPT", student)
    assert "=== TEST" in out

    # fixed time budget (autoresearch): stops on the clock, not N_EPOCHS
    out = _run(env, "--PARADIGM", "FT", "--LANGUAGE", "FR", "--RUN_NAME", "budget_run",
               "--TIME_BUDGET_MIN", "0.0005", "--N_EPOCHS", "50", "--PATIENCE", "50")
    assert "Time budget of" in out
    budget = _results(env, "budget_run")
    assert budget["efficiency"]["epochs_run"] < 50
    # resuming a run whose budget is used up trains nothing and keeps its history
    out = _run(env, "--PARADIGM", "FT", "--LANGUAGE", "FR", "--RUN_NAME", "budget_run",
               "--TIME_BUDGET_MIN", "0.0005", "--N_EPOCHS", "50", "--PATIENCE", "50", "--RESUME", "1")
    assert "already used; no further training" in out
    again = _results(env, "budget_run")
    assert again["efficiency"]["epochs_run"] == budget["efficiency"]["epochs_run"]
    assert again["history"] == budget["history"]

    # resume continues the epoch history (checkpoints carry history and train_sec)
    _run(env, "--PARADIGM", "FT", "--LANGUAGE", "FR", "--RUN_NAME", "resume_run", "--N_EPOCHS", "2",
         "--PATIENCE", "50", "--SKIP_TEST", "1")
    _run(env, "--PARADIGM", "FT", "--LANGUAGE", "FR", "--RUN_NAME", "resume_run", "--N_EPOCHS", "3",
         "--PATIENCE", "50", "--SKIP_TEST", "1", "--RESUME", "1")
    r = _results(env, "resume_run")
    assert [h["epoch"] for h in r["history"]] == [1, 2, 3] and r["efficiency"]["epochs_run"] == 3

    # autoresearch mode: dev metrics + per-epoch history, the test split is never evaluated
    out = _run(env, "--PARADIGM", "FT", "--LANGUAGE", "FR", "--RUN_NAME", "skip_test_run",
               "--N_EPOCHS", "2", "--SKIP_TEST", "1")
    assert "=== TEST" not in out and "=== DEV" in out
    r = _results(env, "skip_test_run")
    assert "test" not in r and "UR" in r["dev"] and len(r["history"]) == 2
    assert len(r["dev_predictions"]["y_pred"]) == r["dev"]["n"]

    # resume of a finished run → no training, just test
    _run(env, "--PARADIGM", "FT", "--LANGUAGE", "EN", "--RESUME", "1")

    r = subprocess.run([sys.executable, os.path.join(PROJECT, "summarize_results.py"), "--SAVE_DIR", env["save"],
                        "--group"], capture_output=True, text=True, cwd=PROJECT)
    assert r.returncode == 0, r.stderr
    assert "MTKD" in r.stdout
