"""
Out-of-fold (OOF) teachers, offline: speaker groups are deterministic and disjoint; FT teachers trained
with OOF_K/OOF_FOLD drop one speaker group; an MTKD student given K teacher checkpoints per language
assembles soft labels so that no train clip is labelled by a teacher that saw its speaker.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from test_smoke import PROJECT, _make_tiny_backbone

from mtkd4ser.data import oof_train_split, speaker_folds


def test_speaker_folds_disjoint_and_stable():
    spk = ["b", "a", "c", "a", "d", "b", "c", "e", "d"]
    g = speaker_folds(spk, 2)
    for s in set(spk):                               # one group per speaker
        assert len(set(g[np.asarray(spk) == s])) == 1
    assert set(g) == {1, 2}
    assert np.array_equal(g, speaker_folds(list(reversed(spk)), 2)[::-1])   # order-independent
    with pytest.raises(ValueError):
        speaker_folds(["a", "a"], 2)


def test_oof_train_split_drops_one_speaker_group(capsys):
    from datasets import Dataset
    spk = ["a", "b", "c", "d", "a", "c"]
    train = Dataset.from_dict({"speaker_id": spk, "label": list(range(len(spk)))})
    kept = oof_train_split(train, 2, 1)                                   # groups: {a, b} = 1, {c, d} = 2
    assert kept["speaker_id"] == ["c", "d", "c"] and kept["label"] == [2, 3, 5]
    assert "[oof] fold 1/2: training without speakers ['a', 'b'] (3/6 train clips kept)" in capsys.readouterr().out
    for fold in (0, 3):
        with pytest.raises(ValueError, match="OOF_FOLD must be 1..2"):
            oof_train_split(train, 2, fold)


def _make_multi_speaker_data(data_dir):
    import soundfile as sf
    from datasets import Audio, Dataset, DatasetDict

    rng = np.random.default_rng(0)
    wav_dir = os.path.join(data_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    def split(name, lang, speakers, per_speaker):
        paths, labels, spks = [], [], []
        for spk in speakers:
            for i in range(per_speaker):
                label = i % 4
                t = np.arange(int(16000 * rng.uniform(0.4, 1.0))) / 16000
                x = 0.3 * np.sin(2 * np.pi * (150 + 100 * label) * t) + 0.05 * rng.standard_normal(len(t))
                p = os.path.join(wav_dir, f"{name}_{lang}_{spk}_{i}.wav")
                sf.write(p, x.astype(np.float32), 16000)
                paths.append(p), labels.append(label), spks.append(spk)
        d = Dataset.from_dict({"audio": paths, "label": labels, "language_id": [lang] * len(paths),
                               "speaker_id": spks})
        return d.cast_column("audio", Audio(sampling_rate=16000))

    hf = os.path.join(data_dir, "hf_datasets")
    DatasetDict({"train": split("tr", 0, ["en1", "en2", "en3", "en4"], 4), "dev": split("dv", 0, ["en5"], 8),
                 "test": split("te", 0, ["en6"], 8)}).save_to_disk(os.path.join(hf, "iemocap_session1"))
    DatasetDict({"train": split("tr", 2, ["fr1", "fr2", "fr3", "fr4"], 4), "dev": split("dv", 2, ["fr5"], 8),
                 "test": split("te", 2, ["fr6"], 8)}).save_to_disk(os.path.join(hf, "cafe"))


def test_oof_teachers_end_to_end(tmp_path):
    pytest.importorskip("soundfile")
    backbone = str(tmp_path / "tiny")
    _make_tiny_backbone(backbone)
    _make_multi_speaker_data(str(tmp_path / "data"))
    save = str(tmp_path / "ckpt")
    env = dict(os.environ, MTKD_DATA_DIR=str(tmp_path / "data"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="")

    def run(*args, ok=True):
        cmd = [sys.executable, os.path.join(PROJECT, "main.py"), "--BACKBONE", backbone, "--SAVE_DIR", save,
               "--N_EPOCHS", "1", "--BATCH_SIZE", "4", "--NUM_WORKERS", "0", "--SKIP_TEST", "1", *args]
        r = subprocess.run(cmd, env=env, cwd=PROJECT, capture_output=True, text=True)
        if ok:
            assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        return r

    ckpts = {}
    for lang in ("EN", "FR"):
        for fold in (1, 2):
            name = f"t_{lang}_{fold}"
            out = run("--LANGUAGE", lang, "--OOF_K", "2", "--OOF_FOLD", str(fold), "--RUN_NAME", name).stdout
            held = ["en1', 'en2"] if fold == 1 else ["en3', 'en4"]
            assert f"[oof] fold {fold}/2" in out and "(8/16 train clips kept)" in out
            if lang == "EN":
                assert held[0] in out
            ckpts.setdefault(lang, []).append(os.path.join(save, f"{name}.pth"))

    out = run("--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--RUN_NAME", "oof_student",
              "--TEACHER_EN_CKPT", ",".join(ckpts["EN"]), "--TEACHER_FR_CKPT", ",".join(ckpts["FR"])).stdout
    assert out.count("out-of-fold x2") == 2 and "=== DEV" in out

    bad = run("--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", "--RUN_NAME", "bad",
              "--TEACHER_EN_CKPT", ",".join(reversed(ckpts["EN"])), "--TEACHER_FR_CKPT", ",".join(ckpts["FR"]),
              ok=False)
    assert bad.returncode != 0 and "expected OOF_K=2, OOF_FOLD=1" in bad.stderr
