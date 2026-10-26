"""
Offline check of the Kaggle autoresearch runner (autoresearch/kaggle/ark.py): build the kernel
script from the working tree and run it against a fake /kaggle directory with the tiny smoke-test
backbone – a teacher "lock" kernel (EN + FR jobs), then an MTKD experiment that attaches its
checkpoints through @teachers/ paths. Catches runner bugs before they cost Kaggle GPU quota.
"""

import json
import os
import shutil
import subprocess
import sys
import types

import pytest

from test_smoke import PROJECT, _make_data, _make_tiny_backbone

sys.path.insert(0, os.path.join(PROJECT, "autoresearch", "kaggle"))
import ark  # noqa: E402


def _working_tree_ref():
    """Tracked edits as a commit object; a clean tree (or only untracked files) → HEAD's sha, so the
    runner's uncommitted-files guard (which applies to the literal "HEAD") does not stop the test."""
    ref = subprocess.check_output(["git", "stash", "create"], cwd=PROJECT, text=True).strip()
    return ref or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()


def _build_and_run(tmp, root, run, main_args, lock=False, phase="A"):
    a = types.SimpleNamespace(run=run, phase=phase, budget=0.0, lock=lock, main_args=main_args, lane=1, slug=None, attach=None)
    ark.build(a, ref=_working_tree_ref())
    work = os.path.join(root, "working")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    env = dict(os.environ, ARK_KAGGLE_ROOT=root, ARK_SKIP_PIP="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, os.path.join(tmp, "build", run, "run.py")], env=env, cwd=work,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + "\n" + r.stderr[-3000:]
    return work


def test_ark_kernel_offline(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("soundfile")
    if not os.path.isdir(os.path.join(PROJECT, ".git")):
        pytest.skip("needs the git repo")
    tmp = str(tmp_path)
    monkeypatch.setattr(ark, "BUILD", os.path.join(tmp, "build"))
    monkeypatch.setenv("ARK_RELOCK", "1")   # no Kaggle status call for the fake lock kernel
    monkeypatch.setattr(ark, "_settings", lambda: {"username": "u", "data_kernel": "data",
                                                   "kernel_slug": "ar", "teachers_kernel": "teachers"})
    root = os.path.join(tmp, "kaggle")
    data = os.path.join(tmp, "data")
    _make_data(data)
    os.makedirs(os.path.join(root, "input"))
    # Kaggle may store uploaded folders extracted or as archives: one of each, the zip without a top folder
    shutil.copytree(os.path.join(data, "hf_datasets", "iemocap_session1"),
                    os.path.join(root, "input", "arrow", "iemocap_session1"))
    shutil.make_archive(os.path.join(root, "input", "arrow", "cafe"), "zip", os.path.join(data, "hf_datasets", "cafe"))
    for d, _, files in os.walk(os.path.join(root, "input")):   # Kaggle mounts inputs read-only
        for f in files:
            os.chmod(os.path.join(d, f), 0o444)
        os.chmod(d, 0o555)
    backbone = os.path.join(tmp, "tiny")
    _make_tiny_backbone(backbone)
    common = ["--BACKBONE", backbone, "--N_EPOCHS", "1", "--BATCH_SIZE", "4", "--NUM_WORKERS", "0"]

    # 1) teacher lock kernel: two jobs, checkpoints kept, test run
    work = _build_and_run(tmp, root, "teachers", ["@@EN", "--LANGUAGE", "EN", *common,
                                                  "@@FR", "--LANGUAGE", "FR", *common], lock=True)
    summary = json.load(open(os.path.join(work, "ark_summary.json")))
    assert summary["jobs"] == ["teachers_EN", "teachers_FR"] and summary["returncode"] == {"teachers_EN": 0,
                                                                                           "teachers_FR": 0}
    for lang in ("EN", "FR"):
        assert os.path.isfile(os.path.join(work, "ckpt", f"teachers_{lang}.pth"))
        assert "test" in json.load(open(os.path.join(work, "ckpt", "results", f"teachers_{lang}.json")))
    os.chmod(os.path.join(root, "input"), 0o755)
    shutil.copytree(os.path.join(work, "ckpt"), os.path.join(root, "input", "teachers"))

    # 2) MTKD experiment: teachers via @teachers/, SKIP_TEST, checkpoints removed
    work = _build_and_run(tmp, root, "exp1", ["--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", *common,
                                              "--TEACHER_EN_CKPT", "@teachers/teachers_EN.pth",
                                              "--TEACHER_FR_CKPT", "@teachers/teachers_FR.pth"], phase="B")
    r = json.load(open(os.path.join(work, "ckpt", "results", "exp1.json")))
    assert "test" not in r and r["dev"]["n"] == 16 and "UR_lang_mean" in r["dev"] and r["history"]
    assert not [f for f in os.listdir(os.path.join(work, "ckpt")) if f.endswith(".pth")]
    assert os.path.isfile(os.path.join(work, "run.log"))


def test_ark_cli_budget_flag_not_swallowed(tmp_path, monkeypatch):
    monkeypatch.setattr(ark, "BUILD", str(tmp_path))
    monkeypatch.setattr(ark, "_settings", lambda: {"username": "u", "kernel_slug": "ar", "teachers_kernel": "t"})
    monkeypatch.setattr(ark, "_git", lambda *a: "" if a[0] == "status" else "abc1234")
    ark.main(["build", "r", "--budget", "3", "--", "--PARADIGM", "FT", "--LANGUAGE", "EN"])
    info = json.load(open(os.path.join(str(tmp_path), "r", "ark.json")))
    assert info["budget_min"] == 3.0
    assert info["jobs"] == [["r", ["--PARADIGM", "FT", "--LANGUAGE", "EN", "--TIME_BUDGET_MIN", "3.0"]]]


def test_datasets_torchvision_path_disabled():
    """Kaggle crash: datasets' numpy formatter imported torchvision.io.VideoReader (removed upstream)."""
    import datasets.config
    import mtkd4ser  # noqa: F401
    assert datasets.config.TORCHVISION_AVAILABLE is False


def test_ark_recipe_seeds(tmp_path):
    rec = tmp_path / "recipe_A.args"
    rec.write_text("@@EN --LANGUAGE EN  # comment\n@@FR --LANGUAGE FR\n")
    toks = ark._read_recipe(str(rec), ["EN"], [], [42, 43])
    assert toks == ["@@ENs42", "--LANGUAGE", "EN", "--SEED", "42", "@@ENs43", "--LANGUAGE", "EN", "--SEED", "43"]
    assert [r for r, _ in ark._split_jobs("b", toks, 30.0)] == ["b_ENs42", "b_ENs43"]
