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


def _build_and_run(tmp, root, run, main_args, lock=False, phase="A", **extra_env):
    a = types.SimpleNamespace(run=run, phase=phase, budget=0.0, lock=lock, main_args=main_args, lane=1, slug=None, attach=None)
    ark.build(a, ref=_working_tree_ref())
    work = os.path.join(root, "working")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    env = dict(os.environ, ARK_KAGGLE_ROOT=root, ARK_SKIP_PIP="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", **extra_env)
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
    assert r["teacher_diag"]["train"]["en"]["en"]["n"] > 0          # CHANGE14 soft-label stats saved

    # 3) two jobs side by side (D003; ARK_PARALLEL forces the two-GPU path on CPU), same fold → shared
    #    teacher cache; both finish, and run.log keeps both jobs' output in job order
    mtkd = ["--PARADIGM", "MTKD", "--LINGUALITY", "Multilingual", *common,
            "--TEACHER_EN_CKPT", "@teachers/teachers_EN.pth", "--TEACHER_FR_CKPT", "@teachers/teachers_FR.pth"]
    work = _build_and_run(tmp, root, "exp2", ["@@A", *mtkd, "@@B", *mtkd, "--SEED", "7"], phase="B",
                          ARK_PARALLEL="2")
    for job in ("exp2_A", "exp2_B"):
        assert "UR_lang_mean" in json.load(open(os.path.join(work, "ckpt", "results", f"{job}.json")))["dev"]
        assert os.path.isfile(os.path.join(work, "logs", f"{job}.log"))
    log = open(os.path.join(work, "run.log")).read()
    assert log.index("--RUN_NAME exp2_A") < log.index("--RUN_NAME exp2_B")
    assert json.load(open(os.path.join(work, "ark_summary.json")))["returncode"] == {"exp2_A": 0, "exp2_B": 0}


def test_crossfold_screen_jobs(tmp_path):
    import crossfold
    rec = tmp_path / "recipe_B.args"
    rec.write_text("@@MTKD --PARADIGM MTKD --SESSION 1 --CAFE_FOLD 1 --TEACHER_EN_CKPT @teachers/teachers_v1_EN.pth\n"
                   "       --TEACHER_FR_CKPT @teachers/teachers_v1_FR.pth --SEED 42\n")
    toks, attach = crossfold.screen_jobs(str(rec), [1, 3], ["--TEACHER_DEV_DIAG", "1"])
    jobs = ark._split_jobs("run", toks, 15.0)
    assert [r for r, _ in jobs] == ["run_MTKDF1", "run_MTKDF3"] and attach == ["mtkd4ser-teachers-f3"]
    f3 = jobs[1][1]
    assert f3[f3.index("--SESSION") + 1] == "3" and f3[f3.index("--CAFE_FOLD") + 1] == "3"
    assert f3[f3.index("--TEACHER_FR_CKPT") + 1] == "@teachers/teachers_f3_FR.pth"
    assert f3[f3.index("--TEACHER_DEV_DIAG") + 1] == "1" and f3.count("--SESSION") == 1
    ft = tmp_path / "recipe_B_ftbase.args"
    ft.write_text("@@FT --PARADIGM FT --SESSION 1 --CAFE_FOLD 1\n")
    assert crossfold.screen_jobs(str(ft), [2], [])[1] == []                 # FT attaches no teachers
    toks, attach = crossfold.screen_jobs(str(rec), [1, 2], [], en_teacher=("teachers_wlL", "mtkd4ser-teachers-wlL"))
    f1, f2 = (a for _, a in ark._split_jobs("run", toks, 15.0))
    assert f1[f1.index("--TEACHER_EN_CKPT") + 1] == "@teachers/teachers_wlL_F1.pth"
    assert f2[f2.index("--TEACHER_FR_CKPT") + 1] == "@teachers/teachers_f2_FR.pth"     # FR teachers unchanged
    assert attach == ["mtkd4ser-teachers-f2", "mtkd4ser-teachers-wlL"]
    jobs = ark._split_jobs("t", crossfold.en_teacher_jobs([2], {"BACKBONE": "microsoft/wavlm-large"}), 30.0)
    assert jobs[0][0] == "t_F2" and jobs[0][1][jobs[0][1].index("--SESSION") + 1] == "2"
    assert jobs[0][1][jobs[0][1].index("--BACKBONE") + 1] == "microsoft/wavlm-large" and "--LANGUAGE" in jobs[0][1]
    oof = tmp_path / "recipe_B_oof.args"
    oof.write_text("@@MTKD --PARADIGM MTKD --TEACHER_EN_CKPT @teachers/a.pth,@teachers/b.pth\n")
    with pytest.raises(ValueError, match="not a teachers-v1"):
        crossfold.screen_jobs(str(oof), [1], [])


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
