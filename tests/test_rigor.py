"""autoresearch/rigor.py: the keep/discard bootstrap (D002 folds, D004 seeds).  Run:  pytest -q tests"""

import json
import os
import sys

import numpy as np
import pytest

from test_smoke import PROJECT

sys.path.insert(0, os.path.join(PROJECT, "autoresearch"))
import rigor  # noqa: E402


def _old_rigor(base, cand, n_boot=2000, seed=0):
    """The pre-D004 check, verbatim logic: seeds averaged, clips resampled within language."""
    load = [rigor._load(f) for f in base], [rigor._load(f) for f in cand]
    t, lang = load[0][0]["y"], load[0][0]["lang"]

    def gain(idx):
        b = np.mean([rigor.select_metric(t[idx], r["pred"][idx], lang[idx]) for r in load[0]])
        c = np.mean([rigor.select_metric(t[idx], r["pred"][idx], lang[idx]) for r in load[1]])
        return c - b

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(lang == l) for l in np.unique(lang)]
    boots = np.array([gain(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return gain(np.arange(len(t))), lo, hi, float((boots > 0).mean())


def _run_json(path, y, pred, lang, session=1, fold=1):
    json.dump({"config": {"LINGUALITY": "Multilingual", "SESSION": session, "CAFE_FOLD": fold},
               "dev_predictions": {"y_true": list(map(int, y)), "y_pred": list(map(int, pred)),
                                   "language_id": list(map(int, lang))}}, open(path, "w"))
    return str(path)


def _fake_runs(tmp_path, name, n_seeds, acc, rng, fold=1, n=80):
    y = np.tile(np.arange(4), n // 4)
    lang = np.repeat([0, 2], n // 2)
    out = []
    for s in range(n_seeds):
        pred = np.where(rng.random(n) < acc, y, (y + 1) % 4)
        out.append(_run_json(tmp_path / f"{name}_f{fold}_s{s}.json", y, pred, lang, fold, fold))
    return out


def test_single_fold_without_seed_resampling_matches_the_old_check(tmp_path):
    rng = np.random.default_rng(1)
    base, cand = _fake_runs(tmp_path, "b", 3, 0.6, rng), _fake_runs(tmp_path, "c", 3, 0.7, rng)
    r = rigor.compare(base, cand, n_boot=300, seed=3, seed_resample=False)
    g, lo, hi, p = _old_rigor(base, cand, n_boot=300, seed=3)
    assert (r["gain"], r["lo"], r["hi"], r["p_pos"]) == pytest.approx((g, lo, hi, p), abs=1e-12)


def test_seed_resampling_widens_the_ci_when_seeds_disagree(tmp_path):
    rng = np.random.default_rng(2)
    base = _fake_runs(tmp_path, "b", 3, 0.6, rng)
    cand = [*_fake_runs(tmp_path, "c", 2, 0.9, rng), *_fake_runs(tmp_path, "d", 1, 0.3, rng)]   # unstable candidate
    fixed = rigor.compare(base, cand, n_boot=400, seed_resample=False)
    hier = rigor.compare(base, cand, n_boot=400, seed_resample=True)
    assert hier["gain"] == fixed["gain"]
    assert hier["hi"] - hier["lo"] > 1.2 * (fixed["hi"] - fixed["lo"])


def test_folds_are_pooled_and_must_match(tmp_path):
    rng = np.random.default_rng(3)
    base = [*_fake_runs(tmp_path, "b", 1, 0.6, rng, fold=1), *_fake_runs(tmp_path, "b", 1, 0.6, rng, fold=2)]
    cand = [*_fake_runs(tmp_path, "c", 1, 0.8, rng, fold=1), *_fake_runs(tmp_path, "c", 1, 0.8, rng, fold=2)]
    r = rigor.compare(base, cand, n_boot=200)
    assert sorted(r["folds"]) == ["S1F1", "S2F2"] and r["fold_resample"]
    assert r["gain"] == pytest.approx(np.mean(list(r["folds"].values())))
    with pytest.raises(ValueError, match="different folds"):
        rigor.compare(base, cand[:1], n_boot=10)
