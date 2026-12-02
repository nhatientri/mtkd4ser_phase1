"""
rigor.py – is a candidate really better than the baseline, or seed/dev-set noise?

    python autoresearch/rigor.py --base runs/a/X.json runs/b/X_s2.json ... --cand runs/c/Y.json ...
    python autoresearch/rigor.py --base FT_F1.json FT_F2.json FT_F3.json --cand MTKD_F1.json MTKD_F2.json MTKD_F3.json

Each JSON is a SKIP_TEST results file with dev_predictions. Runs are grouped by fold, read from the
run's config (SESSION and/or CAFE_FOLD, whichever the run's languages use). Both sides must cover
the same folds, and all runs of one fold must share its dev set. The selection metric (mean
per-language unweighted recall, or UR for one language) is averaged over a side's seeds within each
fold, then over folds.

Hierarchical bootstrap (D002/D004): every resample draws, level by level and with replacement,
  1. the folds (when there are several; off with --fixed-folds), so the CI covers how much the gain
     changes from one set of speakers to another – the speaker-to-speaker spread of a gain is about
     3x its seed-to-seed spread here (notes.md, D002);
  2. within each drawn fold, each side's seeds (off with --no-seed-resample);
  3. the dev clips within each (fold, language), so every resample keeps both languages.
The report is the mean gain, its 95% CI, P(gain > 0) and the gain per fold. Keep the candidate only
if the CI lower bound is > 0 (or P(gain > 0) >= 0.95). With only 3 folds, level 1 is coarse and
slightly optimistic (a bootstrap of n units understates the variance by about (n-1)/n).

With one fold and --no-seed-resample this is exactly the original single-fold check (same numbers
for the same --seed).
"""

import argparse
import json

import numpy as np


def _fold_key(cfg: dict) -> str:
    multi = cfg.get("LINGUALITY") == "Multilingual"
    parts = []
    if multi or cfg.get("LANGUAGE") == "EN":
        parts.append(f"S{cfg.get('SESSION')}")
    if multi or cfg.get("LANGUAGE") == "FR":
        parts.append(f"F{cfg.get('CAFE_FOLD')}")
    return "".join(parts) or "fold"


def _load(path):
    r = json.load(open(path))
    p = r["dev_predictions"]
    return {"path": path, "fold": _fold_key(r.get("config", {})),
            "speed": (r.get("efficiency") or {}).get("train_samples_per_sec"),
            "y": np.asarray(p["y_true"]), "pred": np.asarray(p["y_pred"]), "lang": np.asarray(p["language_id"])}


def _ur(t, p):
    classes = np.unique(t)
    return np.mean([(p[t == c] == c).mean() for c in classes])


def select_metric(t, p, lang):
    return float(np.mean([_ur(t[lang == l], p[lang == l]) for l in np.unique(lang)]))


def _by_fold(runs):
    out = {}
    for r in runs:
        out.setdefault(r["fold"], []).append(r)
    return out


def compare(base_paths, cand_paths, n_boot=2000, seed=0, seed_resample=True, fold_resample=True) -> dict:
    """Paired hierarchical bootstrap of cand − base: folds → seeds → clips within (fold, language)."""
    base, cand = _by_fold([_load(f) for f in base_paths]), _by_fold([_load(f) for f in cand_paths])
    if sorted(base) != sorted(cand):
        raise ValueError(f"base and candidate cover different folds: {sorted(base)} vs {sorted(cand)}")
    folds = sorted(base)
    for k in folds:
        t, lang = base[k][0]["y"], base[k][0]["lang"]
        for r in base[k] + cand[k]:
            if not (np.array_equal(r["y"], t) and np.array_equal(r["lang"], lang)):
                raise ValueError(f"runs use different dev sets in fold {k}: {r['path']}")
    # under a wall-clock budget, slower training (e.g. two jobs sharing a kernel's CPUs, D003) means
    # fewer steps, so a speed gap between the sides confounds the comparison
    speed = {s: [r["speed"] for k in folds for r in side[k] if r["speed"]] for s, side in (("base", base), ("cand", cand))}
    if speed["base"] and speed["cand"]:
        ratio = np.mean(speed["cand"]) / np.mean(speed["base"])
        if abs(ratio - 1) > 0.10:
            print(f"[warn] training speed differs: cand/base = {ratio:.2f} samples/s; under a time budget the "
                  "sides got different amounts of training")
    # stratify by language within each fold so every resample keeps both languages
    groups = {k: [np.flatnonzero(base[k][0]["lang"] == l) for l in np.unique(base[k][0]["lang"])] for k in folds}

    def side_metric(runs, idx, pick):
        t, lang = runs[0]["y"], runs[0]["lang"]
        return np.mean([select_metric(t[idx], runs[i]["pred"][idx], lang[idx]) for i in pick])

    def fold_gain(k, idx, pick_b, pick_c):
        return side_metric(cand[k], idx, pick_c) - side_metric(base[k], idx, pick_b)

    def all_seeds(runs):
        return np.arange(len(runs))

    point_fold = {k: fold_gain(k, np.arange(len(base[k][0]["y"])), all_seeds(base[k]), all_seeds(cand[k]))
                  for k in folds}
    point = float(np.mean(list(point_fold.values())))

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        gains = []
        drawn = [folds[i] for i in rng.choice(len(folds), len(folds))] if fold_resample and len(folds) > 1 else folds
        for k in drawn:
            pick_b, pick_c = all_seeds(base[k]), all_seeds(cand[k])
            if seed_resample:
                if len(pick_b) > 1:
                    pick_b = rng.choice(len(pick_b), len(pick_b))
                if len(pick_c) > 1:
                    pick_c = rng.choice(len(pick_c), len(pick_c))
            idx = np.concatenate([rng.choice(g, len(g)) for g in groups[k]])
            gains.append(fold_gain(k, idx, pick_b, pick_c))
        boots[b] = np.mean(gains)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_pos = float((boots > 0).mean())
    return {"gain": point, "lo": float(lo), "hi": float(hi), "p_pos": p_pos, "folds": point_fold,
            "n_base": {k: len(base[k]) for k in folds}, "n_cand": {k: len(cand[k]) for k in folds},
            "seed_resample": seed_resample, "fold_resample": fold_resample and len(folds) > 1,
            "verdict": "KEEP" if lo > 0 or p_pos >= 0.95 else "DISCARD"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-seed-resample", dest="seed_resample", action="store_false",
                    help="do not resample seeds (with one fold: the pre-D004 check)")
    ap.add_argument("--fixed-folds", dest="fold_resample", action="store_false",
                    help="condition on these folds' speakers instead of resampling folds")
    a = ap.parse_args(argv)
    r = compare(a.base, a.cand, a.n_boot, a.seed, a.seed_resample, a.fold_resample)
    nb, nc = sum(r["n_base"].values()), sum(r["n_cand"].values())
    print(f"gain={r['gain'] * 100:+.2f} pt  95% CI [{r['lo'] * 100:+.2f}, {r['hi'] * 100:+.2f}]  "
          f"P(gain>0)={r['p_pos']:.3f}  (base n={nb} runs, cand n={nc} runs, {len(r['folds'])} fold(s) "
          f"{'resampled' if r['fold_resample'] else 'fixed'}, seeds {'resampled' if r['seed_resample'] else 'fixed'})"
          f"  -> {r['verdict']}")
    if len(r["folds"]) > 1:
        for k, g in r["folds"].items():
            print(f"  {k}: gain={g * 100:+.2f} pt  (base {r['n_base'][k]}, cand {r['n_cand'][k]} runs)")
    return r


if __name__ == "__main__":
    main()
