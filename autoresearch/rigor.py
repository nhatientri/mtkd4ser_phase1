"""
rigor.py – is a candidate really better than the baseline, or seed/dev-set noise?

    python autoresearch/rigor.py --base runs/a/X.json runs/b/X_s2.json ... --cand runs/c/Y.json ...

Each JSON is a SKIP_TEST results file with dev_predictions. For every bootstrap resample of the dev
clips, the selection metric (mean per-language unweighted recall, or UR for one language) is
averaged over the seeds of each side; the report is the mean gain, its 95% CI and P(gain > 0).
Keep the candidate only if the CI lower bound is > 0 (or P(gain > 0) >= 0.95).
"""

import argparse
import json

import numpy as np


def _load(path):
    p = json.load(open(path))["dev_predictions"]
    return np.asarray(p["y_true"]), np.asarray(p["y_pred"]), np.asarray(p["language_id"])


def _ur(t, p):
    classes = np.unique(t)
    return np.mean([(p[t == c] == c).mean() for c in classes])


def select_metric(t, p, lang):
    return float(np.mean([_ur(t[lang == l], p[lang == l]) for l in np.unique(lang)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    base, cand = [_load(f) for f in a.base], [_load(f) for f in a.cand]
    t, lang = base[0][0], base[0][2]
    for y, _, l in base + cand:
        assert np.array_equal(y, t) and np.array_equal(l, lang), "runs use different dev sets"

    def gain(idx):
        b = np.mean([select_metric(t[idx], p[idx], lang[idx]) for _, p, _ in base])
        c = np.mean([select_metric(t[idx], p[idx], lang[idx]) for _, p, _ in cand])
        return c - b

    rng = np.random.default_rng(a.seed)
    # stratify by language so every resample keeps both languages
    groups = [np.flatnonzero(lang == l) for l in np.unique(lang)]
    boots = np.array([gain(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(a.n_boot)])
    point = gain(np.arange(len(t)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_pos = float((boots > 0).mean())
    verdict = "KEEP" if lo > 0 or p_pos >= 0.95 else "DISCARD"
    print(f"gain={point * 100:+.2f} pt  95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}]  P(gain>0)={p_pos:.3f}  "
          f"(base n={len(base)} seeds, cand n={len(cand)} seeds)  -> {verdict}")


if __name__ == "__main__":
    main()
