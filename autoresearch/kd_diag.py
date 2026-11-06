"""
kd_diag.py – why does a teacher help or hurt? Offline analysis of saved results JSONs (D001, CHANGE14).

    python autoresearch/kd_diag.py --teachers runs/D002_MTKD3f/**/D002_MTKD3f_MTKDF*.json \
        --students runs/B001_ftbase/**/*.json runs/B002_mtkd/**/*.json runs/D002_*3f/**/*.json

--teachers: MTKD results JSONs that hold teacher_diag (run with --TEACHER_DEV_DIAG 1 for the dev part).
--students: SKIP_TEST results JSONs with dev_predictions (FT and MTKD students, any seeds, any folds).
Runs are matched by fold (rigor._fold_key); dev sets must match exactly.

Prints, per fold:
  1. the teachers' soft labels on the train clips they label (per clip language): agreement with the
     hard label, mean p(label), off-label mass at the KD temperature, calibration (P1 in notes.md);
  2. the teachers on dev (new speakers): accuracy, confidence, ECE (P2);
  3. student–teacher top-1 agreement with the own-language teacher on dev, FT vs MTKD students of the
     same backbone, with a hierarchical bootstrap of the MTKD − FT difference (P3), plus macro-F1 vs UR.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rigor import _fold_key  # noqa: E402

LANG_KEY = {0: "en", 2: "fr"}


def _f1(t, p):
    classes = np.unique(t)
    f = []
    for c in classes:
        tp = ((p == c) & (t == c)).sum()
        prec = tp / max((p == c).sum(), 1)
        rec = tp / max((t == c).sum(), 1)
        f.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f))


def _ur(t, p):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def _lang_mean(fn, t, p, lang):
    return float(np.mean([fn(t[lang == l], p[lang == l]) for l in np.unique(lang)]))


RECIPE_KEYS = ("LEARNING_RATE", "TIME_BUDGET_MIN", "BATCH_SIZE", "LAMBDA_KD", "TEMPERATURE", "ROUTING", "BALANCE_LANG")


def load_students(paths):
    """fold -> (PARADIGM, backbone) -> runs. Runs of one group must share the recipe (only the seed may
    differ), otherwise different recipes would be pooled as if they were extra seeds."""
    out, recipes = {}, {}
    for path in paths:
        r = json.load(open(path))
        if "dev_predictions" not in r:
            continue
        c = r["config"]
        group = (c.get("PARADIGM"), r.get("model_config", {}).get("backbone") or c.get("BACKBONE"))
        recipe = tuple(c.get(k) for k in RECIPE_KEYS if group[0] != "FT" or k not in ("LAMBDA_KD", "TEMPERATURE", "ROUTING"))
        if recipes.setdefault(group, recipe) != recipe:
            raise ValueError(f"{path}: {group} runs with different recipes ({recipe} vs {recipes[group]}); "
                             "pass one recipe per paradigm and backbone")
        p = r["dev_predictions"]
        runs = out.setdefault(_fold_key(c), {}).setdefault(group, [])
        if any(x["seed"] == c.get("SEED") for x in runs):
            print(f"[warn] {path}: a second {group} run with seed {c.get('SEED')} on this fold is pooled as an extra seed")
        runs.append({"path": path, "seed": c.get("SEED"), "y": np.asarray(p["y_true"]), "pred": np.asarray(p["y_pred"]),
                     "lang": np.asarray(p["language_id"])})
    return out


def load_teachers(paths):
    """fold -> the run holding teacher_diag; a run with the dev part wins over one without."""
    out = {}
    for path in paths:
        r = json.load(open(path))
        if "teacher_diag" not in r:
            continue
        k = _fold_key(r["config"])
        if k in out and ("dev" in out[k]["diag"] or "dev" not in r["teacher_diag"]):
            print(f"[warn] fold {k}: keeping {out[k]['path']}, ignoring {path}")
            continue
        dev = r.get("dev_predictions", {})
        out[k] = {"path": path, "diag": r["teacher_diag"], "y": np.asarray(dev.get("y_true", [])),
                  "lang": np.asarray(dev.get("language_id", []))}
    return out


def print_teacher_tables(k, t):
    d = t["diag"]
    keys = [x for x in d["train"] if x != "temperature"]
    print(f"\n=== {k}: teachers' soft labels on their train clips (T={d['train']['temperature']:g}) ===")
    print(f"{'teacher':8}{'clips':>6}{'n':>6}{'agree':>8}{'p_true':>8}{'offlabel':>10}{'conf':>7}{'ECE':>7}{'NLL':>7}")
    for key in keys:
        for lang, s in d["train"][key].items():
            if lang == "probs":
                continue
            print(f"{key:8}{lang:>6}{s['n']:>6}{s['agree']:>8.3f}{s['p_true']:>8.3f}{s['offlabel_T']:>10.3f}"
                  f"{s['conf']:>7.3f}{s['ECE']:>7.3f}{s['NLL']:>7.3f}")
    own = {key: d["train"][key].get(key) for key in keys if key in d["train"][key]}
    if {"en", "fr"} <= own.keys():
        a, b = own["en"], own["fr"]
        diff = b["offlabel_T"] - a["offlabel_T"]
        se = np.sqrt(a["offlabel_T_sd"] ** 2 / a["n"] + b["offlabel_T_sd"] ** 2 / b["n"])
        print(f"P1 own-language off-label mass: FR {b['offlabel_T']:.3f} vs EN {a['offlabel_T']:.3f} "
              f"(FR/EN = {b['offlabel_T'] / max(a['offlabel_T'], 1e-9):.2f}; FR − EN = {diff:+.3f}, "
              f"95% CI [{diff - 1.96 * se:+.3f}, {diff + 1.96 * se:+.3f}]); FR train errors "
              f"{round((1 - b['agree']) * b['n'])}/{b['n']}")
    if "dev" in d:
        print(f"--- {k}: teachers on dev (new speakers) ---")
        print(f"{'teacher':8}{'clips':>6}{'n':>6}{'acc':>8}{'conf':>8}{'conf-acc':>10}{'ECE':>7}{'NLL':>7}")
        for key in keys:
            for lang, s in d["dev"][key].items():
                if lang == "probs":
                    continue
                print(f"{key:8}{lang:>6}{s['n']:>6}{s['agree']:>8.3f}{s['conf']:>8.3f}{s['conf'] - s['agree']:>+10.3f}"
                      f"{s['ECE']:>7.3f}{s['NLL']:>7.3f}")


def agreement_report(teachers, students, n_boot=2000, seed=0):
    """Top-1 agreement of each student with the teacher of the clip's language, MTKD vs FT twins."""
    rng = np.random.default_rng(seed)
    by_backbone = {}   # backbone -> fold -> {"own", "y", "lang", "FT": runs, "MTKD": runs}
    for k, groups in students.items():
        t = teachers.get(k)
        if not t or "dev" not in t["diag"]:
            continue
        t_pred = {key: np.asarray(v["probs"]).argmax(1) for key, v in t["diag"]["dev"].items() if key != "temperature"}
        own = np.array([t_pred[LANG_KEY[int(l)]][i] for i, l in enumerate(t["lang"])])   # clip's own-language teacher
        for (paradigm, backbone), runs in groups.items():
            for r in runs:
                if not (np.array_equal(r["y"], t["y"]) and np.array_equal(r["lang"], t["lang"])):
                    raise ValueError(f"{r['path']}: dev set differs from the teacher run of fold {k}")
            entry = by_backbone.setdefault(backbone, {}).setdefault(k, {"own": own, "y": t["y"], "lang": t["lang"]})
            entry[paradigm] = runs

    for backbone, folds in by_backbone.items():
        folds = {k: v for k, v in folds.items() if "FT" in v and "MTKD" in v}
        if not folds:
            continue
        ks = sorted(folds)
        print(f"\n=== student–teacher agreement on dev, {backbone}: MTKD vs FT (folds {ks}) ===")
        for lang_id, lang in LANG_KEY.items():
            def agree(f, rows, picks):
                return {p: float(np.mean([(f[p][i]["pred"][rows] == f["own"][rows]).mean() for i in picks[p]]))
                        for p in ("FT", "MTKD")}

            rows_of = {k: np.flatnonzero(folds[k]["lang"] == lang_id) for k in ks}
            all_picks = {k: {p: np.arange(len(folds[k][p])) for p in ("FT", "MTKD")} for k in ks}
            point = [agree(folds[k], rows_of[k], all_picks[k]) for k in ks]
            boots = np.empty(n_boot)
            for b in range(n_boot):   # hierarchical: folds -> seeds -> clips, as in rigor.py
                drawn = [ks[i] for i in rng.choice(len(ks), len(ks))] if len(ks) > 1 else ks
                d = []
                for k in drawn:
                    picks = {p: rng.choice(n, n) if (n := len(folds[k][p])) > 1 else np.arange(1) for p in ("FT", "MTKD")}
                    a = agree(folds[k], rng.choice(rows_of[k], len(rows_of[k])), picks)
                    d.append(a["MTKD"] - a["FT"])
                boots[b] = np.mean(d)
            ft, mt = np.mean([a["FT"] for a in point]), np.mean([a["MTKD"] for a in point])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"  {lang.upper()}: agreement FT {ft:.3f} → MTKD {mt:.3f}  Δ {100 * (mt - ft):+.1f} pt  "
                  f"95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]  P(Δ>0)={(boots > 0).mean():.2f}")
        for k in ks:
            f = folds[k]
            m = {p: (np.mean([_lang_mean(_ur, f["y"], r["pred"], f["lang"]) for r in f[p]]),
                     np.mean([_lang_mean(_f1, f["y"], r["pred"], f["lang"]) for r in f[p]])) for p in ("FT", "MTKD")}
            (u0, f0), (u1, f1) = m["FT"], m["MTKD"]
            print(f"  {k}: UR_lang_mean FT {u0:.3f} → MTKD {u1:.3f} (Δ {100 * (u1 - u0):+.1f}); "
                  f"macro-F1 lang mean FT {f0:.3f} → MTKD {f1:.3f} (Δ {100 * (f1 - f0):+.1f})  "
                  f"[{len(f['FT'])} vs {len(f['MTKD'])} runs]")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--students", nargs="+", default=[])
    a = ap.parse_args(argv)
    teachers = load_teachers(a.teachers)
    if not teachers:
        sys.exit("no teacher_diag found in --teachers files")
    for k in sorted(teachers):
        print_teacher_tables(k, teachers[k])
    if a.students:
        agreement_report(teachers, load_students(a.students))


if __name__ == "__main__":
    main()
