"""
crossfold.py – build the cross-fold check kernels (fold k = IEMOCAP session k + CaFE fold k, test enabled).

    python autoresearch/kaggle/crossfold.py teachers 2 3        # locked EN/FR teachers -> mtkd4ser-teachers-f{k}
    python autoresearch/kaggle/crossfold.py students 2 3        # FT + MTKD students     -> mtkd4ser-cv-f{k}
    python autoresearch/kaggle/crossfold.py students 2 --only MTKD
    python autoresearch/kaggle/crossfold.py report               # test UR over folds: mean ± std, paired Δ, bootstrap

Recipe flags are replaced in place rather than appended: run.py resolves every @teachers/ argument,
so a stale teachers_v1 path left in the args would fail on kernels that do not attach teachers-v1.
Fold 1 uses the phase-A teachers (teachers_v1_*, kernel mtkd4ser-teachers).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ark  # noqa: E402


def setv(toks, **flags):
    toks = list(toks)
    for name, val in flags.items():
        f = f"--{name}"
        idx = [i for i, t in enumerate(toks) if t == f]
        if idx:
            for i in idx:
                toks[i + 1] = str(val)
        else:
            toks += [f, str(val)]
    return toks


def students(k, only=None):
    tname = "teachers_v1" if k == 1 else f"teachers_f{k}"
    jobs = {"FT": setv(ark._read_recipe("autoresearch/recipe_B_ftbase.args", None, []), SESSION=k, CAFE_FOLD=k),
            "MTKD": setv(ark._read_recipe("autoresearch/recipe_B.args", None, []), SESSION=k, CAFE_FOLD=k,
                         TEACHER_EN_CKPT=f"@teachers/{tname}_EN.pth", TEACHER_FR_CKPT=f"@teachers/{tname}_FR.pth")}
    return [t for name, toks in jobs.items() if not only or name in only for t in toks]


def teachers(k):
    return setv(ark._read_recipe("autoresearch/recipe_A.args", None, []), SESSION=k, CAFE_FOLD=k)


def _results():
    """{fold: {"FT"|"MTKD": results dict}} from autoresearch/runs/cv_f*/ (test-enabled cross-fold runs)."""
    import glob
    import json
    out = {}
    for f in glob.glob(os.path.join(ark.RUNS, "cv_f*", "**", "results", "cv_f*.json"), recursive=True):
        r = json.load(open(f))
        k = int(r["config"]["SESSION"])
        out.setdefault(k, {})[r["config"]["PARADIGM"]] = r
    return dict(sorted(out.items()))


def report(n_boot: int = 2000):
    import numpy as np
    res = _results()
    keys = ("UR_lang_mean", "UR_en", "UR_fr", "WR")
    print(f"{'fold':<6}" + "".join(f"{m + ' ' + k:>22}" for m in ("FT", "MTKD") for k in keys[:3]) + f"{'Δ lang_mean':>14}")
    deltas = []
    for k, d in res.items():
        if not {"FT", "MTKD"} <= d.keys():
            print(f"S{k}F{k}  incomplete: {sorted(d)}")
            continue
        row = [d[m]["test"][x] for m in ("FT", "MTKD") for x in keys[:3]]
        deltas.append(d["MTKD"]["test"]["UR_lang_mean"] - d["FT"]["test"]["UR_lang_mean"])
        print(f"S{k}F{k}  " + "".join(f"{v:>22.4f}" for v in row) + f"{deltas[-1] * 100:>+13.1f}")
    done = [d for d in res.values() if {"FT", "MTKD"} <= d.keys()]
    print("-" * 150)
    for m in ("FT", "MTKD"):
        for x in keys:
            v = np.array([d[m]["test"][x] for d in done])
            print(f"{m:<5} {x:<13} mean={v.mean():.4f}  std={v.std(ddof=1) if len(v) > 1 else 0:.4f}  (n={len(v)} folds)")
    if deltas:
        dl = np.array(deltas)
        rng = np.random.default_rng(0)
        boots = [rng.choice(dl, len(dl)).mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"Δ(MTKD−FT) UR_lang_mean: mean {dl.mean() * 100:+.2f} pt, std {dl.std(ddof=1) * 100 if len(dl) > 1 else 0:.2f}, "
              f"folds better {int((dl > 0).sum())}/{len(dl)}, fold-bootstrap 95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}]")


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report()
        sys.exit()
    args = sys.argv[1:]
    only = args[args.index("--only") + 1:] if "--only" in args else None
    kind, *folds = args[:args.index("--only")] if only else args
    for k in map(int, folds):
        if kind == "students":
            att = "mtkd4ser-teachers" if k == 1 else f"mtkd4ser-teachers-f{k}"
            run = f"cv_f{k}" + ("_" + "_".join(only) if only else "")
            ark.main(["build", run, "--lock", "--slug", f"mtkd4ser-cv-f{k}", "--attach", att, "--", *students(k, only)])
        else:
            ark.main(["build", f"teachers_f{k}", "--lock", "--slug", f"mtkd4ser-teachers-f{k}", "--", *teachers(k)])
