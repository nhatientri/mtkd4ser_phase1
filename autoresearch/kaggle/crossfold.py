"""
crossfold.py – build the cross-fold check kernels (fold k = IEMOCAP session k + CaFE fold k, test enabled).

    python autoresearch/kaggle/crossfold.py teachers 2 3        # locked EN/FR teachers -> mtkd4ser-teachers-f{k}
    python autoresearch/kaggle/crossfold.py students 2 3        # FT + MTKD students     -> mtkd4ser-cv-f{k}
    python autoresearch/kaggle/crossfold.py students 2 --only MTKD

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


if __name__ == "__main__":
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
