"""
crossfold.py – build the cross-fold check kernels (fold k = IEMOCAP session k + CaFE fold k, test enabled).

    python autoresearch/kaggle/crossfold.py teachers 2 3        # locked EN/FR teachers -> mtkd4ser-teachers-f{k}
    python autoresearch/kaggle/crossfold.py students 2 3        # FT + MTKD students     -> mtkd4ser-cv-f{k}
    python autoresearch/kaggle/crossfold.py students 2 --only MTKD
    python autoresearch/kaggle/crossfold.py report               # test UR over folds: mean ± std, paired Δ, bootstrap
    python autoresearch/kaggle/crossfold.py screen <run> --recipe autoresearch/recipe_B.args [--folds 1 2 3]
                                               [--lane 2] [--extra "--TEACHER_DEV_DIAG 1"]
        # dev-only experiment kernel (SKIP_TEST 1): every recipe job once per fold, tagged <TAG>F<k>,
        # with that fold's teachers attached. Compare two such runs with autoresearch/rigor.py (D002).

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


def _teacher_name(k):
    return "teachers_v1" if k == 1 else f"teachers_f{k}"


def en_teacher_jobs(folds: list[int], flags: dict) -> list[str]:
    """Locked EN-only teachers, one job per fold (tag F<k>), from recipe_A's EN job with `flags` replaced."""
    base = ark._read_recipe("autoresearch/recipe_A.args", ["EN"], [])[1:]       # drop the @@EN tag
    toks = []
    for k in folds:
        toks += [f"@@F{k}", *setv(base, SESSION=k, **flags)]
    return toks


def screen_jobs(recipe: str, folds: list[int], extra: list[str],
                en_teacher: tuple[str, str] | None = None) -> tuple[list[str], list[str]]:
    """
    main.py tokens for every (recipe job, fold) and the teacher kernels to attach besides teachers-v1.
    en_teacher = (run name, kernel slug) of an `en-teachers` lock kernel: its <run>_F<k>.pth replaces the
    EN teacher of fold k (the FR teachers stay the locked per-fold ones).
    """
    jobs, cur = [], None
    for t in ark._read_recipe(recipe, None, []):
        if t.startswith("@@"):
            cur = (t[2:], [])
            jobs.append(cur)
        elif cur is None:
            cur = ("job", [t])
            jobs.append(cur)
        else:
            cur[1].append(t)
    flags = dict(zip(extra[::2], extra[1::2]))
    toks, attach = [], set()
    for tag, args in jobs:   # only the locked per-fold teachers can be swapped per fold
        if "--TEACHER_CKPT" in args:
            raise ValueError(f"{tag}: single-teacher KD recipes are not supported by screen")
        for f in ("--TEACHER_EN_CKPT", "--TEACHER_FR_CKPT"):
            if f not in args:
                continue
            v = args[args.index(f) + 1]
            if "," in v or not v.startswith("@teachers/teachers_v1_"):
                raise ValueError(f"{tag}: {f} {v} is not a teachers-v1 checkpoint (OOF lists can't be swapped per fold)")
    for k in folds:
        for tag, args in jobs:
            fold_flags: dict[str, object] = {"SESSION": k, "CAFE_FOLD": k}
            if "--TEACHER_EN_CKPT" in args or "--TEACHER_FR_CKPT" in args:
                fold_flags.update(TEACHER_EN_CKPT=f"@teachers/{_teacher_name(k)}_EN.pth",
                                  TEACHER_FR_CKPT=f"@teachers/{_teacher_name(k)}_FR.pth")
                if k != 1:
                    attach.add(f"mtkd4ser-teachers-f{k}")
                if en_teacher:
                    fold_flags["TEACHER_EN_CKPT"] = f"@teachers/{en_teacher[0]}_F{k}.pth"
                    attach.add(en_teacher[1])
            fold_flags.update({f.lstrip("-"): v for f, v in flags.items()})
            toks += [f"@@{tag}F{k}", *setv(args, **fold_flags)]
    return toks, sorted(attach)


def screen(run: str, recipe: str, folds: list[int], lane: int, extra: list[str], en_teacher=None):
    toks, attach = screen_jobs(recipe, folds, extra, en_teacher)
    ark.main(["build", run, "--phase", "B", "--lane", str(lane), *(["--attach", *attach] if attach else []),
              "--", *toks])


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
    if sys.argv[1:2] == ["screen"]:
        import argparse
        ap = argparse.ArgumentParser(prog="crossfold.py screen")
        ap.add_argument("run")
        ap.add_argument("--recipe", required=True)
        ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
        ap.add_argument("--lane", type=int, default=1)
        ap.add_argument("--extra", default="", help="main.py flags set in every job, e.g. '--TEACHER_DEV_DIAG 1'")
        ap.add_argument("--en-teacher", help="RUN@KERNEL of an en-teachers lock kernel, e.g. teachers_wlL@mtkd4ser-teachers-wlL")
        s = ap.parse_args(sys.argv[2:])
        screen(s.run, s.recipe, s.folds, s.lane, s.extra.split(), tuple(s.en_teacher.split("@")) if s.en_teacher else None)
        sys.exit()
    if sys.argv[1:2] == ["en-teachers"]:
        # python autoresearch/kaggle/crossfold.py en-teachers teachers_wlL --slug mtkd4ser-teachers-wlL --folds 1 2 3 \
        #     --set BACKBONE=microsoft/wavlm-large BATCH_SIZE=2 ACCUM_STEPS=4 TIME_BUDGET_MIN=90
        import argparse
        ap = argparse.ArgumentParser(prog="crossfold.py en-teachers")
        ap.add_argument("run")
        ap.add_argument("--slug", required=True)
        ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
        ap.add_argument("--set", nargs="*", default=[], help="FLAG=value replacements of recipe_A's EN job")
        s = ap.parse_args(sys.argv[2:])
        ark.main(["build", s.run, "--lock", "--slug", s.slug, "--",
                  *en_teacher_jobs(s.folds, dict(kv.split("=", 1) for kv in s.set))])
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
