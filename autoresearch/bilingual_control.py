"""Build and report B022 using the existing Kaggle runner and Phase A/B recipes."""

import argparse
import json
import math
from pathlib import Path

from autoresearch.kaggle import crossfold

ark = crossfold.ark


RESEARCH = Path(__file__).resolve().parent
RUN = "b022"
FOLDS = (1, 2, 3, 4, 5)
TEACHER_BATCHES = {"a": (1, 3, 5), "b": (2, 4)}
SEEDS = (42, 43)
ARMS = ("FT", "KD", "MTKD")
METRICS = ("UR_en", "UR_fr", "UR_lang_mean")
POOL_BACKBONE = "microsoft/wavlm-base-plus"
SPECIALIST_BACKBONES = ("facebook/wav2vec2-base", "microsoft/wavlm-base-plus")
STUDENT_EPOCHS = 10
STUDENT_PARAMS = 23_689_860
ARM_CONFIG = {"PARADIGM", "ROUTING", "RUN_NAME", "TEACHER_CKPT", "TEACHER_EN_CKPT", "TEACHER_FR_CKPT"}


def recipe_args(recipe, tag):
    return ark._read_recipe(str(RESEARCH / recipe), [tag], [])[1:]


def teacher_batch(fold):
    return next(batch for batch, folds in TEACHER_BATCHES.items() if fold in folds)


def specialist_checkpoint(fold, lang):
    run = "teachers_v1" if fold == 1 else f"teachers_f{fold}"
    suffix = "_last" if lang == "FR" else ""
    return f"{run}_{lang}{suffix}"


def build_teachers(batch):
    run = f"{RUN}-teachers-{batch}"
    args = recipe_args("recipe_A.args", "FR")
    jobs = []
    for fold in TEACHER_BATCHES[batch]:
        jobs += [f"@@F{fold}", *crossfold.setv(
            args, SESSION=fold, CAFE_FOLD=fold, LINGUALITY="Multilingual",
            BACKBONE=POOL_BACKBONE, SEED=42, TIME_BUDGET_MIN=40, SELECT_METRIC="UR_lang_mean")]
    ark.main(["build", run, "--lock", "--slug", f"mtkd4ser-{run}", "--", *jobs])


def build_students(fold):
    run = f"{RUN}-f{fold}"
    pooled_run = f"{RUN}-teachers-{teacher_batch(fold)}"
    en, fr = (specialist_checkpoint(fold, lang) for lang in ("EN", "FR"))
    ft = recipe_args("recipe_B_ftbase.args", "FT")
    kd_recipe = recipe_args("recipe_B.args", "MTKD")
    # Share the FT optimizer and student settings, then add the same Phase B loss settings to both KD arms.
    ft = crossfold.setv(ft, **{k: kd_recipe[kd_recipe.index(f"--{k}") + 1] for k in ("LAMBDA_KD", "TEMPERATURE")})
    kd = crossfold.setv(ft, PARADIGM="KD", ROUTING="uniform",
                        TEACHER_CKPT=f"@teachers/{pooled_run}_F{fold}.pth")
    mtkd = crossfold.setv(ft, PARADIGM="MTKD", ROUTING="language", TEACHER_EN_CKPT=f"@teachers/{en}.pth",
                          TEACHER_FR_CKPT=f"@teachers/{fr}.pth")
    jobs = []
    for seed in SEEDS:
        for arm, args in zip(ARMS, (ft, kd, mtkd)):
            jobs += [f"@@{arm}s{seed}", *crossfold.setv(
                args, SESSION=fold, CAFE_FOLD=fold, SEED=seed, AMP=0,
                TIME_BUDGET_MIN=0, N_EPOCHS=STUDENT_EPOCHS, SELECT_METRIC="UR_lang_mean")]
    # Monolingual evaluation is known-language routing: EN goes to EN, FR goes to FR.
    for lang, ckpt in (("EN", en), ("FR", fr)):
        jobs += [f"@@DIAG{lang}", "--TRAINING", "0", "--LINGUALITY", "Monolingual", "--LANGUAGE", lang,
                 "--SESSION", str(fold), "--CAFE_FOLD", str(fold), "--MAX_DURATION", "20",
                 "--STUDENT_CKPT", f"@teachers/{ckpt}.pth"]
    specialist = "mtkd4ser-teachers" if fold == 1 else f"mtkd4ser-teachers-f{fold}"
    ark.main(["build", run, "--phase", "B", "--lock", "--slug", f"mtkd4ser-{run}",
              "--attach", specialist, f"mtkd4ser-{pooled_run}", "--", *jobs])


def results(run, name):
    path = ark._find_results(Path(ark.RUNS) / run, name)
    if path is None:
        raise FileNotFoundError(f"Missing {run}/{name}.json")
    with open(path) as f:
        return json.load(f)


def student_row(fold):
    import numpy as np

    run = f"{RUN}-f{fold}"
    bilingual_run = f"{RUN}-teachers-{teacher_batch(fold)}"
    specialist_files = (f"{specialist_checkpoint(fold, 'EN')}.pth", f"{specialist_checkpoint(fold, 'FR')}.pth")
    fold_results = [[results(run, f"{run}_{arm}s{seed}") for arm in ARMS] for seed in SEEDS]
    schedule = None
    test_counts = None
    for seed, group in zip(SEEDS, fold_results):
        shared = [{k: v for k, v in r["config"].items() if k not in ARM_CONFIG} for r in group]
        if shared[0] != shared[1] or shared[1] != shared[2]:
            raise ValueError(f"Mismatched student settings in fold {fold}, seed {seed}")
        if [r["config"]["ROUTING"] for r in group[1:]] != ["uniform", "language"]:
            raise ValueError(f"Mismatched KD routing in fold {fold}, seed {seed}")
        checkpoint_names = (
            Path(group[1]["config"]["TEACHER_CKPT"]).name,
            Path(group[2]["config"]["TEACHER_EN_CKPT"]).name,
            Path(group[2]["config"]["TEACHER_FR_CKPT"]).name,
        )
        if checkpoint_names != (f"{bilingual_run}_F{fold}.pth", *specialist_files):
            raise ValueError(f"Mismatched KD checkpoints in fold {fold}, seed {seed}")
        for arm, r in zip(ARMS, group):
            c = r["config"]
            if (c["PARADIGM"], c["SESSION"], c["CAFE_FOLD"], c["SEED"]) != (arm, fold, fold, seed):
                raise ValueError(f"Mismatched arm, fold or seed in {r['run_name']}")
            if (r["params_total"] != STUDENT_PARAMS or c["ACCUM_STEPS"] != 1 or c["AMP"]
                    or c["TIME_BUDGET_MIN"] or c["SELECT_METRIC"] != "UR_lang_mean"
                    or c["LINGUALITY"] != "Multilingual" or c["BACKBONE"] != "ntu-spml/distilhubert"
                    or c["LAMBDA_KD"] != 0.25 or c["TEMPERATURE"] != 5.0):
                raise ValueError(f"Mismatched model or optimizer schedule in {r['run_name']}")
            n = [h["train"]["n_samples"] for h in r["history"]]
            if len(n) != STUDENT_EPOCHS or len(set(n)) != 1 or n[-1] <= 0:
                raise ValueError(f"Incomplete training in {r['run_name']}")
            steps = sum(math.ceil(samples / c["BATCH_SIZE"]) for samples in n)
            counts = tuple(r["test"][f"n_{lang}"] for lang in ("en", "fr"))
            if schedule is None:
                schedule, test_counts = (n, steps), counts
            if schedule != (n, steps) or test_counts != counts:
                raise ValueError(f"Mismatched training or test sizes in {r['run_name']}")
            scores = [r["test"][key] for key in METRICS]
            if not all(0 <= x <= 1 for x in scores) or not math.isclose(scores[2], sum(scores[:2]) / 2):
                raise ValueError(f"Invalid language UR in {r['run_name']}")
    teacher_eval = [results(run, f"{specialist_checkpoint(fold, lang)}_eval") for lang in ("EN", "FR")]
    for r, lang, count, backbone in zip(teacher_eval, ("EN", "FR"), test_counts, SPECIALIST_BACKBONES):
        c = r["config"]
        if ((c["SESSION"], c["CAFE_FOLD"]) != (fold, fold)
                or c["LANGUAGE"] != lang or c["LINGUALITY"] != "Monolingual" or r["test"]["n"] != count
                or r["model_config"]["backbone"] != backbone):
            raise ValueError(f"Mismatched specialist diagnostic in {r['run_name']}")
    bilingual = results(bilingual_run, f"{bilingual_run}_F{fold}")
    if (bilingual["model_config"]["backbone"] != POOL_BACKBONE or
            (bilingual["config"]["SESSION"], bilingual["config"]["CAFE_FOLD"]) != (fold, fold) or
            tuple(bilingual["test"][f"n_{lang}"] for lang in ("en", "fr")) != test_counts):
        raise ValueError(f"Mismatched bilingual teacher in fold {fold}")
    specialist_run = "teachers_v1" if fold == 1 else f"teachers_f{fold}"
    old_teachers = [results(specialist_run, f"{specialist_run}_{lang}") for lang in ("EN", "FR")]
    specialist_clips = sum(r["history"][0]["train"]["n_samples"] for r in old_teachers)
    if bilingual["history"][0]["train"]["n_samples"] != specialist_clips or schedule[0][0] != specialist_clips:
        raise ValueError(f"Pooled and specialist training set counts differ in fold {fold}")
    cost = [r["efficiency"]["total_train_sec"] / 60 for r in (bilingual, *old_teachers)]
    scores = np.array([[[r["test"][key] for key in METRICS] for r in group] for group in fold_results])
    teacher_scores = [bilingual["test"]["UR_en"], bilingual["test"]["UR_fr"],
                      *[r["test"]["UR"] for r in teacher_eval]]
    return scores, schedule[1], teacher_scores, cost


def report():
    import numpy as np

    rows = [student_row(fold) for fold in FOLDS]
    scores = np.stack([row[0] for row in rows]) * 100  # fold, seed, arm, metric
    fold_scores = scores.mean(axis=1)
    print("Student test UR (%) averaged over seeds. Arm columns show EN / FR / mean.")
    print("Fold   Steps   FT                        Bilingual KD              Specialist KD             Δ specialist − bilingual (pp)")
    for i, fold in enumerate(FOLDS):
        parts = [" / ".join(f"{x:5.2f}" for x in metric) for metric in fold_scores[i]]
        delta = " / ".join(f"{x:+.2f}" for x in fold_scores[i, 2] - fold_scores[i, 1])
        print(f"S{fold}F{fold}   {rows[i][1]:5d}   " + "   ".join(parts) + f"   {delta}")
    for arm, metric in zip(ARMS, fold_scores.mean(axis=0)):
        print(f"{arm:4s}   " + " / ".join(f"{x:.2f}" for x in metric))

    rng = np.random.default_rng(0)
    n_boot, n_fold, n_seed = 20_000, len(FOLDS), len(SEEDS)
    folds = rng.integers(n_fold, size=(n_boot, n_fold, 1))
    seeds = rng.integers(n_seed, size=(n_boot, n_fold, n_seed))
    print("\nPaired contrasts in percentage points (95% intervals, paired fold/seed bootstrap)")
    for candidate, base in ((2, 1), (2, 0), (1, 0)):
        delta = scores[:, :, candidate] - scores[:, :, base]
        draws = delta[folds, seeds].mean(axis=(1, 2))
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        print(f"{ARMS[candidate]} − {ARMS[base]}: " + " | ".join(
            f"{name} {gain:+.2f} [{low:+.2f}, {high:+.2f}]"
            for name, gain, low, high in zip(("EN", "FR", "mean"), delta.mean(axis=(0, 1)), lo, hi)))
        print("  fold mean-language differences: " +
              ", ".join(f"S{k}F{k} {d:+.2f}" for k, d in zip(FOLDS, delta.mean(axis=1)[:, 2])))

    print("\nTeacher test UR (%) and measured teacher training minutes")
    print("Fold   pooled EN/FR   specialists EN/FR   pooled min   specialists min (EN + FR)")
    diagnostic = np.array([row[2] for row in rows]) * 100
    cost = np.array([row[3] for row in rows])
    for fold, (pe, pf, se, sf), (p, e, f) in zip(FOLDS, diagnostic, cost):
        print(f"S{fold}F{fold}   {pe:5.2f}/{pf:5.2f}    {se:5.2f}/{sf:5.2f}         {p:6.2f}      {e + f:6.2f} ({e:.2f} + {f:.2f})")
    pe, pf, se, sf = diagnostic.mean(axis=0)
    print(f"Mean   {pe:5.2f}/{pf:5.2f}    {se:5.2f}/{sf:5.2f}")
    p, e, f = cost.sum(axis=0)
    print(f"Total training minutes: pooled {p:.2f}, specialists {e + f:.2f} ({e:.2f} EN + {f:.2f} FR, reused)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    teachers = commands.add_parser("build-teachers")
    teachers.add_argument("batch", choices=TEACHER_BATCHES)
    students = commands.add_parser("build-students")
    students.add_argument("fold", nargs="+", type=int, choices=FOLDS)
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "build-teachers":
        build_teachers(args.batch)
    elif args.command == "build-students":
        for fold in args.fold:
            build_students(fold)
    else:
        report()


if __name__ == "__main__":
    main()
