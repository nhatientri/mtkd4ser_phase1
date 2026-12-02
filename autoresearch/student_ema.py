"""Screen single-run exponential weight averaging on the B022 label-only recipe.

Use python -m autoresearch.student_ema build or report from the repository root.
"""

import argparse
import inspect
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from autoresearch.kaggle import ark

RUN = "B023_ema"
SLUG = "mtkd4ser-b023-ema"
ARCHIVE = "72cb095"
FOLDS = (1, 2, 3)


def install_ema():
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    import main

    class EMATrainer(main.Trainer):
        def fit(self):
            if not self.cfg.SKIP_TEST or self.cfg.RESUME or self.cfg.RESUME_CKPT:
                raise ValueError("EMA screen requires a fresh development-only run")
            self.average = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(0.995))
            self.average.module.requires_grad_(False).eval()
            self.best_ema = None
            self.ema_history = []
            hook = self.optimizer.register_step_post_hook(
                lambda _optimizer, _args, _kwargs: self.average.update_parameters(self.model)
            )
            try:
                super().fit()
            finally:
                hook.remove()

        def evaluate(self, loader, desc="eval"):
            raw = super().evaluate(loader, desc)
            if loader is not self.dev_loader or not desc.startswith("Ep "):
                return raw
            assert self.average.n_averaged.item() > 0
            original = self.model
            try:
                self.model = self.average.module
                ema = super().evaluate(loader, desc + " EMA")
            finally:
                self.model = original
            metrics = {key: value for key, value in ema.items() if not key.startswith("_")}
            epoch = int(desc.split()[1])
            self.ema_history.append({"epoch": epoch, **metrics})
            if self.best_ema is None or metrics[self.select_key] > self.best_ema["dev"][self.select_key]:
                self.best_ema = {
                    "best_epoch": epoch,
                    "dev": metrics,
                    "dev_predictions": {
                        "y_true": ema["_y_true"],
                        "y_pred": ema["_y_pred"],
                        "language_id": ema["_langs"],
                    },
                }
            print(f"[EMA] epoch={epoch} raw_UR={raw[self.select_key]:.4f} "
                  f"ema_UR={ema[self.select_key]:.4f}")
            return raw

        def _write_results(self, results):
            assert self.best_ema and len(self.ema_history) == len(results["history"])
            results["ema"] = {
                **self.best_ema, "decay": 0.995, "history": self.ema_history,
                "updates": self.average.n_averaged.item(),
            }
            super()._write_results(results)

    main.Trainer = EMATrainer
    main.main()


def build():
    args = []
    for fold in FOLDS:
        source = Path(ark.BUILD, f"b022-f{fold}", "ark.json")
        spec = json.loads(source.read_text())
        assert spec["commit"] == ARCHIVE
        (recipe,) = [recipe for name, recipe in spec["jobs"] if name.endswith("_FTs42")]
        args.extend([f"@@F{fold}", *recipe])
    ark.build(argparse.Namespace(run=RUN, main_args=args, budget=0, lock=False,
                                 lane=1, slug=SLUG, phase="A", attach=[]), ref=ARCHIVE)
    path = Path(ark.BUILD, RUN, "run.py")
    script = path.read_text()
    wrapper = (
        inspect.getsource(install_ema)
        + '\nif __name__ == "__main__":\n    install_ema()\n'
    )
    marker = 'if not os.environ.get("ARK_SKIP_PIP"):'
    assert script.count(marker) == 1 and script.count('"main.py"') == 1
    script = script.replace(marker, f'with open(f"{{CODE}}/ema.py", "w") as f:\n'
                            f'    f.write({wrapper!r})\n' + marker)
    script = script.replace('"main.py"', '"ema.py"')
    compile(script, str(path), "exec")
    path.write_text(script)


def report():
    from autoresearch.rigor import compare

    root = Path(ark.RUNS, RUN)
    summary = json.loads((root / "ark_summary.json").read_text())
    assert summary["commit"] == ARCHIVE
    raw_paths = []
    print("Dev screen, seed 42. Raw and EMA use the same 10-epoch training trajectory.")
    print("Fold  Updates  Raw UR  EMA UR    Gain   Raw accuracy  EMA accuracy   Best epochs")
    raw, averaged = [], []
    with TemporaryDirectory(prefix="student-ema-") as folder:
        ema_paths = []
        for fold in FOLDS:
            name = f"{RUN}_F{fold}"
            assert summary["returncode"][name] == 0
            path = root / "ckpt" / "results" / f"{name}.json"
            run = json.loads(path.read_text())
            ema = run["ema"]
            assert ema["decay"] == 0.995 and len(ema["history"]) == len(run["history"]) == 10
            expected_updates = sum((e["train"]["n_samples"] + 7) // 8 for e in run["history"])
            assert ema["updates"] == expected_updates
            raw_paths.append(path)
            ema_path = Path(folder) / path.name
            ema_path.write_text(json.dumps({"config": run["config"], **ema}))
            ema_paths.append(ema_path)
            left, right = run["dev"], ema["dev"]
            raw.append(left)
            averaged.append(right)
            print(f"{fold:>4}  {expected_updates:>7}  {left['UR_lang_mean']:7.2%}  "
                  f"{right['UR_lang_mean']:7.2%} "
                  f"{100 * (right['UR_lang_mean'] - left['UR_lang_mean']):+7.2f} "
                  f"{left['acc']:>13.2%} {right['acc']:>13.2%} "
                  f"{run['best_epoch']:>9}/{ema['best_epoch']}")
        result = compare(raw_paths, ema_paths, seed_resample=False)
        for key in ("UR_lang_mean", "UR_en", "UR_fr", "acc"):
            print(f"{key:>12}: {mean(r[key] for r in raw):.2%} → "
                  f"{mean(r[key] for r in averaged):.2%}")
        positive = sum(value > 0 for value in result["folds"].values())
        advance = result["gain"] >= 0.0075 and positive >= 2
        print(f"Paired gain: {100 * result['gain']:+.2f} pp "
              f"[{100 * result['lo']:+.2f}, {100 * result['hi']:+.2f}] (95% CI). "
              f"Improved folds: {positive}/{len(FOLDS)}.")
        print("Screen " + ("passes" if advance else "does not pass") +
              " the +0.75 pp and majority-of-folds threshold.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    {"build": build, "report": report}[parser.parse_args().command]()
