"""Test one bilingual linear classifier against two on frozen Whisper features.

Use python -m autoresearch.shared_whisper build or report from the repo root.
"""

import argparse
import inspect
import json
from pathlib import Path

from autoresearch.kaggle import ark

RUN = "A012_sharedWhisper"
SLUG = "mtkd4ser-a012-shared-whisper"
ARCHIVE = "b305262"


def run_shared_whisper():
    import argparse
    import hashlib
    import io
    import json
    from pathlib import Path

    import numpy as np
    import soundfile
    import torch
    from datasets import Audio
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from mtkd4ser.constants import SAMPLING_RATE
    from mtkd4ser.data import cafe, iemocap
    from mtkd4ser.models import build_model
    from mtkd4ser.utils import compute_metrics, collate_fn

    parser = argparse.ArgumentParser()
    parser.add_argument("--SAVE_DIR", type=Path, required=True)
    parser.add_argument("--RUN_NAME", required=True)
    parser.add_argument("--SKIP_TEST", type=int, choices=(1,), required=True)
    parser.add_argument("--classifier-c", type=float, required=True)
    parser.add_argument("--export-kd-train", action="store_true")
    options = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda")
    model = build_model("probe:openai/whisper-medium", device=device).eval()
    model.model.classifier = torch.nn.Identity()
    model.requires_grad_(False)

    features = {}

    @torch.no_grad()
    def embed(pending):
        batch = collate_fn([sample for _, sample in pending])
        with torch.autocast("cuda", dtype=torch.float16):
            pooled = model(batch["input_values"].to(device), batch["attention_mask"].to(device))
        pooled = pooled.float().cpu().numpy()
        assert pooled.shape == (len(pending), 2048) and np.isfinite(pooled).all()
        for (key, _), vector in zip(pending, pooled):
            features[key] = vector

    def feature_matrix(splits):
        keys, labels, languages = [], [], []
        pending = {}
        for split in splits:
            audio = split.cast_column("audio", Audio(decode=False))
            for row in audio:
                blob = row["audio"]["bytes"]
                if blob is None:
                    raise ValueError("Packaged audio bytes are required")
                key = hashlib.sha256(blob).digest()
                if key not in features and key not in pending:
                    values, sampling_rate = soundfile.read(io.BytesIO(blob), dtype="float32")
                    assert sampling_rate == SAMPLING_RATE and values.ndim == 1
                    pending[key] = {
                        "input_values": values[:20 * SAMPLING_RATE],
                        "label": row["label"], "language_id": row["language_id"],
                    }
                    if len(pending) == 8:
                        embed(list(pending.items()))
                        pending.clear()
                keys.append(key)
                labels.append(row["label"])
                languages.append(row["language_id"])
        if pending:
            embed(list(pending.items()))
        return np.stack([features[key] for key in keys]), np.asarray(labels), np.asarray(languages), keys

    def classify(x, y, dev, sample_weight=None):
        scaler = StandardScaler().fit(x)
        classifier = LogisticRegression(C=options.classifier_c, max_iter=1000, tol=1e-4)
        classifier.fit(scaler.transform(x), y, sample_weight=sample_weight)
        if np.max(classifier.n_iter_) >= classifier.max_iter:
            raise RuntimeError("Linear classifier did not converge")
        return classifier.predict(scaler.transform(dev))

    destination = options.SAVE_DIR / "results"
    destination.mkdir(parents=True, exist_ok=True)
    for fold in range(1, 6):
        print(f"[shared Whisper] fold {fold}", flush=True)
        en, fr = iemocap(fold), cafe(fold)
        for corpus in (en, fr):
            assert not (set(corpus["train"]["speaker_id"]) & set(corpus["dev"]["speaker_id"]))
        x, y, lang, train_keys = feature_matrix([en["train"], fr["train"]])
        dev, truth, dev_lang, dev_keys = feature_matrix([en["dev"], fr["dev"]])
        assert not (set(train_keys) & set(dev_keys))
        if options.export_kd_train:
            from whisper_train_cache import split_digest

            logits = np.zeros((len(y), 2, 4), dtype=np.float32)
            diagnostics = {}
            for column, language in enumerate((0, 2)):
                train_mask, dev_mask = lang == language, dev_lang == language
                scaler = StandardScaler().fit(x[train_mask])
                classifier = LogisticRegression(C=options.classifier_c, max_iter=1000, tol=1e-4)
                classifier.fit(scaler.transform(x[train_mask]), y[train_mask])
                assert list(classifier.classes_) == list(range(4))
                if np.max(classifier.n_iter_) >= classifier.max_iter:
                    raise RuntimeError("Whisper specialist did not converge")
                logits[train_mask, column] = classifier.decision_function(scaler.transform(x[train_mask]))
                pred = classifier.predict(scaler.transform(dev[dev_mask]))
                diagnostics[str(language)] = compute_metrics(truth[dev_mask], pred)["UR"]
            combined_train = [en["train"], fr["train"]]
            combined_test = [en["test"], fr["test"]]
            train_speakers = set(en["train"]["speaker_id"]) | set(fr["train"]["speaker_id"])
            test_speakers = set(en["test"]["speaker_id"]) | set(fr["test"]["speaker_id"])
            assert not (train_speakers & test_speakers)
            np.savez_compressed(destination / f"whisper_train_F{fold}.npz", fold=fold,
                                train_digest=split_digest(combined_train),
                                test_digest=split_digest(combined_test), labels=y,
                                languages=lang, logits=logits)
            (destination / f"whisper_diagnostic_F{fold}.json").write_text(
                json.dumps({"fold": fold, "dev_ur": diagnostics, "train_n": len(y)}, indent=2))
            print(f"[Whisper KD] fold {fold}: {len(y)} targets; dev UR {diagnostics}", flush=True)
            continue
        domains, counts = np.unique(lang, return_counts=True)
        assert list(domains) == [0, 2]
        weights = np.where(lang == domains[0], len(lang) / (2 * counts[0]), len(lang) / (2 * counts[1]))
        specialist = np.empty_like(truth)
        for language in domains:
            specialist[dev_lang == language] = classify(x[lang == language], y[lang == language],
                                                         dev[dev_lang == language])
        arms = {
            "pooled": classify(x, y, dev),
            "pooled_equal_language_loss": classify(x, y, dev, weights),
            "pooled_mean_only": classify(x[:, :1024], y, dev[:, :1024]),
            "specialists": specialist,
        }
        report = {
            "fold": fold, "train_clips": len(y), "dev_clips": len(truth),
            "classifier_c": options.classifier_c,
            "dev_truth": truth.tolist(), "dev_languages": dev_lang.tolist(),
            "feature_cache_size": len(features),
            "arms": {
                name: {"dev": compute_metrics(truth, predictions, dev_lang), "predictions": predictions.tolist()}
                for name, predictions in arms.items()
            },
        }
        (destination / f"{options.RUN_NAME}_F{fold}.json").write_text(json.dumps(report, indent=2))
        print(f"[shared Whisper] fold {fold}, unique clips {len(features)}, UR " +
              ", ".join(f"{name}={res['dev']['UR_lang_mean']:.4f}" for name, res in report["arms"].items()),
              flush=True)


def build():
    args = argparse.Namespace(run=RUN, main_args=["--classifier-c", "0.1"], budget=0, lock=False,
                              lane=1, slug=SLUG, phase="A", attach=[])
    ark.build(args, ref=ARCHIVE)
    path = Path(ark.BUILD, RUN, "run.py")
    script = path.read_text()
    wrapper = inspect.getsource(run_shared_whisper) + "\nrun_shared_whisper()\n"
    marker = 'if not os.environ.get("ARK_SKIP_PIP"):'
    assert script.count(marker) == 1 and script.count('"main.py"') == 1
    script = script.replace(marker, f'with open(f"{{CODE}}/shared_whisper.py", "w") as f:\n'
                            f'    f.write({wrapper!r})\n' + marker)
    script = script.replace('"main.py"', '"shared_whisper.py"')
    compile(script, str(path), "exec")
    path.write_text(script)


def report():
    from statistics import mean
    from tempfile import TemporaryDirectory

    from autoresearch.rigor import compare

    root = Path(ark.RUNS, RUN)
    summary = json.loads((root / "ark_summary.json").read_text())
    assert summary["commit"] == ARCHIVE and summary["returncode"][RUN] == 0
    print("Shared Whisper head. Five speaker-held-out development folds. UR (%).")
    print("Frozen Whisper-medium, training-only standardization, logistic regression C=0.1.")
    print("Fold  Clips     Specialists          Pooled     Equal loss       Mean only")
    with TemporaryDirectory(prefix="shared-whisper-") as folder:
        paths, metrics = {}, {}
        for fold in range(1, 6):
            data = json.loads((root / "ckpt" / "results" / f"{RUN}_F{fold}.json").read_text())
            assert data["fold"] == fold and data["classifier_c"] == 0.1
            print(f"{fold:>4}  {data['dev_clips']:>5}", end="")
            for arm in ("specialists", "pooled", "pooled_equal_language_loss", "pooled_mean_only"):
                res = data["arms"][arm]
                metrics.setdefault(arm, []).append(res["dev"])
                path = Path(folder) / f"{arm}-{fold}.json"
                path.write_text(json.dumps({
                    "config": {"LINGUALITY": "Multilingual", "SESSION": fold, "CAFE_FOLD": fold},
                    "dev_predictions": {"y_true": data["dev_truth"], "language_id": data["dev_languages"],
                                        "y_pred": res["predictions"]},
                }))
                paths.setdefault(arm, []).append(path)
                print(f"  {100 * res['dev']['UR_lang_mean']:>14.2f}", end="")
            print()
        for arm, scores in metrics.items():
            en, fr, ur, acc = (100 * mean(score[key] for score in scores)
                               for key in ("UR_en", "UR_fr", "UR_lang_mean", "acc"))
            print(f"{arm:<28} EN {en:.2f}  FR {fr:.2f}  mean UR {ur:.2f}  accuracy {acc:.2f}")
            if arm != "specialists":
                control = "specialists" if arm == "pooled" else "pooled"
                r = compare(paths[control], paths[arm], seed_resample=False)
                print(f"  vs {control} {100 * r['gain']:+.2f} pp "
                      f"[{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}], paired 95% CI")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    {"build": build, "report": report}[parser.parse_args().command]()
