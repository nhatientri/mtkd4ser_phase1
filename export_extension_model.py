"""
Prepare a checkpoint for the Chrome extension (CHANGE17).

  --calibrate  Fit a temperature (NLL) and an abstain threshold (target coverage) on the
               checkpoint's own DEV split, on clips centre-cropped to the extension's 6 s window
               (never padded: the extension trims windows to their speech). Writes
               <checkpoint stem>_meta.json next to the checkpoint for serve_extension.py.
               Never touches the test split.
  --onnx       Export the model to ONNX with a (1, samples) input of dynamic length. The
               backbone's normalisation is inside the graph, so the browser feeds raw 16 kHz audio.
               Writes model_meta.json and fixtures.json, and checks onnxruntime parity.
  --int8       Also write a dynamically int8-quantised copy and check its top-1 agreement.

python export_extension_model.py --model checkpoints/models/ckpt/cv_f1_MTKD.pth --calibrate --onnx --int8
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mtkd4ser.constants import LABELS, SAMPLING_RATE

DEFAULT_MODEL = Path(__file__).resolve().parent / "checkpoints/models/ckpt/cv_f1_MTKD.pth"
DEFAULT_OUT = Path(__file__).resolve().parent / "chrome-extension/model"
WINDOW_S = 6.0          # chrome-extension/pcm.js WINDOW_S
MIN_S, MAX_S = 1.0, 8.0  # the extension sends 1–6 s of speech; the server accepts up to 8 s
PARITY_ATOL = 1e-3      # fp32 ONNX vs PyTorch, max absolute probability difference
INT8_AGREEMENT = 0.98   # int8 top-1 agreement with PyTorch


# ---------------------------------------------------------------------------
# Calibration (pure numpy, unit-tested)
# ---------------------------------------------------------------------------

def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = z / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    p = softmax(logits, temperature)
    return float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-12)).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature minimising dev NLL (Guo et al., 2017), by a coarse log grid then golden section."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 200))
    i = int(np.argmin([nll(logits, labels, t) for t in grid]))
    lo, hi = np.log(grid[max(i - 1, 0)]), np.log(grid[min(i + 1, len(grid) - 1)])
    g = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if nll(logits, labels, np.exp(a)) < nll(logits, labels, np.exp(b)):
            hi = b
        else:
            lo = a
    return float(np.exp((lo + hi) / 2))


def abstain_threshold(probs: np.ndarray, coverage: float) -> float:
    """Top-probability cut-off that keeps `coverage` of the clips (abstains on the rest)."""
    if coverage >= 1.0:
        return 0.0
    return float(np.quantile(probs.max(axis=1), 1.0 - coverage))


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-1 confidence, equal-width bins."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(total)


def macro_recall(pred: np.ndarray, labels: np.ndarray) -> float:
    present = np.unique(labels)
    return float(np.mean([(pred[labels == c] == c).mean() for c in present])) if len(present) else float("nan")


def risk_coverage(probs: np.ndarray, labels: np.ndarray, coverages=(1.0, 0.9, 0.8, 0.7, 0.6)) -> list[dict]:
    rows = []
    for c in coverages:
        keep = probs.max(axis=1) >= abstain_threshold(probs, c)
        pred = probs.argmax(axis=1)
        rows.append({"coverage": round(float(keep.mean()), 3), "threshold": round(abstain_threshold(probs, c), 4),
                     "acc": round(float((pred[keep] == labels[keep]).mean()), 4),
                     "UR": round(macro_recall(pred[keep], labels[keep]), 4)})
    return rows


# ---------------------------------------------------------------------------
# Clips
# ---------------------------------------------------------------------------

def to_window(clip: np.ndarray, seconds: float = WINDOW_S) -> np.ndarray:
    """Centre-crop to at most `seconds`; shorter clips stay as they are. The extension trims each
    window to its speech, so the model never sees silence padding (on dev, zero-padding short clips
    to 4 s cost about 10 pp UR)."""
    n = int(round(seconds * SAMPLING_RATE))
    clip = np.asarray(clip, dtype=np.float32)
    if len(clip) <= n:
        return clip.copy()
    start = (len(clip) - n) // 2
    return clip[start:start + n].copy()


def dev_clips(ckpt_config: dict, hf_repo: str | None):
    """The checkpoint's own dev split (fold from its saved config): clips, labels, language ids."""
    from mtkd4ser.data import load_task_dataset, prepare_features
    cfg = ckpt_config or {}
    raw = load_task_dataset(cfg.get("LINGUALITY", "Multilingual"), cfg.get("LANGUAGE", "EN"),
                            int(cfg.get("SESSION", 1)), int(cfg.get("CAFE_FOLD", 1)),
                            hf_repo or cfg.get("HF_DATASET_REPO"))
    dev = prepare_features({"dev": raw["dev"]}, max_duration=float(cfg.get("MAX_DURATION", 20.0)))["dev"]
    return ([np.asarray(x, dtype=np.float32) for x in dev["input_values"]],
            np.asarray(dev["label"]), np.asarray(dev["language_id"]))


def synthetic_clips(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    clips = []
    for _ in range(n):
        t = np.arange(int(rng.uniform(MIN_S, WINDOW_S) * SAMPLING_RATE)) / SAMPLING_RATE
        clips.append((0.3 * np.sin(2 * np.pi * rng.uniform(100, 400) * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
                      + 0.02 * rng.standard_normal(len(t))).astype(np.float32))
    return clips


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class WindowModel(torch.nn.Module):
    """(1, L) raw 16 kHz audio → (1, 4) logits; all-ones mask so SERModel normalises the whole window."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_values):
        mask = torch.ones_like(input_values, dtype=torch.long)
        return self.model(input_values, mask)


@torch.no_grad()
def torch_logits(model, windows: list[np.ndarray]) -> np.ndarray:
    """One clip at a time, unpadded, exactly as the extension sends them."""
    out = [model(x := torch.from_numpy(w)[None], torch.ones_like(x, dtype=torch.long)).float().numpy()
           for w in windows]
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)), dtype=np.float32)


def bake_parametrizations(model):
    """Fold parametrizations (HuBERT/wav2vec2 weight-norm on the positional conv) into plain weights,
    IN PLACE, so the ONNX graph stores them as constants: int8 quantisation needs constant weights,
    and the norm is no longer recomputed on every window. The outputs are unchanged (w = g·v/‖v‖).
    Not done on a deepcopy: the copy shares the generated Parametrized* class with the original, so
    removing the parametrization from the copy breaks the original."""
    from torch.nn.utils import parametrize
    for module in list(model.modules()):
        if parametrize.is_parametrized(module):
            for name in list(module.parametrizations.keys()):
                parametrize.remove_parametrizations(module, name, leave_parametrized=True)
    return model


def export_onnx(model, path: Path) -> None:
    import onnx
    wrapper = WindowModel(bake_parametrizations(model)).eval()  # model is modified in place
    dummy = torch.zeros(1, int(WINDOW_S * SAMPLING_RATE))
    names = dict(input_names=["input_values"], output_names=["logits"], opset_version=18)
    try:
        samples = torch.export.Dim("samples", min=int(MIN_S * SAMPLING_RATE), max=int(MAX_S * SAMPLING_RATE))
        torch.onnx.export(wrapper, (dummy,), str(path), dynamo=True,
                          dynamic_shapes={"input_values": {1: samples}}, **names)
    except Exception as error:  # older torch, or a graph the dynamo exporter can't trace
        print(f"[onnx] dynamo export failed ({type(error).__name__}: {error}); trying the TorchScript exporter")
        torch.onnx.export(wrapper, (dummy,), str(path), dynamo=False,
                          dynamic_axes={"input_values": {1: "samples"}}, **names)
    # One self-contained file (the exporter may split weights into <name>.data), which is simpler
    # to bundle and load in the browser. Models here are far below protobuf's 2 GB limit.
    data = path.with_name(path.name + ".data")
    onnx.save(onnx.load(str(path)), str(path), save_as_external_data=False)
    data.unlink(missing_ok=True)


def onnx_logits(path: Path, windows: list[np.ndarray]) -> np.ndarray:
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([session.run(["logits"], {"input_values": w[None, :]})[0] for w in windows])


def encode_clip(clip: np.ndarray) -> str:
    return base64.b64encode(np.asarray(clip, dtype="<f4").tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--coverage", type=float, default=0.8, help="share of dev windows the extension should label")
    ap.add_argument("--fixtures", type=int, default=8, help="clips saved to fixtures.json for the browser self-test")
    ap.add_argument("--parity-clips", type=int, default=200, help="dev windows used for the ONNX parity checks")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic clips instead of the dev split (tests)")
    ap.add_argument("--hf-repo", default=None, help="HF dataset repo if the dev split isn't local")
    args = ap.parse_args(argv)
    if not (args.calibrate or args.onnx or args.int8):
        ap.error("choose at least one of --calibrate, --onnx, --int8")
    if args.calibrate and args.synthetic:
        ap.error("--calibrate needs the real dev split")
    if args.int8:
        args.onnx = True

    from mtkd4ser.models import load_model_from_checkpoint
    model, ckpt = load_model_from_checkpoint(str(args.model), "cpu")
    model.eval()
    config = ckpt.get("config") or {}

    if args.synthetic:
        windows, labels, langs = synthetic_clips(max(args.fixtures, 4)), None, None
    else:
        clips, labels, langs = dev_clips(config, args.hf_repo)
        windows = [to_window(c) for c in clips]
        print(f"[data] {len(windows)} dev clips, centre-cropped to ≤ {WINDOW_S:g} s")

    meta = {"labels": list(LABELS), "sample_rate": SAMPLING_RATE, "window_seconds": WINDOW_S,
            "checkpoint": args.model.name, **model.model_config,
            "trained_on": {k: config.get(k) for k in ("PARADIGM", "LINGUALITY", "SESSION", "CAFE_FOLD")},
            "temperature": 1.0, "threshold": 0.0, "calibrated": False}

    sidecar = args.model.with_name(f"{args.model.stem}_meta.json")
    if not args.calibrate and sidecar.is_file():
        # Keep an earlier calibration rather than resetting it to T=1 / no abstain.
        old = json.loads(sidecar.read_text())
        meta.update({k: old[k] for k in ("temperature", "threshold", "calibrated", "coverage_target", "dev_windows")
                     if k in old})
        print(f"[meta] kept the calibration from {sidecar}")

    logits = None
    if args.calibrate:
        logits = torch_logits(model, windows)
        t = fit_temperature(logits, labels)
        raw, cal = softmax(logits), softmax(logits, t)
        threshold = abstain_threshold(cal, args.coverage)
        dev = {"n": int(len(labels)), "UR": round(macro_recall(cal.argmax(1), labels), 4),
               "ece_before": round(ece(raw, labels), 4), "ece_after": round(ece(cal, labels), 4),
               "nll_before": round(nll(logits, labels, 1.0), 4), "nll_after": round(nll(logits, labels, t), 4),
               "UR_by_language": {str(int(l)): round(macro_recall(cal.argmax(1)[langs == l], labels[langs == l]), 4)
                                  for l in np.unique(langs)},
               "risk_coverage": risk_coverage(cal, labels)}
        meta.update(temperature=round(t, 4), threshold=round(threshold, 4), calibrated=True,
                    coverage_target=args.coverage, dev_windows=dev)
        print(f"[calibrate] T = {t:.3f}, threshold = {threshold:.3f} for {args.coverage:.0%} coverage")
        print(f"[calibrate] dev UR {dev['UR']:.4f} (≤ {WINDOW_S:g} s crops) | ECE {dev['ece_before']:.4f} → {dev['ece_after']:.4f}"
              f" | NLL {dev['nll_before']:.4f} → {dev['nll_after']:.4f}")
        for row in dev["risk_coverage"]:
            print(f"[calibrate]   coverage {row['coverage']:.0%}  threshold {row['threshold']:.3f}"
                  f"  acc {row['acc']:.4f}  UR {row['UR']:.4f}")
        sidecar.write_text(json.dumps(meta, indent=2))
        print(f"[calibrate] wrote {sidecar} (read by serve_extension.py)")

    status = 0
    if args.onnx:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "model.onnx"
        export_onnx(model, path)
        print(f"[onnx] wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
        check = windows[:args.parity_clips]
        ref = softmax(torch_logits(model, check) if logits is None else logits[:len(check)])
        got = softmax(onnx_logits(path, check))
        diff = float(np.abs(ref - got).max())
        meta["onnx"] = {"file": path.name, "max_abs_prob_diff": diff, "parity_clips": len(check)}
        print(f"[onnx] fp32 parity on {len(check)} windows: max |Δp| = {diff:.2e} (limit {PARITY_ATOL:g})")
        if diff >= PARITY_ATOL:
            print("[onnx] FAIL: fp32 ONNX does not match PyTorch", file=sys.stderr)
            status = 1
        if args.int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            qpath = args.out / "model.int8.onnx"
            # Only the transformer MatMuls, per-channel uint8. Quantising everything (including the
            # convolutional feature encoder) dropped top-1 agreement to 53% and dev UR from 65.6 to 44.8
            # on cv_f1_MTKD; MatMul-only kept 99.5% agreement (CHANGE17).
            quantize_dynamic(str(path), str(qpath), op_types_to_quantize=["MatMul"],
                             weight_type=QuantType.QUInt8, per_channel=True)
            q = softmax(onnx_logits(qpath, check))
            agree = float((q.argmax(1) == ref.argmax(1)).mean())
            meta["int8"] = {"file": qpath.name, "top1_agreement": agree, "max_abs_prob_diff": float(np.abs(ref - q).max())}
            print(f"[int8] wrote {qpath} ({qpath.stat().st_size / 1e6:.1f} MB), top-1 agreement {agree:.1%}"
                  f" (target {INT8_AGREEMENT:.0%})")
            if labels is not None:
                print(f"[int8] dev UR {macro_recall(q.argmax(1), labels[:len(check)]):.4f}"
                      f" vs fp32 {macro_recall(ref.argmax(1), labels[:len(check)]):.4f} on the same windows")
            if agree < INT8_AGREEMENT:
                print("[int8] below target: ship the fp32 model", file=sys.stderr)
        fixtures = windows[:args.fixtures]
        fx_probs = softmax(torch_logits(model, fixtures))
        (args.out / "fixtures.json").write_text(json.dumps({
            "sample_rate": SAMPLING_RATE, "labels": list(LABELS),
            "clips": [{"audio_f32_b64": encode_clip(c), "probs": p.tolist()} for c, p in zip(fixtures, fx_probs)]}))
        print(f"[onnx] wrote {args.out / 'fixtures.json'} ({len(fixtures)} clips)")

        (args.out / "model_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[meta] wrote {args.out / 'model_meta.json'}")
    return status


if __name__ == "__main__":
    sys.exit(main())
