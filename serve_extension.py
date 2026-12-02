"""Serve the Chrome extension's predictions using a local MTKD4SER checkpoint."""

import argparse
import json
import math
import os
import re
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.signal import resample_poly

from mtkd4ser.constants import LABELS, SAMPLING_RATE
from mtkd4ser.inference import EmotionPredictor, speech_segments

HOST = "127.0.0.1"
PORT = 8765
CLIENT_HEADER = "X-MTKD4SER-Extension"
AUDIO_TYPE = "application/octet-stream"
EXTENSION_ORIGIN = re.compile(r"chrome-extension://[a-p]{32}")
MIN_RATE, MAX_RATE = 8_000, 192_000
MAX_SECONDS = 8  # the extension sends 6 s windows (trimmed to speech), at 16 kHz
# Without a model_meta.json from export_extension_model.py --calibrate, the extension shows raw
# softmax probabilities (temperature 1) and never abstains (threshold 0).
DEFAULT_CALIBRATION = {"temperature": 1.0, "threshold": 0.0}


def load_calibration(path):
    """Temperature and abstain threshold from a model_meta.json, or the uncalibrated defaults."""
    if path is None or not Path(path).is_file():
        return dict(DEFAULT_CALIBRATION, calibrated=False)
    meta = json.loads(Path(path).read_text())
    return {"temperature": float(meta["temperature"]), "threshold": float(meta["threshold"]), "calibrated": True}


class PredictionServer(ThreadingHTTPServer):
    def __init__(self, address, predictor, model_info=None, calibration=None, extension_id=None):
        super().__init__(address, PredictionHandler)
        self.predictor = predictor
        self.extension_id = extension_id  # None: any chrome-extension:// origin is accepted
        self.inference_lock = Lock()
        self.model_info = model_info or {}
        self.calibration = calibration or dict(DEFAULT_CALIBRATION, calibrated=False)

    def health(self):
        return {"ready": True, "labels": list(LABELS), "model": self.model_info, **self.calibration}


class PredictionHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *_):
        pass  # Audio is processed in memory. Avoid per-window request logs.

    def respond(self, code, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "application/json")
        origin = self.headers.get("Origin", "")
        if self.allowed_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", f"Content-Type, {CLIENT_HEADER}, X-Sample-Rate")
            self.send_header("Vary", "Origin")
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
            except (ConnectionError, socket.timeout):
                pass  # The extension may stop capture while inference is running.

    def allowed_origin(self, origin):
        """A chrome-extension:// origin, and the pinned extension's when --extension-id is set."""
        if not EXTENSION_ORIGIN.fullmatch(origin or ""):
            return False
        return self.server.extension_id is None or origin == f"chrome-extension://{self.server.extension_id}"

    def valid_client(self, require_origin=False):
        """Loopback Host, and an allowed extension Origin. GET /health may omit the Origin (a local
        health check); /predict and preflights must carry one, which Chrome always sends for the
        extension's cross-origin requests. Without --extension-id any installed extension is accepted,
        and no Origin check can stop other local processes, which can reach loopback anyway."""
        origin = self.headers.get("Origin")
        if self.headers.get("Host") != f"{HOST}:{self.server.server_port}":
            return False
        if origin is None:
            return not require_origin
        return self.allowed_origin(origin)

    def do_OPTIONS(self):
        if self.valid_client(require_origin=True):
            self.respond(204)
        else:
            self.respond(403, {"error": "Only local extension requests are accepted."})

    def do_GET(self):
        if not self.valid_client():
            self.respond(403, {"error": "Only local extension requests are accepted."})
        elif self.path == "/health":
            self.respond(200, self.server.health())
        else:
            self.respond(404, {"error": "Unknown endpoint."})

    def do_POST(self):
        if not self.valid_client(require_origin=True) or self.headers.get(CLIENT_HEADER) != "1":
            self.respond(403, {"error": "Only local extension requests are accepted."})
            return
        if self.path != "/predict":
            self.respond(404, {"error": "Unknown endpoint."})
            return
        if self.headers.get_content_type() != AUDIO_TYPE:
            self.respond(415, {"error": "Expected mono signed 16-bit PCM audio."})
            return
        try:
            rate = int(self.headers.get("X-Sample-Rate", ""))
            size = int(self.headers.get("Content-Length", ""))
            if not MIN_RATE <= rate <= MAX_RATE or not 0 < size <= rate * MAX_SECONDS * 2 or size % 2:
                raise ValueError
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError
        except (ValueError, socket.timeout):
            self.respond(400, {"error": "Invalid audio size or sample rate."})
            return

        audio = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768
        if rate != SAMPLING_RATE:
            divisor = math.gcd(rate, SAMPLING_RATE)
            audio = resample_poly(audio, SAMPLING_RATE // divisor, rate // divisor)
        segments = speech_segments(audio)
        if not segments:
            self.respond(200, {"emotion": None, "probs": {}, "log_probs": None})
            return
        if not self.server.inference_lock.acquire(blocking=False):
            self.respond(503, {"error": "The model is busy. Retrying on the next window."})
            return
        try:
            # Windows are at most MAX_SECONDS = 8 s, and speech_segments returns one whole-window segment
            # for audio of 8 s or less, so this is a single clip and log_probs below are exact
            # log-softmax logits. (A mean over several segments would not be temperature-scalable.)
            assert len(segments) == 1, segments
            clips = [audio[int(s * SAMPLING_RATE): int(e * SAMPLING_RATE)] for s, e in segments]
            weights = np.array([e - s for s, e in segments])
            probs = (self.server.predictor.probabilities(clips) * weights[:, None]).sum(0) / weights.sum()
        except Exception as error:
            print(f"Prediction failed: {error}", flush=True)
            self.respond(500, {"error": "The model could not analyze this window. Check the server terminal."})
        else:
            # log_probs are unrounded. Softmax is shift-invariant, so softmax(log_probs / T) equals
            # temperature scaling of the logits, which lets the extension apply its calibration.
            self.respond(200, {"emotion": LABELS[int(probs.argmax())],
                               "probs": {label: round(float(p), 3) for label, p in zip(LABELS, probs)},
                               "log_probs": [float(v) for v in np.log(np.maximum(probs, 1e-12))]})
        finally:
            self.server.inference_lock.release()


def main():
    default_model = Path(__file__).resolve().parent / "checkpoints/models/ckpt/cv_f1_MTKD.pth"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.environ.get("MTKD_MODEL", default_model))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--meta", type=Path, default=None,
                        help="model_meta.json with the temperature and abstain threshold "
                             "(default: <checkpoint stem>_meta.json next to the checkpoint, if present)")
    parser.add_argument("--extension-id", default=os.environ.get("MTKD_EXTENSION_ID"),
                        help="only accept this extension (the 32-letter id on chrome://extensions)")
    args = parser.parse_args()
    if args.extension_id and not re.fullmatch(r"[a-p]{32}", args.extension_id):
        parser.error("--extension-id must be the 32-letter id shown on chrome://extensions")
    checkpoint = args.model.expanduser()
    if not checkpoint.is_file():
        parser.error(f"Model checkpoint not found: {checkpoint}")
    meta = args.meta.expanduser() if args.meta else checkpoint.with_name(f"{checkpoint.stem}_meta.json")
    if args.meta and not meta.is_file():
        parser.error(f"Model metadata not found: {meta}")
    predictor = EmotionPredictor(str(checkpoint), device=args.device)
    model_info = {"checkpoint": checkpoint.name, "device": str(predictor.device), **predictor.model_config}
    calibration = load_calibration(meta)
    with PredictionServer((HOST, PORT), predictor, model_info, calibration, args.extension_id) as server:
        state = "calibrated" if calibration["calibrated"] else "uncalibrated (no model_meta.json)"
        print(f"MTKD4SER ready at http://{HOST}:{PORT} using {predictor.device}, {state}. "
              "Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
