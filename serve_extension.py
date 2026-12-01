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

from mtkd4ser.constants import SAMPLING_RATE
from mtkd4ser.inference import EmotionPredictor, speech_segments

HOST = "127.0.0.1"
PORT = 8765
CLIENT_HEADER = "X-MTKD4SER-Extension"
AUDIO_TYPE = "application/octet-stream"
EXTENSION_ORIGIN = re.compile(r"chrome-extension://[a-p]{32}")
MIN_RATE, MAX_RATE = 8_000, 192_000
MAX_SECONDS = 5


class PredictionServer(ThreadingHTTPServer):
    def __init__(self, address, predictor):
        super().__init__(address, PredictionHandler)
        self.predictor = predictor
        self.inference_lock = Lock()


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
        if EXTENSION_ORIGIN.fullmatch(origin):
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

    def valid_client(self):
        origin = self.headers.get("Origin")
        return self.headers.get("Host") == f"{HOST}:{self.server.server_port}" and (
            origin is None or EXTENSION_ORIGIN.fullmatch(origin) is not None
        )

    def do_OPTIONS(self):
        if self.valid_client() and EXTENSION_ORIGIN.fullmatch(self.headers.get("Origin", "")):
            self.respond(204)
        else:
            self.respond(403, {"error": "Only local extension requests are accepted."})

    def do_GET(self):
        if not self.valid_client():
            self.respond(403, {"error": "Only local extension requests are accepted."})
        elif self.path == "/health":
            self.respond(200, {"ready": True})
        else:
            self.respond(404, {"error": "Unknown endpoint."})

    def do_POST(self):
        if not self.valid_client() or self.headers.get(CLIENT_HEADER) != "1":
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
            self.respond(200, {"emotion": None, "probs": {}})
            return
        if not self.server.inference_lock.acquire(blocking=False):
            self.respond(503, {"error": "The model is busy. Retrying on the next window."})
            return
        try:
            result = self.server.predictor.predict(audio, segments)["overall"]
        except Exception as error:
            print(f"Prediction failed: {error}", flush=True)
            self.respond(500, {"error": "The model could not analyze this window. Check the server terminal."})
        else:
            self.respond(200, {"emotion": result["emotion"], "probs": result["probs"]})
        finally:
            self.server.inference_lock.release()


def main():
    default_model = Path(__file__).resolve().parent / "checkpoints/models/ckpt/cv_f1_MTKD.pth"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.environ.get("MTKD_MODEL", default_model))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()
    checkpoint = args.model.expanduser()
    if not checkpoint.is_file():
        parser.error(f"Model checkpoint not found: {checkpoint}")
    predictor = EmotionPredictor(str(checkpoint), device=args.device)
    with PredictionServer((HOST, PORT), predictor) as server:
        print(f"MTKD4SER ready at http://{HOST}:{PORT} using {predictor.device}. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
