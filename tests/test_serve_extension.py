"""Offline checks of the Chrome extension's local prediction server (serve_extension.py)."""

import http.client
import json
import threading

import numpy as np
import pytest

import serve_extension as srv

ORIGIN = "chrome-extension://" + "a" * 32


class StubPredictor:
    def __init__(self):
        self.calls = []

    def predict(self, audio, segments):
        self.calls.append((audio, segments))
        return {"overall": {"emotion": "neutral", "probs": {"neutral": 1.0}}}


@pytest.fixture
def server():
    predictor = StubPredictor()
    httpd = srv.PredictionServer((srv.HOST, 0), predictor)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd, predictor
    httpd.shutdown()
    httpd.server_close()


def request(httpd, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection(srv.HOST, httpd.server_port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response, json.loads(data) if data else None


def pcm(seconds, rate, amplitude):
    t = np.arange(int(seconds * rate)) / rate
    wave = amplitude * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return (np.clip(wave, -1, 1) * 32767).astype("<i2").tobytes()


def post_headers(rate, **extra):
    return {"Content-Type": srv.AUDIO_TYPE, srv.CLIENT_HEADER: "1", "X-Sample-Rate": str(rate),
            "Origin": ORIGIN, **extra}


def test_health_and_cors(server):
    httpd, _ = server
    response, payload = request(httpd, "GET", "/health", headers={"Origin": ORIGIN})
    assert response.status == 200 and payload == {"ready": True}
    assert response.getheader("Access-Control-Allow-Origin") == ORIGIN
    response, _ = request(httpd, "OPTIONS", "/predict", headers={"Origin": ORIGIN})
    assert response.status == 204


def test_rejects_web_origins_and_missing_client_header(server):
    httpd, predictor = server
    response, _ = request(httpd, "GET", "/health", headers={"Origin": "https://example.com"})
    assert response.status == 403 and response.getheader("Access-Control-Allow-Origin") is None
    body = pcm(1, 16_000, 0.3)
    headers = post_headers(16_000)
    del headers[srv.CLIENT_HEADER]
    response, _ = request(httpd, "POST", "/predict", body, headers)
    assert response.status == 403
    response, _ = request(httpd, "POST", "/predict", body, post_headers(16_000, Origin="https://example.com"))
    assert response.status == 403
    assert predictor.calls == []


@pytest.mark.parametrize("rate, seconds", [(4_000, 1), (16_000, srv.MAX_SECONDS + 1)])
def test_rejects_bad_rate_or_oversized_window(server, rate, seconds):
    httpd, predictor = server
    response, _ = request(httpd, "POST", "/predict", pcm(seconds, rate, 0.3), post_headers(rate))
    assert response.status == 400
    assert predictor.calls == []


def test_wrong_content_type(server):
    httpd, _ = server
    headers = post_headers(16_000, **{"Content-Type": "audio/wav"})
    response, _ = request(httpd, "POST", "/predict", pcm(1, 16_000, 0.3), headers)
    assert response.status == 415


def test_predicts_resampled_speech_and_skips_silence(server):
    httpd, predictor = server
    response, payload = request(httpd, "POST", "/predict", pcm(4, 48_000, 0.4), post_headers(48_000))
    assert response.status == 200 and payload == {"emotion": "neutral", "probs": {"neutral": 1.0}}
    (audio, segments), = predictor.calls
    assert audio.dtype == np.float32 or audio.dtype == np.float64
    assert len(audio) == 4 * srv.SAMPLING_RATE and segments
    response, payload = request(httpd, "POST", "/predict", bytes(2 * 16_000), post_headers(16_000))
    assert response.status == 200 and payload == {"emotion": None, "probs": {}}
    assert len(predictor.calls) == 1
