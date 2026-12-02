"""Offline checks of the Chrome extension's local prediction server (serve_extension.py)."""

import http.client
import json
import threading

import numpy as np
import pytest

import serve_extension as srv

ORIGIN = "chrome-extension://" + "a" * 32


PROBS = [0.1, 0.2, 0.6, 0.1]  # constants.LABELS order: anger, happiness, neutral, sadness


class StubPredictor:
    def __init__(self):
        self.calls = []

    def probabilities(self, clips):
        self.calls.append(clips)
        return np.tile(PROBS, (len(clips), 1))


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
    assert response.status == 200 and payload["ready"] is True
    assert payload["labels"] == ["anger", "happiness", "neutral", "sadness"]
    assert payload["temperature"] == 1.0 and payload["threshold"] == 0.0 and payload["calibrated"] is False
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


def test_predict_requires_an_origin_and_pinned_extension_id(server):
    httpd, predictor = server
    headers = post_headers(16_000)
    del headers["Origin"]
    response, _ = request(httpd, "POST", "/predict", pcm(1, 16_000, 0.3), headers)
    assert response.status == 403
    response, _ = request(httpd, "GET", "/health")  # a local health check without Origin is fine
    assert response.status == 200
    httpd.extension_id = "b" * 32
    response, _ = request(httpd, "POST", "/predict", pcm(1, 16_000, 0.3), post_headers(16_000))
    assert response.status == 403 and response.getheader("Access-Control-Allow-Origin") is None
    response, _ = request(httpd, "POST", "/predict", pcm(4, 16_000, 0.3),
                          post_headers(16_000, Origin="chrome-extension://" + "b" * 32))
    assert response.status == 200
    assert len(predictor.calls) == 1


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
    assert response.status == 200 and payload["emotion"] == "neutral"
    assert payload["probs"] == {"anger": 0.1, "happiness": 0.2, "neutral": 0.6, "sadness": 0.1}
    assert np.allclose(np.exp(payload["log_probs"]), PROBS)
    clips, = predictor.calls
    assert sum(len(c) for c in clips) == 4 * srv.SAMPLING_RATE  # a 4 s window is one whole segment
    response, payload = request(httpd, "POST", "/predict", bytes(2 * 16_000), post_headers(16_000))
    assert response.status == 200 and payload == {"emotion": None, "probs": {}, "log_probs": None}
    assert len(predictor.calls) == 1


def test_health_reports_model_and_calibration(tmp_path):
    meta = tmp_path / "m_meta.json"
    meta.write_text(json.dumps({"temperature": 1.7, "threshold": 0.42}))
    calibration = srv.load_calibration(meta)
    assert calibration == {"temperature": 1.7, "threshold": 0.42, "calibrated": True}
    assert srv.load_calibration(tmp_path / "missing.json")["calibrated"] is False
    httpd = srv.PredictionServer((srv.HOST, 0), StubPredictor(), {"checkpoint": "m.pth"}, calibration)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        response, payload = request(httpd, "GET", "/health", headers={"Origin": ORIGIN})
        assert response.status == 200
        assert payload["model"] == {"checkpoint": "m.pth"} and payload["temperature"] == 1.7
    finally:
        httpd.shutdown()
        httpd.server_close()
