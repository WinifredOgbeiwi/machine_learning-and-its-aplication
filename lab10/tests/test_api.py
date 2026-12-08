import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

os.environ.setdefault(
    "LAB10_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "..", "lab08", "results", "baseline.pt"),
)

from app import app, load_model

@pytest.fixture(scope="module")
def client():
  load_model()
  with TestClient(app) as c:
    yield c

def test_health(client):
  r = client.get("/health")
  assert r.status_code == 200
  body = r.json()
  assert body["model_loaded"] is True
  assert body["status"] == "ok"

def test_predict_ok(client):
  img = np.random.rand(28, 28).astype(np.float32).tolist()
  r = client.post("/predict", json={"image": img})
  assert r.status_code == 200
  body = r.json()
  assert len(body["probabilities"]) == 10
  assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
  assert 0 <= body["prediction"] <= 9
  assert body["confidence"] == pytest.approx(max(body["probabilities"]))

def test_predict_bad_shape_400(client):
  r = client.post("/predict", json={"image": [[0.1] * 10] * 10})
  assert r.status_code == 400
  assert "shape" in r.json()["detail"].lower() or "28" in r.json()["detail"]

def test_predict_out_of_range_400(client):
  img = (np.ones((28, 28)) * 2.0).tolist()
  r = client.post("/predict", json={"image": img})
  assert r.status_code == 400
