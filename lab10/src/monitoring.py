from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
from scipy.stats import ks_2samp

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
REQUEST_LOG = os.path.join(LOG_DIR, "requests.jsonl")
ALERT_LOG = os.path.join(LOG_DIR, "alerts.jsonl")
REF_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "train_reference.npz")

KS_P_ALERT = 0.01
PSI_ALERT = 0.2

def ensure_dirs():
  os.makedirs(LOG_DIR, exist_ok=True)
  os.makedirs(os.path.dirname(REF_PATH), exist_ok=True)

def log_request(
    *,
    input_hash: str,
    prediction: int,
    confidence: float,
    latency_ms: float,
    probs: list[float] | None = None,
    extra: dict | None = None,
):
  ensure_dirs()
  row = {
      "time": datetime.now(timezone.utc).isoformat(),
      "input_hash": input_hash,
      "prediction": int(prediction),
      "confidence": float(confidence),
      "latency_ms": float(latency_ms),
  }
  if probs is not None:
    row["probs"] = [float(p) for p in probs]
  if extra:
    row.update(extra)
  with open(REQUEST_LOG, "a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")

def log_alert(kind: str, detail: dict):
  ensure_dirs()
  row = {
      "time": datetime.now(timezone.utc).isoformat(),
      "kind": kind,
      **detail,
  }
  with open(ALERT_LOG, "a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")
  return row

def build_reference(images: np.ndarray, path: str = REF_PATH):
  ensure_dirs()
  flat = images.reshape(len(images), -1).astype(np.float32)
  rng = np.random.default_rng(42)
  pix = flat.ravel()
  if pix.size > 200_000:
    pix = rng.choice(pix, size=200_000, replace=False)
  np.savez_compressed(path, pixels=pix.astype(np.float32), n_images=len(images))
  return path

def load_reference(path: str = REF_PATH) -> np.ndarray:
  data = np.load(path)
  return data["pixels"]

def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, bins: int = 10
) -> float:
  eps = 1e-6
  qs = np.linspace(0, 100, bins + 1)
  edges = np.unique(np.percentile(expected, qs))
  if edges.size < 3:
    edges = np.linspace(float(expected.min()), float(expected.max()) + eps, bins + 1)
  e_hist, _ = np.histogram(expected, bins=edges)
  a_hist, _ = np.histogram(actual, bins=edges)
  e = e_hist.astype(np.float64) / max(e_hist.sum(), 1)
  a = a_hist.astype(np.float64) / max(a_hist.sum(), 1)
  e = np.clip(e, eps, None)
  a = np.clip(a, eps, None)
  return float(np.sum((a - e) * np.log(a / e)))

def check_drift(
    recent_images: Iterable[np.ndarray],
    reference_pixels: np.ndarray | None = None,
) -> dict:
  imgs = [np.asarray(x, dtype=np.float32) for x in recent_images]
  if not imgs:
    return {"alert": False, "reason": "no_recent_inputs"}
  recent = np.stack([im.reshape(-1) for im in imgs], axis=0).ravel()
  ref = reference_pixels if reference_pixels is not None else load_reference()

  rng = np.random.default_rng(0)
  ref_s = ref if ref.size <= 50_000 else rng.choice(ref, 50_000, replace=False)
  rec_s = recent if recent.size <= 50_000 else rng.choice(recent, 50_000, replace=False)

  ks_stat, ks_p = ks_2samp(ref_s, rec_s)
  psi = population_stability_index(ref_s, rec_s)
  alert = bool(ks_p < KS_P_ALERT or psi > PSI_ALERT)
  detail = {
      "ks_statistic": float(ks_stat),
      "ks_pvalue": float(ks_p),
      "psi": float(psi),
      "alert": alert,
      "thresholds": {"ks_p": KS_P_ALERT, "psi": PSI_ALERT},
      "n_recent_images": len(imgs),
  }
  if alert:
    log_alert("drift", detail)
  return detail

RETRAIN_POLICY = {
    "drift_alert_consecutive_days": 3,
    "accuracy_drop_absolute": 0.05,
    "actions": [
        "page on-call / open incident",
        "freeze risky deploys",
        "kick off evaluation on latest labeled holdout",
        "retrain candidate and require regression gate before promote",
    ],
}
