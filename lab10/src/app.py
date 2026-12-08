
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_def import CLASS_NAMES, BigCNN, LAB8_ACCURACY, REGRESSION_THRESHOLD
from monitoring import log_request
from preprocess import InputValidationError, input_hash, validate_and_tensor

MODEL_PATH = os.environ.get(
    "LAB10_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "..", "lab08", "results", "baseline.pt"),
)

_model: BigCNN | None = None

def load_model(path: str = MODEL_PATH) -> BigCNN:
  global _model
  m = BigCNN()
  state = torch.load(path, map_location="cpu")
  m.load_state_dict(state)
  m.eval()
  _model = m
  return m

def get_model() -> BigCNN:
  if _model is None:
    return load_model()
  return _model

@asynccontextmanager
async def lifespan(app: FastAPI):
  load_model()
  yield

app = FastAPI(
    title="Lab10 Fashion-MNIST Serving",
    version="1.0.0",
    lifespan=lifespan,
)

class PredictRequest(BaseModel):

  image: list[Any] = Field(
      ...,
      description="28x28 float32 pixels in [0,1]; service applies training Normalize",
  )

class PredictResponse(BaseModel):
  probabilities: list[float]
  prediction: int
  label: str
  confidence: float
  latency_ms: float

@app.get("/health")
def health():
  ok = _model is not None
  return {
      "status": "ok" if ok else "loading",
      "model_loaded": ok,
      "model_path": os.path.abspath(MODEL_PATH),
      "lab8_accuracy": LAB8_ACCURACY,
      "regression_threshold": REGRESSION_THRESHOLD,
  }

@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
  t0 = time.perf_counter()
  try:
    x = validate_and_tensor(body.image)
  except InputValidationError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc

  model = get_model()
  with torch.no_grad():
    logits = model(x)
    probs = F.softmax(logits, dim=1).squeeze(0).tolist()
  pred = int(max(range(len(probs)), key=lambda i: probs[i]))
  conf = float(probs[pred])
  latency_ms = (time.perf_counter() - t0) * 1000

  try:
    h = input_hash(body.image)
  except Exception:
    h = "unknown"

  log_request(
      input_hash=h,
      prediction=pred,
      confidence=conf,
      latency_ms=latency_ms,
      probs=probs,
  )
  return PredictResponse(
      probabilities=probs,
      prediction=pred,
      label=CLASS_NAMES[pred],
      confidence=conf,
      latency_ms=latency_ms,
  )

if __name__ == "__main__":
  import uvicorn

  uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), reload=False)
