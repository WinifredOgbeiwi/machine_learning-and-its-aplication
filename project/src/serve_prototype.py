from __future__ import annotations

import os
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get(
    "PROJECT_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "results", "baseline.joblib"),
)

_pipe = None

def load_pipe():
  global _pipe
  if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"missing model at {MODEL_PATH}")
  _pipe = joblib.load(MODEL_PATH)
  return _pipe

@asynccontextmanager
async def lifespan(app: FastAPI):
  load_pipe()
  yield

app = FastAPI(title="LEDGAR clause classifier prototype", version="0.1.0", lifespan=lifespan)

class PredictIn(BaseModel):
  text: str = Field(..., min_length=1, description="Contract clause text")

@app.get("/health")
def health():
  return {"status": "ok" if _pipe is not None else "loading", "model_path": os.path.abspath(MODEL_PATH)}

@app.post("/predict")
def predict(body: PredictIn):
  if _pipe is None:
    raise HTTPException(503, "model not loaded")
  text = body.text.strip()
  if not text:
    raise HTTPException(400, "text must be non-empty")
  pred = int(_pipe.predict([text])[0])
  conf = None
  if hasattr(_pipe, "predict_proba"):
    proba = _pipe.predict_proba([text])[0]
    conf = float(proba.max())
  return {"label_id": pred, "confidence": conf}

if __name__ == "__main__":
  import uvicorn

  uvicorn.run("serve_prototype:app", host="127.0.0.1", port=8001, reload=False)
