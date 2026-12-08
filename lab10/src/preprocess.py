from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch

from model_def import MEAN, STD


class InputValidationError(ValueError):
  pass


def _to_numpy(image: Any) -> np.ndarray:
  if isinstance(image, torch.Tensor):
    arr = image.detach().cpu().numpy()
  else:
    arr = np.asarray(image, dtype=np.float32)
  return arr.astype(np.float32, copy=False)

def validate_and_tensor(image: Any) -> torch.Tensor:
  try:
    arr = _to_numpy(image)
  except Exception as exc:
    raise InputValidationError(f"image must be numeric array-like: {exc}") from exc

  if arr.ndim == 3 and arr.shape[0] == 1:
    arr = arr[0]
  if arr.ndim == 3 and arr.shape[-1] == 1:
    arr = arr[..., 0]
  if arr.ndim != 2:
    raise InputValidationError(
        f"expected 28x28 grayscale, got shape {tuple(arr.shape)}"
    )
  if arr.shape != (28, 28):
    raise InputValidationError(
        f"expected shape (28, 28), got {tuple(arr.shape)}"
    )
  if not np.isfinite(arr).all():
    raise InputValidationError("image contains NaN or Inf")
  if arr.min() < 0.0 or arr.max() > 1.0:
    raise InputValidationError(
        f"pixel values must be in [0, 1], got [{arr.min():.4f}, {arr.max():.4f}]"
    )

  norm = (arr - MEAN) / STD
  tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)
  return tensor

def input_hash(image: Any) -> str:
  arr = _to_numpy(image).astype(np.float32)
  return hashlib.sha256(arr.tobytes()).hexdigest()[:16]
