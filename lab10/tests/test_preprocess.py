import numpy as np
import pytest
import torch

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocess import InputValidationError, validate_and_tensor

def test_valid_28x28():
  img = np.random.rand(28, 28).astype(np.float32)
  t = validate_and_tensor(img)
  assert t.shape == (1, 1, 28, 28)
  assert t.dtype == torch.float32

def test_rejects_wrong_shape():
  with pytest.raises(InputValidationError, match="shape"):
    validate_and_tensor(np.zeros((32, 32), dtype=np.float32))

def test_rejects_out_of_range():
  img = np.ones((28, 28), dtype=np.float32) * 1.5
  with pytest.raises(InputValidationError, match=r"\[0, 1\]"):
    validate_and_tensor(img)

def test_rejects_nan():
  img = np.zeros((28, 28), dtype=np.float32)
  img[0, 0] = np.nan
  with pytest.raises(InputValidationError, match="NaN"):
    validate_and_tensor(img)
