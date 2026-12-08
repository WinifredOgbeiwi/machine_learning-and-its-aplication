import os
import sys

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from app import load_model
from model_def import REGRESSION_THRESHOLD

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
N = 1000
SEED = 42

def test_regression_accuracy_gate():
  model = load_model()
  tfm = transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize((0.2860,), (0.3530,)),
  ])
  test_set = datasets.FashionMNIST(DATA, train=False, download=True, transform=tfm)
  idx = torch.randperm(len(test_set), generator=torch.Generator().manual_seed(SEED))[:N]
  loader = DataLoader(Subset(test_set, idx.tolist()), batch_size=64)

  correct = total = 0
  model.eval()
  with torch.no_grad():
    for x, y in loader:
      correct += (model(x).argmax(1) == y).sum().item()
      total += y.size(0)
  acc = correct / total
  assert acc >= REGRESSION_THRESHOLD, (
      f"regression failed: acc={acc:.4f} < threshold={REGRESSION_THRESHOLD:.4f}"
  )
