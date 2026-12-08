from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(__file__))

from monitoring import (
    RETRAIN_POLICY,
    build_reference,
    check_drift,
    load_reference,
)

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")

def main():
  os.makedirs(RESULTS, exist_ok=True)
  tfm = transforms.ToTensor()
  train = datasets.FashionMNIST(DATA, train=True, download=True, transform=tfm)
  idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))[:2000]
  refs = np.stack([train[i][0].numpy().squeeze() for i in idx.tolist()])
  build_reference(refs)
  ref_pix = load_reference()

  clean_idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:200]
  clean = [train[i][0].numpy().squeeze() for i in clean_idx.tolist()]
  clean_report = check_drift(clean, ref_pix)

  drifted = [np.clip(im * 0.4 + 0.5, 0, 1).astype(np.float32) for im in clean]
  drift_report = check_drift(drifted, ref_pix)

  out = {
      "clean": clean_report,
      "shifted": drift_report,
      "retrain_policy": RETRAIN_POLICY,
      "technical_debt": [
          {
              "source": "Training Normalize constants duplicated in preprocess vs historical training scripts",
              "why_hidden": "Silent train/serve skew if Labs 7–9 change MEAN/STD but serving is not updated",
          },
          {
              "source": "Request JSONL grows unbounded on local disk with no rotation/retention",
              "why_hidden": "Works in demo; in production fills disk and slows ops without an SLO alert",
          },
      ],
  }
  path = os.path.join(RESULTS, "drift_demo.json")
  json.dump(out, open(path, "w", encoding="utf-8"), indent=2)
  print(json.dumps(out, indent=2), flush=True)
  assert drift_report["alert"] is True, "expected drift alert on shifted inputs"
  print("drift alert demonstrated (see logs/alerts.jsonl)", flush=True)

if __name__ == "__main__":
  main()
