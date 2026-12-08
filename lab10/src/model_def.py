
import os

import torch.nn as nn

class BigCNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
    )
    self.classifier = nn.Sequential(
        nn.Flatten(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10),
    )

  def forward(self, x):
    return self.classifier(self.features(x))

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
LAB8_ACCURACY = 0.88
_DEFAULT_REGRESSION_THRESHOLD = LAB8_ACCURACY - 0.02
REGRESSION_THRESHOLD = float(
    os.environ.get("LAB10_REGRESSION_THRESHOLD", _DEFAULT_REGRESSION_THRESHOLD)
)
MEAN = 0.2860
STD = 0.3530
