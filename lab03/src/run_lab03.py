# Lab 3: MLP vs CNN vs Attention on Fashion-MNIST

import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from thop import profile
from torch.utils.data import DataLoader, Subset
from torchinfo import summary
from torchvision import datasets, transforms

np.random.seed(42)
torch.manual_seed(42)

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
os.makedirs(RESULTS, exist_ok=True)

BATCH, EPOCHS, LR = 128, 5, 1e-3


# --- models ---
class MLP(nn.Module):
  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 10),
    )

  def forward(self, x):
    return self.net(x)


class CNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    )
    self.fc = nn.Linear(32 * 7 * 7, 10)

  def forward(self, x):
    return self.fc(torch.flatten(self.features(x), 1))


class AttentionNet(nn.Module):
  def __init__(self):
    super().__init__()
    self.proj = nn.Linear(49, 64)
    layer = nn.TransformerEncoderLayer(64, nhead=4, dim_feedforward=128, batch_first=True)
    self.encoder = nn.TransformerEncoder(layer, num_layers=2)
    self.head = nn.Linear(64, 10)

  def forward(self, x):
    b = x.size(0)
    # 28x28 -> 16 patches of 7x7
    x = x.view(b, 1, 4, 7, 4, 7).permute(0, 2, 4, 1, 3, 5).contiguous().view(b, 16, 49)
    x = self.encoder(self.proj(x))
    return self.head(x.mean(1))


# --- TASK 1: data ---
print("--- TASK 1 ---")
tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])
train_full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tfm)
test_set = datasets.FashionMNIST(DATA, train=False, download=True, transform=tfm)
idx = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(42))
train_set = Subset(train_full, idx[:55000].tolist())
val_set = Subset(train_full, idx[55000:].tolist())
train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH)
test_loader = DataLoader(test_set, batch_size=BATCH)
print(f"train={len(train_set)} val={len(val_set)} test={len(test_set)}")


def evaluate(model, loader):
  model.eval()
  correct = total = 0
  with torch.no_grad():
    for x, y in loader:
      correct += (model(x).argmax(1) == y).sum().item()
      total += y.size(0)
  return correct / total


def median_ms(model, bs, n):
  x = torch.randn(bs, 1, 28, 28)
  model.eval()
  with torch.no_grad():
    _ = model(x)
    times = []
    for _ in range(n):
      t0 = time.perf_counter()
      _ = model(x)
      times.append(time.perf_counter() - t0)
  return float(np.median(times) * 1000)


# --- TASK 2 + 3: models, params, FLOPs, latency ---
print("--- TASK 2 & 3 ---")
hand = {
    "linear": 2 * 784 * 256,
    "conv": 2 * 3 * 3 * 1 * 16 * 28 * 28,
    "attn": 2 * 16 * 64 * 3 * 64 + 2 * 16 * 16 * 64 + 2 * 16 * 16 * 64 + 2 * 16 * 64 * 64,
}
json.dump(hand, open(os.path.join(RESULTS, "hand_flops.json"), "w"), indent=2)
print("hand FLOPs", hand)

rows = []
dummy = torch.randn(1, 1, 28, 28)
for name, Model in [("MLP", MLP), ("CNN", CNN), ("Attention", AttentionNet)]:
  model = Model()
  with open(os.path.join(RESULTS, f"summary_{name.lower()}.txt"), "w") as f:
    old, sys.stdout = sys.stdout, f
    summary(model, input_size=(1, 1, 28, 28))
    sys.stdout = old

  params = sum(p.numel() for p in model.parameters())
  flops, _ = profile(model, inputs=(dummy.clone(),), verbose=False)
  lat1 = median_ms(model, 1, 100)
  lat128 = median_ms(model, 128, 20)
  print(f"{name}: params={params} thop={int(flops)} lat1={lat1:.3f} lat128={lat128:.3f}")

  # --- TASK 4: train 5 epochs ---
  model = Model()
  opt = torch.optim.Adam(model.parameters(), lr=LR)
  loss_fn = nn.CrossEntropyLoss()
  for ep in range(1, EPOCHS + 1):
    model.train()
    for x, y in train_loader:
      opt.zero_grad()
      loss_fn(model(x), y).backward()
      opt.step()
    print(f"  epoch {ep} val={evaluate(model, val_loader):.4f}")

  test_acc = evaluate(model, test_loader)
  rows.append((name, params, int(flops), lat1, lat128, test_acc))
  print(f"  test_acc={test_acc:.4f}\n")

# --- TASK 5: plots ---
print("--- TASK 5 ---")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for name, params, _, lat1, _, acc in rows:
  ax[0].scatter(params, acc * 100)
  ax[0].annotate(name, (params, acc * 100))
  ax[1].scatter(lat1, acc * 100)
  ax[1].annotate(name, (lat1, acc * 100))
ax[0].set_xlabel("params")
ax[0].set_ylabel("test acc %")
ax[0].set_title("acc vs params")
ax[1].set_xlabel("latency ms (batch=1)")
ax[1].set_ylabel("test acc %")
ax[1].set_title("acc vs latency")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "tradeoff_plots.png"), dpi=150)
plt.close()
print("done")
