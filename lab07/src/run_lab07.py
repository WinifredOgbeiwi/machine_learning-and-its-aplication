# Lab 7: pruning + distillation on Fashion-MNIST

import copy
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 1))

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
BATCH = 128


def log(msg):
  print(msg, flush=True)


class BigCNN(nn.Module):
  """~1M params baseline / teacher."""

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


class SmallCNN(nn.Module):
  """~100k params student."""

  def __init__(self):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
    )
    self.classifier = nn.Sequential(
        nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10),
    )

  def forward(self, x):
    return self.classifier(self.features(x))


def n_params(m):
  return sum(p.numel() for p in m.parameters())


def weight_modules(model):
  return [m for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.Linear)) and m.weight is not None]


def apply_mask(model, masks):
  with torch.no_grad():
    for m, mask in zip(weight_modules(model), masks):
      m.weight.data.mul_(mask)


def global_masks(model, sparsity):
  if sparsity <= 0:
    return [torch.ones_like(m.weight) for m in weight_modules(model)]
  all_w = torch.cat([m.weight.data.abs().flatten() for m in weight_modules(model)])
  k = int(sparsity * all_w.numel())
  thresh = torch.topk(all_w, k, largest=False).values.max()
  return [(m.weight.data.abs() > thresh).float() for m in weight_modules(model)]


def layer_masks(model, sparsity):
  masks = []
  for m in weight_modules(model):
    if sparsity <= 0:
      masks.append(torch.ones_like(m.weight))
      continue
    w = m.weight.data.abs().flatten()
    k = max(1, int(sparsity * w.numel()))
    thresh = torch.topk(w, k, largest=False).values.max()
    masks.append((m.weight.data.abs() > thresh).float())
  return masks


def structured_prune(model, frac):
  model = copy.deepcopy(model)
  for m in model.modules():
    if not isinstance(m, nn.Conv2d) or m.out_channels < 2:
      continue
    norms = m.weight.data.view(m.out_channels, -1).norm(dim=1)
    n_remove = int(frac * m.out_channels)
    if n_remove <= 0:
      continue
    kill = torch.topk(norms, n_remove, largest=False).indices
    with torch.no_grad():
      m.weight.data[kill] = 0
      if m.bias is not None:
        m.bias.data[kill] = 0
  return model


def structured_masks(model):
  masks = []
  for m in weight_modules(model):
    if isinstance(m, nn.Conv2d):
      alive = (m.weight.data.abs().view(m.out_channels, -1).sum(1) > 0).float()
      masks.append(alive.view(-1, 1, 1, 1).expand_as(m.weight).clone())
    else:
      masks.append(torch.ones_like(m.weight))
  return masks


def dense_size_bytes(model):
  path = os.path.join(RESULTS, "_tmp.pt")
  torch.save(model.state_dict(), path)
  size = os.path.getsize(path)
  os.remove(path)
  return size


def sparse_size_bytes(model):
  # nonzero values + int32 indices
  total = 0
  for p in model.parameters():
    nz = int((p != 0).sum())
    total += nz * (4 + 4)
  return total


def main():
  os.makedirs(RESULTS, exist_ok=True)

  log("--- data ---")
  tfm = transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize((0.2860,), (0.3530,)),
  ])
  train_full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tfm)
  test_set = datasets.FashionMNIST(DATA, train=False, download=True, transform=tfm)
  idx = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(42))
  train_loader = DataLoader(Subset(train_full, idx[:55000].tolist()), batch_size=BATCH, shuffle=True)
  val_loader = DataLoader(Subset(train_full, idx[55000:].tolist()), batch_size=BATCH)
  test_loader = DataLoader(test_set, batch_size=BATCH)

  def evaluate(model, loader=None):
    loader = test_loader if loader is None else loader
    model.eval()
    correct = total = 0
    with torch.no_grad():
      for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total

  def train_ce(model, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
      model.train()
      for x, y in train_loader:
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
      log(f"  epoch {ep} val={evaluate(model, val_loader):.4f}")

  def finetune_masked(model, masks, epochs=3):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
      model.train()
      for x, y in train_loader:
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        apply_mask(model, masks)
      log(f"    ft {ep}/{epochs} val={evaluate(model, val_loader):.4f}")

  def median_latency_ms(model, n=100):
    x = torch.randn(1, 1, 28, 28)
    model.eval()
    with torch.no_grad():
      _ = model(x)
      times = []
      for _ in range(n):
        t0 = time.perf_counter()
        _ = model(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)

  def report_model(tag, model):
    lat = median_latency_ms(model)
    dense_kb = dense_size_bytes(model) / 1024
    row = {
        "tag": tag,
        "acc": evaluate(model),
        "params": n_params(model),
        "dense_kb": dense_kb,
        "sparse_kb": sparse_size_bytes(model) / 1024,
        "latency_ms": lat,
        "energy_proxy": lat * dense_kb,
        "nonzero": int(sum((p != 0).sum().item() for p in model.parameters())),
    }
    log(
        f"{tag}: acc={row['acc']:.4f} params={row['params']} "
        f"dense={row['dense_kb']:.1f}KB sparse={row['sparse_kb']:.1f}KB "
        f"lat={row['latency_ms']:.3f}ms"
    )
    return row

  # TASK 1
  log("--- TASK 1: baseline ---")
  teacher = BigCNN()
  log(f"baseline params {n_params(teacher)}")
  ckpt = os.path.join(RESULTS, "baseline.pt")
  if os.path.isfile(ckpt):
    teacher.load_state_dict(torch.load(ckpt, map_location="cpu"))
    log("loaded existing baseline.pt")
  else:
    train_ce(teacher, epochs=5)
    torch.save(teacher.state_dict(), ckpt)
  baseline = report_model("baseline", teacher)

  # TASK 2
  log("--- TASK 2: pruning ---")
  SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
  global_curve, layer_curve = [], []
  pruned90 = None

  for s in SPARSITIES:
    m = copy.deepcopy(teacher)
    masks = global_masks(m, s)
    apply_mask(m, masks)
    if s > 0:
      finetune_masked(m, masks, 3)
    acc = evaluate(m)
    global_curve.append({"sparsity": s, "acc": acc})
    log(f"global s={s:.2f} acc={acc:.4f}")
    if abs(s - 0.9) < 1e-9:
      pruned90 = m

    m = copy.deepcopy(teacher)
    masks = layer_masks(m, s)
    apply_mask(m, masks)
    if s > 0:
      finetune_masked(m, masks, 3)
    acc = evaluate(m)
    layer_curve.append({"sparsity": s, "acc": acc})
    log(f"layer  s={s:.2f} acc={acc:.4f}")

  struct_curve = []
  for frac in [0.10, 0.25, 0.50]:
    m = structured_prune(teacher, frac)
    masks = structured_masks(m)
    apply_mask(m, masks)
    finetune_masked(m, masks, 3)
    acc = evaluate(m)
    nz = sum((p == 0).sum().item() for p in m.parameters())
    tot = sum(p.numel() for p in m.parameters())
    struct_curve.append({"filter_frac": frac, "weight_sparsity": nz / tot, "acc": acc})
    log(f"structured filters={frac:.0%} acc={acc:.4f} weight_spar={nz/tot:.3f}")

  # TASK 3
  log("--- TASK 3: latency / size ---")
  pruned_row = report_model("global_prune_0.9", pruned90)
  log("Unstructured sparsity shrinks sparse storage, but dense CPU kernels usually stay the same speed.")

  # TASK 4
  log("--- TASK 4: distillation ---")
  T, ALPHA = 4.0, 0.5

  def train_student(use_teacher, epochs=8):
    student = SmallCNN()
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    teacher.eval()
    for ep in range(1, epochs + 1):
      student.train()
      for x, y in train_loader:
        opt.zero_grad()
        logits_s = student(x)
        ce = F.cross_entropy(logits_s, y)
        if use_teacher:
          with torch.no_grad():
            logits_t = teacher(x)
          kl = F.kl_div(
              F.log_softmax(logits_s / T, dim=1),
              F.softmax(logits_t / T, dim=1),
              reduction="batchmean",
          ) * (T * T)
          loss = ALPHA * ce + (1 - ALPHA) * kl
        else:
          loss = ce
        loss.backward()
        opt.step()
      tag = "+KD" if use_teacher else ""
      log(f"  student{tag} ep {ep} val={evaluate(student, val_loader):.4f}")
    return student

  row_kd = report_model("student_kd", train_student(True))
  row_ce = report_model("student_ce", train_student(False))

  plt.figure(figsize=(8, 4))
  plt.plot([r["sparsity"] for r in global_curve], [r["acc"] for r in global_curve], "o-", label="global")
  plt.plot([r["sparsity"] for r in layer_curve], [r["acc"] for r in layer_curve], "s--", label="layer-wise")
  plt.plot([r["weight_sparsity"] for r in struct_curve], [r["acc"] for r in struct_curve], "^-", label="structured")
  plt.xlabel("sparsity")
  plt.ylabel("test accuracy")
  plt.title("Accuracy vs sparsity")
  plt.legend()
  plt.grid(True, alpha=0.4)
  plt.tight_layout()
  plt.savefig(os.path.join(RESULTS, "sparsity_curves.png"), dpi=140)
  plt.close()

  json.dump({
      "baseline": baseline,
      "global_pruning": global_curve,
      "layer_pruning": layer_curve,
      "structured_pruning": struct_curve,
      "pruned90": pruned_row,
      "student_kd": row_kd,
      "student_ce": row_ce,
  }, open(os.path.join(RESULTS, "metrics.json"), "w"), indent=2)
  log("done")


if __name__ == "__main__":
  main()
