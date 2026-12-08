
import copy
import json
import os
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.manual_seed(42)
np.random.seed(42)

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
LAB07_RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "lab07", "results")
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
BATCH = 128

def log(msg):
  print(msg, flush=True)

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

class SmallCNN(nn.Module):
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

class QuantizableCNN(nn.Module):

  def __init__(self):
    super().__init__()
    self.quant = torch.ao.quantization.QuantStub()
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
    self.dequant = torch.ao.quantization.DeQuantStub()

  def forward(self, x):
    x = self.quant(x)
    x = self.classifier(self.features(x))
    return self.dequant(x)

  def fuse_model(self):
    torch.ao.quantization.fuse_modules(
        self,
        [
            ["features.0", "features.1"],
            ["features.3", "features.4"],
            ["features.6", "features.7"],
            ["features.8", "features.9"],
            ["classifier.1", "classifier.2"],
        ],
        inplace=True,
    )

def n_params(m):
  return sum(p.numel() for p in m.parameters() if p is not None)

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

def model_size_bytes(model):
  path = os.path.join(RESULTS, "_tmp_size.pt")
  torch.save(model.state_dict(), path)
  size = os.path.getsize(path)
  os.remove(path)
  return size

def pick_backend():
  engines = torch.backends.quantized.supported_engines
  machine = platform.machine().lower()
  system = platform.system().lower()
  if "arm" in machine or "aarch" in machine or system == "darwin" and "arm" in machine:
    backend = "qnnpack" if "qnnpack" in engines else engines[-1]
  else:
    backend = "fbgemm" if "fbgemm" in engines else ("x86" if "x86" in engines else engines[-1])
  torch.backends.quantized.engine = backend
  return backend

def quantize_symmetric(w, bits, per_channel=False):
  qmax = (1 << (bits - 1)) - 1
  w = w.detach().float()
  if per_channel:
    flat = w.view(w.shape[0], -1)
    scale = flat.abs().amax(dim=1).clamp(min=1e-12) / qmax
    scale = scale.view(-1, *([1] * (w.ndim - 1)))
  else:
    scale = w.abs().max().clamp(min=1e-12) / qmax
  q = torch.clamp(torch.round(w / scale), -qmax, qmax)
  recon = q * scale
  mse = float(torch.mean((w - recon) ** 2))
  return recon, mse, float(scale.mean() if per_channel else scale)

def main():
  os.makedirs(RESULTS, exist_ok=True)
  backend = pick_backend()
  log(f"quant backend: {backend} | machine={platform.machine()} system={platform.system()}")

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
  cal_idx = idx[:500].tolist()
  cal_loader = DataLoader(Subset(train_full, cal_idx), batch_size=BATCH)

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

  def median_latency_ms(model, n=100, runner=None):
    x = torch.randn(1, 1, 28, 28)
    if runner is None:
      model.eval()
      with torch.no_grad():
        _ = model(x)
        times = []
        for _ in range(n):
          t0 = time.perf_counter()
          _ = model(x)
          times.append(time.perf_counter() - t0)
    else:
      times = runner(n)
    return float(np.median(times) * 1000)

  def report_row(tag, model, acc=None, size_bytes=None, lat=None, extra=None):
    if acc is None:
      acc = evaluate(model)
    if size_bytes is None:
      size_bytes = model_size_bytes(model)
    if lat is None:
      lat = median_latency_ms(model)
    row = {
        "tag": tag,
        "acc": acc,
        "size_kb": size_bytes / 1024,
        "latency_ms": lat,
    }
    if extra:
      row.update(extra)
    log(
        f"{tag}: acc={row['acc']:.4f} size={row['size_kb']:.1f}KB "
        f"lat={row['latency_ms']:.3f}ms"
    )
    return row

  log("--- TASK 1: manual weight quantization ---")
  teacher = BigCNN()
  ckpt = os.path.join(LAB07_RESULTS, "baseline.pt")
  if os.path.isfile(ckpt):
    teacher.load_state_dict(torch.load(ckpt, map_location="cpu"))
    log(f"loaded {ckpt}")
  else:
    log("no lab07 baseline; training 5 epochs")
    train_ce(teacher, 5)
    torch.save(teacher.state_dict(), os.path.join(RESULTS, "baseline.pt"))

  W = teacher.features[0].weight.data.clone()
  manual = {"shape": list(W.shape), "bits": {}}
  for bits in [8, 4, 2]:
    _, mse_t, scale_t = quantize_symmetric(W, bits, per_channel=False)
    _, mse_c, scale_c = quantize_symmetric(W, bits, per_channel=True)
    manual["bits"][str(bits)] = {
        "per_tensor_mse": mse_t,
        "per_channel_mse": mse_c,
        "per_tensor_scale": scale_t,
        "per_channel_mean_scale": scale_c,
        "scale_formula": f"max(|W|)/{(1 << (bits - 1)) - 1}",
        "zero_point": 0,
    }
    log(
        f"  {bits}-bit  per-tensor MSE={mse_t:.6e}  "
        f"per-channel MSE={mse_c:.6e}"
    )

  log("--- baseline ---")
  baseline = report_row("baseline", teacher, extra={"params": n_params(teacher)})
  torch.save(teacher.state_dict(), os.path.join(RESULTS, "baseline.pt"))

  log("--- recreate pruned 90% + distilled student ---")
  pruned_ckpt = os.path.join(RESULTS, "pruned90.pt")
  student_ckpt = os.path.join(RESULTS, "student_kd.pt")

  pruned = copy.deepcopy(teacher)
  if os.path.isfile(pruned_ckpt):
    pruned.load_state_dict(torch.load(pruned_ckpt, map_location="cpu"))
    log(f"loaded {pruned_ckpt}")
  else:
    masks = global_masks(pruned, 0.9)
    apply_mask(pruned, masks)
    finetune_masked(pruned, masks, 3)
    torch.save(pruned.state_dict(), pruned_ckpt)
  pruned_row = report_row("pruned", pruned)

  def train_student(epochs=8):
    student = SmallCNN()
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    T, ALPHA = 4.0, 0.5
    teacher.eval()
    for ep in range(1, epochs + 1):
      student.train()
      for x, y in train_loader:
        opt.zero_grad()
        logits_s = student(x)
        ce = F.cross_entropy(logits_s, y)
        with torch.no_grad():
          logits_t = teacher(x)
        kl = F.kl_div(
            F.log_softmax(logits_s / T, dim=1),
            F.softmax(logits_t / T, dim=1),
            reduction="batchmean",
        ) * (T * T)
        (ALPHA * ce + (1 - ALPHA) * kl).backward()
        opt.step()
      log(f"  student+KD ep {ep} val={evaluate(student, val_loader):.4f}")
    return student

  student = SmallCNN()
  if os.path.isfile(student_ckpt):
    student.load_state_dict(torch.load(student_ckpt, map_location="cpu"))
    log(f"loaded {student_ckpt}")
  else:
    student = train_student(8)
    torch.save(student.state_dict(), student_ckpt)
  distilled_row = report_row("distilled", student)

  log("--- TASK 2: dynamic PTQ ---")
  dyn = torch.ao.quantization.quantize_dynamic(
      copy.deepcopy(teacher), {nn.Linear}, dtype=torch.qint8
  )
  dyn_row = report_row(
      "dynamic_quant", dyn, extra={"backend": backend, "targets": "Linear"}
  )

  log("--- TASK 3: static PTQ (calibrate 500 train images) ---")
  qmodel = QuantizableCNN()
  qmodel.load_state_dict(teacher.state_dict())
  qmodel.eval()
  qmodel.fuse_model()
  qmodel.qconfig = torch.ao.quantization.get_default_qconfig(backend)
  torch.ao.quantization.prepare(qmodel, inplace=True)
  with torch.no_grad():
    for x, _ in cal_loader:
      qmodel(x)
  torch.ao.quantization.convert(qmodel, inplace=True)
  static_row = report_row(
      "static_quant",
      qmodel,
      extra={
          "backend": backend,
          "calibration_n": 500,
          "calibration_note": (
              "Calibration subset must mirror real input distributions "
              "(scale, contrast, class mix); biased calib → wrong activation "
              "ranges → clipped or wasted bins → accuracy drop."
          ),
      },
  )

  log("--- TASK 4: ONNX export ---")
  onnx_path = os.path.join(RESULTS, "baseline.onnx")
  dummy = torch.randn(1, 1, 28, 28)
  teacher.eval()
  torch.onnx.export(
      teacher,
      dummy,
      onnx_path,
      input_names=["input"],
      output_names=["logits"],
      opset_version=17,
  )
  with torch.no_grad():
    pt_out = teacher(dummy).numpy()
  sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
  ort_out = sess.run(None, {"input": dummy.numpy()})[0]
  max_abs = float(np.max(np.abs(pt_out - ort_out)))
  onnx_ok = max_abs < 1e-4
  log(f"  ONNX max|pt-ort|={max_abs:.3e}  pass={onnx_ok}")

  def ort_latency(n=100):
    x_np = dummy.numpy()
    _ = sess.run(None, {"input": x_np})
    times = []
    for _ in range(n):
      t0 = time.perf_counter()
      _ = sess.run(None, {"input": x_np})
      times.append(time.perf_counter() - t0)
    return times

  onnx_lat = median_latency_ms(None, runner=ort_latency)
  onnx_row = {
      "tag": "onnx_runtime",
      "acc": baseline["acc"],
      "size_kb": os.path.getsize(onnx_path) / 1024,
      "latency_ms": onnx_lat,
      "max_abs_diff": max_abs,
      "within_1e-4": onnx_ok,
  }
  log(f"onnx_runtime: size={onnx_row['size_kb']:.1f}KB lat={onnx_lat:.3f}ms")

  log("--- TASK 5: pruned/distilled + quant ---")
  pruned_dyn = torch.ao.quantization.quantize_dynamic(
      copy.deepcopy(pruned), {nn.Linear}, dtype=torch.qint8
  )
  pruned_dyn_row = report_row("pruned+dynamic_quant", pruned_dyn)

  dist_dyn = torch.ao.quantization.quantize_dynamic(
      copy.deepcopy(student), {nn.Linear}, dtype=torch.qint8
  )
  dist_dyn_row = report_row("distilled+dynamic_quant", dist_dyn)

  class QuantizableSmall(nn.Module):
    def __init__(self):
      super().__init__()
      self.quant = torch.ao.quantization.QuantStub()
      self.features = nn.Sequential(
          nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
          nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
          nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
          nn.AdaptiveAvgPool2d(1),
      )
      self.classifier = nn.Sequential(
          nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10),
      )
      self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
      x = self.quant(x)
      x = self.classifier(self.features(x))
      return self.dequant(x)

    def fuse_model(self):
      torch.ao.quantization.fuse_modules(
          self,
          [
              ["features.0", "features.1"],
              ["features.3", "features.4"],
              ["features.6", "features.7"],
              ["classifier.1", "classifier.2"],
          ],
          inplace=True,
      )

  qs = QuantizableSmall()
  qs.load_state_dict(student.state_dict())
  qs.eval()
  qs.fuse_model()
  qs.qconfig = torch.ao.quantization.get_default_qconfig(backend)
  torch.ao.quantization.prepare(qs, inplace=True)
  with torch.no_grad():
    for x, _ in cal_loader:
      qs(x)
  torch.ao.quantization.convert(qs, inplace=True)
  dist_static_row = report_row("distilled+static_quant", qs)

  variants = [
      baseline,
      pruned_row,
      distilled_row,
      dyn_row,
      static_row,
      pruned_dyn_row,
      dist_dyn_row,
      dist_static_row,
      onnx_row,
  ]

  fig, axes = plt.subplots(1, 2, figsize=(10, 4))
  labels = [v["tag"] for v in variants]
  accs = [v["acc"] for v in variants]
  lats = [v["latency_ms"] for v in variants]
  sizes = [v["size_kb"] for v in variants]
  for ax, xs, xlab in [
      (axes[0], lats, "latency (ms)"),
      (axes[1], sizes, "size (KB)"),
  ]:
    ax.scatter(xs, accs)
    for i, lab in enumerate(labels):
      ax.annotate(lab, (xs[i], accs[i]), fontsize=7, alpha=0.85)
    ax.set_xlabel(xlab)
    ax.set_ylabel("test accuracy")
    ax.grid(True, alpha=0.4)
  axes[0].set_title("Accuracy vs latency")
  axes[1].set_title("Accuracy vs size")
  plt.tight_layout()
  plt.savefig(os.path.join(RESULTS, "variant_tradeoffs.png"), dpi=140)
  plt.close()

  deploy = {
      "Cloud": "baseline or ONNX Runtime — highest accuracy; size/latency less critical",
      "Edge": "static_quant or pruned+dynamic_quant — good accuracy with smaller footprint",
      "Mobile": "distilled+dynamic_quant — ~100k params, INT8 Linear, low latency",
      "TinyML": "distilled+static_quant — smallest practical CPU variant here",
  }

  metrics = {
      "backend": backend,
      "manual_quantization": manual,
      "variants": variants,
      "onnx": {
          "path": "results/baseline.onnx",
          "max_abs_diff": max_abs,
          "within_1e-4": onnx_ok,
          "latency_ms": onnx_lat,
      },
      "deploy_choices": deploy,
      "calibration_rationale": static_row["calibration_note"],
  }
  json.dump(metrics, open(os.path.join(RESULTS, "metrics.json"), "w"), indent=2)
  log("done — wrote results/metrics.json and variant_tradeoffs.png")

if __name__ == "__main__":
  main()
