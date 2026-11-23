# Lab 5: check grads, moons train, eager vs trace, contiguity

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

sys.path.insert(0, os.path.dirname(__file__))
from autograd_engine import Value

np.random.seed(42)
torch.manual_seed(42)
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

# --- TASK 4: verify ((a*b+c)**2).relu() ---
print("--- TASK 4 ---")


def check(a0, b0, c0):
  a, b, c = Value(a0), Value(b0), Value(c0)
  out = ((a * b + c) ** 2).relu()
  out.backward()

  ta = torch.tensor(a0, dtype=torch.float64, requires_grad=True)
  tb = torch.tensor(b0, dtype=torch.float64, requires_grad=True)
  tc = torch.tensor(c0, dtype=torch.float64, requires_grad=True)
  (((ta * tb + tc) ** 2).relu()).backward()

  eps = 1e-6

  def f(x, y, z):
    t = (x * y + z) ** 2
    return t if t > 0 else 0.0

  diffs = [
      abs(a.grad - ta.grad.item()),
      abs(b.grad - tb.grad.item()),
      abs(c.grad - tc.grad.item()),
      abs(a.grad - (f(a0 + eps, b0, c0) - f(a0 - eps, b0, c0)) / (2 * eps)),
      abs(b.grad - (f(a0, b0 + eps, c0) - f(a0, b0 - eps, c0)) / (2 * eps)),
      abs(c.grad - (f(a0, b0, c0 + eps) - f(a0, b0, c0 - eps)) / (2 * eps)),
  ]
  return max(diffs)


max_diff = max(check(*c) for c in [(2, -3, 1), (0.5, 0.5, -0.1), (-1.2, 0.8, 0.3), (1, 1, -3)])
print("max abs diff", max_diff)
assert max_diff < 1e-6

# --- TASK 5: tiny net on moons ---
print("--- TASK 5 ---")
X, y = make_moons(200, noise=0.2, random_state=42)
N, EPOCHS, LR, H = 60, 30, 0.1, 8
Xs, ys = X[:N], y[:N]


def make_params():
  rng = np.random.default_rng(42)
  W1 = [[Value(rng.normal(0, 0.5)) for _ in range(H)] for _ in range(2)]
  b1 = [Value(0) for _ in range(H)]
  W2 = [Value(rng.normal(0, 0.5)) for _ in range(H)]
  return W1, b1, W2, Value(0)


def forward(x0, x1, W1, b1, W2, b2):
  h = [(W1[0][j] * x0 + W1[1][j] * x1 + b1[j]).relu() for j in range(H)]
  out = b2
  for j in range(H):
    out = out + W2[j] * h[j]
  return out.sigmoid()


def bce(p, yt):
  p = p * (1 - 2e-6) + 1e-6
  return -(yt * p.log() + (1 - yt) * (1 - p).log())


def train_ours():
  W1, b1, W2, b2 = make_params()
  params = [b2] + b1 + W2 + [w for row in W1 for w in row]
  for _ in range(EPOCHS):
    loss = Value(0)
    for i in range(N):
      loss = loss + bce(forward(Value(Xs[i, 0]), Value(Xs[i, 1]), W1, b1, W2, b2), float(ys[i]))
    loss = loss * (1 / N)
    for p in params:
      p.grad = 0
    loss.backward()
    for p in params:
      p.data -= LR * p.grad
  return loss.data


class Tiny(nn.Module):
  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(2, H), nn.ReLU(), nn.Linear(H, 1))

  def forward(self, x):
    return self.net(x).squeeze(-1)


def train_torch():
  torch.manual_seed(42)
  m = Tiny()
  opt = torch.optim.SGD(m.parameters(), lr=LR)
  crit = nn.BCEWithLogitsLoss()
  xt, yt = torch.tensor(Xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)
  for _ in range(EPOCHS):
    opt.zero_grad()
    loss = crit(m(xt), yt)
    loss.backward()
    opt.step()
  return loss.item()


def median_time(fn):
  times = []
  for _ in range(5):
    t0 = time.perf_counter()
    out = fn()
    times.append(time.perf_counter() - t0)
  return np.median(times), out


_ = train_ours()
_ = train_torch()
ours_t, _ = median_time(train_ours)
torch_t, _ = median_time(train_torch)
print(f"ours {ours_t*1000:.1f} ms | torch {torch_t*1000:.1f} ms | ~{ours_t/torch_t:.0f}x")

# --- TASK 6: eager vs trace + contiguity ---
print("--- TASK 6 ---")
model = Tiny().eval()
x = torch.randn(64, 2)


def bench(fn):
  for _ in range(5):
    fn()
  times = []
  for _ in range(20):
    t0 = time.perf_counter()
    fn()
    times.append(time.perf_counter() - t0)
  return float(np.median(times) * 1000)


def eager():
  with torch.no_grad():
    for _ in range(200):
      _ = model(x)


eager_ms = bench(eager)
try:
  compiled = torch.compile(Tiny().eval())
  with torch.no_grad():
    _ = compiled(x)
  mode = "compile"

  def run_c():
    with torch.no_grad():
      for _ in range(200):
        _ = compiled(x)
except Exception:
  traced = torch.jit.trace(model, x)
  mode = "trace"

  def run_c():
    with torch.no_grad():
      for _ in range(200):
        _ = traced(x)

compiled_ms = bench(run_c)
print(f"eager {eager_ms:.2f} ms | {mode} {compiled_ms:.2f} ms")

A = torch.randn(4096, 4096)
B = A.t()  # non-contiguous view


def rowsum(mat):
  _ = mat.sum(1)
  times = []
  for _ in range(20):
    t0 = time.perf_counter()
    _ = mat.sum(1)
    times.append(time.perf_counter() - t0)
  return float(np.median(times) * 1000)


c_ms, nc_ms = rowsum(A), rowsum(B)
print(f"contig {c_ms:.2f} ms | non-contig {nc_ms:.2f} ms ({nc_ms/c_ms:.1f}x)")
print("done")
