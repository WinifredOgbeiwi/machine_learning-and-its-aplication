
import json
import os
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from codecarbon import EmissionsTracker
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42
WARMUP = 10
REPS = 100
torch.manual_seed(SEED)
np.random.seed(SEED)

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
LAB08 = os.path.join(os.path.dirname(__file__), "..", "..", "lab08", "results")
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")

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

def percentiles_ms(times_s):
  arr = np.asarray(times_s) * 1000
  return {
      "p50_ms": float(np.percentile(arr, 50)),
      "p95_ms": float(np.percentile(arr, 95)),
      "p99_ms": float(np.percentile(arr, 99)),
      "mean_ms": float(arr.mean()),
      "std_ms": float(arr.std()),
      "min_ms": float(arr.min()),
      "max_ms": float(arr.max()),
  }

def time_pytorch(model, x, warmup=WARMUP, reps=REPS):
  model.eval()
  with torch.no_grad():
    for _ in range(warmup):
      _ = model(x)
    times = []
    for _ in range(reps):
      t0 = time.perf_counter()
      _ = model(x)
      times.append(time.perf_counter() - t0)
  return times

def time_ort(sess, x_np, warmup=WARMUP, reps=REPS):
  for _ in range(warmup):
    _ = sess.run(None, {"input": x_np})
  times = []
  for _ in range(reps):
    t0 = time.perf_counter()
    _ = sess.run(None, {"input": x_np})
    times.append(time.perf_counter() - t0)
  return times

def cold_start_pytorch(model, x):
  model.eval()
  with torch.no_grad():
    t0 = time.perf_counter()
    _ = model(x)
    return time.perf_counter() - t0

def main():
  os.makedirs(RESULTS, exist_ok=True)
  max_threads = os.cpu_count() or 1
  torch.set_num_threads(max_threads)

  machine = {
      "cpu": "AMD Ryzen 5 7530U with Radeon Graphics",
      "cores": 6,
      "logical_processors": 12,
      "os": f"{platform.system()} {platform.release()}",
      "python": platform.python_version(),
      "torch": torch.__version__,
      "onnxruntime": ort.__version__,
      "seed": SEED,
      "warmup": WARMUP,
      "reps": REPS,
      "protocol": "lab09/protocol.md",
  }
  log(f"machine: {machine['cpu']} | threads={max_threads}")

  model = BigCNN()
  ckpt = os.path.join(LAB08, "baseline.pt")
  model.load_state_dict(torch.load(ckpt, map_location="cpu"))
  model.eval()
  x1 = torch.randn(1, 1, 28, 28)

  log("--- TASK 2: single-sample latency ---")
  cold_s = cold_start_pytorch(model, x1)
  times = time_pytorch(model, x1)
  lat = percentiles_ms(times)
  lat["cold_start_ms"] = cold_s * 1000
  log(
      f"  cold={lat['cold_start_ms']:.3f}ms  "
      f"p50={lat['p50_ms']:.3f} p95={lat['p95_ms']:.3f} p99={lat['p99_ms']:.3f}ms"
  )

  plt.figure(figsize=(7, 4))
  plt.hist(np.asarray(times) * 1000, bins=25, edgecolor="black", alpha=0.75)
  plt.axvline(lat["p50_ms"], color="C1", ls="--", label=f"p50={lat['p50_ms']:.2f}")
  plt.axvline(lat["p95_ms"], color="C2", ls="--", label=f"p95={lat['p95_ms']:.2f}")
  plt.axvline(lat["p99_ms"], color="C3", ls="--", label=f"p99={lat['p99_ms']:.2f}")
  plt.axvline(lat["cold_start_ms"], color="k", ls=":", label=f"cold={lat['cold_start_ms']:.2f}")
  plt.xlabel("latency (ms)")
  plt.ylabel("count")
  plt.title("Single-sample latency histogram (warmup=10, n=100)")
  plt.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(RESULTS, "latency_hist.png"), dpi=140)
  plt.close()

  log("--- TASK 3: throughput vs batch ---")
  batches = [1, 2, 4, 8, 16, 32, 64, 128]
  throughput = []
  for b in batches:
    xb = torch.randn(b, 1, 28, 28)
    t = time_pytorch(model, xb)
    mean_s = float(np.mean(t))
    samp_s = b / mean_s
    row = {"batch": b, "mean_latency_ms": mean_s * 1000, "throughput_samples_s": samp_s}
    throughput.append(row)
    log(f"  batch={b:3d}  lat={row['mean_latency_ms']:.3f}ms  thr={samp_s:.1f} samp/s")

  thr_vals = [r["throughput_samples_s"] for r in throughput]
  plateau_batch = batches[-1]
  for i in range(1, len(thr_vals)):
    gain = (thr_vals[i] - thr_vals[i - 1]) / max(thr_vals[i - 1], 1e-9)
    if gain < 0.05:
      plateau_batch = batches[i]
      break

  plt.figure(figsize=(7, 4))
  plt.plot(batches, thr_vals, "o-")
  plt.axvline(plateau_batch, color="C3", ls="--", label=f"plateau≈{plateau_batch}")
  plt.xscale("log", base=2)
  plt.xlabel("batch size")
  plt.ylabel("throughput (samples/s)")
  plt.title("Throughput vs batch size")
  plt.grid(True, alpha=0.4)
  plt.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(RESULTS, "throughput_batch.png"), dpi=140)
  plt.close()

  log("--- TASK 4: thread scaling ---")
  thread_counts = [1, 2, 4, 8, max_threads]
  thread_counts = sorted(set(thread_counts))
  thread_rows = []
  baseline_t = None
  for nt in thread_counts:
    torch.set_num_threads(nt)
    t = time_pytorch(model, x1)
    mean_s = float(np.mean(t))
    if baseline_t is None:
      baseline_t = mean_s
    speedup = baseline_t / mean_s
    ideal = float(nt)
    row = {
        "threads": nt,
        "mean_latency_ms": mean_s * 1000,
        "speedup": speedup,
        "ideal_speedup": ideal,
    }
    thread_rows.append(row)
    log(f"  threads={nt:2d}  lat={row['mean_latency_ms']:.3f}ms  speedup={speedup:.2f}x (ideal {ideal:.0f}x)")

  torch.set_num_threads(max_threads)

  plt.figure(figsize=(7, 4))
  plt.plot([r["threads"] for r in thread_rows], [r["speedup"] for r in thread_rows], "o-", label="measured")
  plt.plot([r["threads"] for r in thread_rows], [r["ideal_speedup"] for r in thread_rows], "s--", label="ideal linear")
  plt.xlabel("CPU threads")
  plt.ylabel("speedup vs 1 thread")
  plt.title("Thread scaling vs ideal")
  plt.grid(True, alpha=0.4)
  plt.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(RESULTS, "thread_speedup.png"), dpi=140)
  plt.close()

  log("--- TASK 5: roofline microbenchmarks ---")
  peak_flops = 432e9
  peak_bw = 51.2e9
  ridge = peak_flops / peak_bw

  gemm_rows = []
  for n in [128, 256, 512, 1024, 2048]:
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    for _ in range(3):
      _ = a @ b
    times_g = []
    reps_g = 50 if n <= 512 else 10
    for _ in range(reps_g):
      t0 = time.perf_counter()
      _ = a @ b
      times_g.append(time.perf_counter() - t0)
    tmean = float(np.mean(times_g))
    flops = 2.0 * (n ** 3) / tmean
    intensity = (2.0 * n ** 3) / (3.0 * n * n * 4)
    bound = "compute-bound" if intensity >= ridge else "memory-bound"
    frac_peak = flops / peak_flops
    gemm_rows.append({
        "n": n,
        "time_s": tmean,
        "achieved_flops": flops,
        "achieved_gflops": flops / 1e9,
        "arithmetic_intensity": intensity,
        "ridge_flop_per_byte": ridge,
        "classification": "compute-bound" if intensity >= ridge else "memory-bound",
        "frac_of_peak_flops": frac_peak,
    })
    log(
        f"  GEMM n={n}: {flops/1e9:.1f} GFLOP/s  AI={intensity:.2f}  "
        f"→ {gemm_rows[-1]['classification']}"
    )

  bw_rows = []
  for n_elem in [1_000_000, 4_000_000, 16_000_000]:
    a = torch.randn(n_elem)
    b = torch.randn(n_elem)
    for _ in range(3):
      _ = a + b
    times_e = []
    for _ in range(30):
      t0 = time.perf_counter()
      _ = a + b
      times_e.append(time.perf_counter() - t0)
    tmean = float(np.mean(times_e))
    bw = 3 * 4 * n_elem / tmean
    intensity = 1.0 / 12.0
    bw_rows.append({
        "n": n_elem,
        "time_s": tmean,
        "achieved_bw_GBs": bw / 1e9,
        "arithmetic_intensity": intensity,
        "classification": "memory-bound",
        "frac_of_peak_bw": bw / peak_bw,
    })
    log(f"  add N={n_elem}: {bw/1e9:.1f} GB/s → memory-bound")

  fig, ax = plt.subplots(figsize=(7, 5))
  ai_line = np.logspace(-2, 3, 200)
  roof = np.minimum(peak_bw * ai_line, peak_flops) / 1e9
  ax.loglog(ai_line, roof, "k-", label="roofline")
  ax.axvline(ridge, color="gray", ls=":", label=f"ridge={ridge:.1f}")
  for r in gemm_rows:
    ax.scatter(r["arithmetic_intensity"], r["achieved_gflops"], marker="o")
    ax.annotate(f"GEMM{r['n']}", (r["arithmetic_intensity"], r["achieved_gflops"]), fontsize=7)
  for r in bw_rows:
    ach_gflops = (r["n"] / r["time_s"]) / 1e9
    ax.scatter(r["arithmetic_intensity"], ach_gflops, marker="^")
    ax.annotate(f"add{r['n']//10**6}M", (r["arithmetic_intensity"], ach_gflops), fontsize=7)
  ax.set_xlabel("arithmetic intensity (FLOP/byte)")
  ax.set_ylabel("performance (GFLOP/s)")
  ax.set_title("Roofline-style (Ryzen 5 7530U peaks)")
  ax.grid(True, which="both", alpha=0.3)
  ax.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(RESULTS, "roofline.png"), dpi=140)
  plt.close()

  log("--- TASK 6: CodeCarbon energy/carbon ---")
  tfm = transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize((0.2860,), (0.3530,)),
  ])
  train_set = datasets.FashionMNIST(DATA, train=True, download=True, transform=tfm)
  idx = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(SEED))[:2048]
  loader = DataLoader(Subset(train_set, idx.tolist()), batch_size=128, shuffle=True)

  train_model = BigCNN()
  opt = torch.optim.Adam(train_model.parameters(), lr=1e-3)
  loss_fn = nn.CrossEntropyLoss()

  tracker_train = EmissionsTracker(
      project_name="lab09_train",
      output_dir=RESULTS,
      output_file="emissions_train.csv",
      measure_power_secs=1,
      log_level="error",
      save_to_file=True,
  )
  tracker_train.start()
  train_model.train()
  for x, y in loader:
    opt.zero_grad()
    loss_fn(train_model(x), y).backward()
    opt.step()
  train_em = tracker_train.stop()

  tracker_inf = EmissionsTracker(
      project_name="lab09_infer",
      output_dir=RESULTS,
      output_file="emissions_infer.csv",
      measure_power_secs=1,
      log_level="error",
      save_to_file=True,
  )
  tracker_inf.start()
  model.eval()
  with torch.no_grad():
    for _ in range(500):
      _ = model(x1)
  inf_em = tracker_inf.stop()

  def carbon_summary(tracker, emissions_kg, tag):
    data = tracker.final_emissions_data
    energy = float(data.energy_consumed) if data is not None else None
    return {
        "tag": tag,
        "emissions_kg": float(emissions_kg) if emissions_kg is not None else None,
        "energy_kwh": energy,
        "note": (
            "Estimate only: CodeCarbon uses power models / grid carbon intensity, "
            "not a hardware wattmeter; short runs amplify relative error."
        ),
    }

  carbon = {
      "training_one_pass_2048": carbon_summary(tracker_train, train_em, "train"),
      "inference_500": carbon_summary(tracker_inf, inf_em, "infer"),
  }
  log(f"  train: {carbon['training_one_pass_2048']}")
  log(f"  infer: {carbon['inference_500']}")

  log("--- TASK 7: PyTorch vs ONNX Runtime ---")
  onnx_path = os.path.join(LAB08, "baseline.onnx")
  sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
  x_np = x1.numpy()

  pt_runs = [percentiles_ms(time_pytorch(model, x1)) for _ in range(3)]
  ort_runs = [percentiles_ms(time_ort(sess, x_np)) for _ in range(3)]
  pt_p50 = [r["p50_ms"] for r in pt_runs]
  ort_p50 = [r["p50_ms"] for r in ort_runs]
  pt_mean = float(np.mean(pt_p50))
  ort_mean = float(np.mean(ort_p50))
  pt_spread = float(np.std(pt_p50))
  ort_spread = float(np.std(ort_p50))
  delta = abs(pt_mean - ort_mean)
  exceeds = delta > (pt_spread + ort_spread) and delta > 0.05 * min(pt_mean, ort_mean)
  compare = {
      "pytorch_p50_runs_ms": pt_p50,
      "onnx_p50_runs_ms": ort_p50,
      "pytorch_mean_p50_ms": pt_mean,
      "onnx_mean_p50_ms": ort_mean,
      "pytorch_run_std_ms": pt_spread,
      "onnx_run_std_ms": ort_spread,
      "abs_delta_ms": delta,
      "difference_exceeds_variation": exceeds,
      "winner": "onnxruntime" if ort_mean < pt_mean else "pytorch",
  }
  log(
      f"  PT p50≈{pt_mean:.3f}±{pt_spread:.3f}  ORT p50≈{ort_mean:.3f}±{ort_spread:.3f}  "
      f"|Δ|={delta:.3f} exceeds_var={exceeds}"
  )

  metrics = {
      "machine": machine,
      "latency_single": lat,
      "throughput_by_batch": throughput,
      "throughput_plateau_batch": plateau_batch,
      "thread_scaling": thread_rows,
      "roofline": {
          "peak_flops_GFLOPs": peak_flops / 1e9,
          "peak_bw_GBs": peak_bw / 1e9,
          "ridge_flop_per_byte": ridge,
          "peak_source": (
              "Ryzen 5 7530U: ~6c×4.5GHz×16 FP32 FLOP/cyc ≈ 432 GFLOP/s; "
              "DDR4-3200 dual-channel ≈ 51.2 GB/s"
          ),
          "gemm": gemm_rows,
          "elementwise_add": bw_rows,
      },
      "carbon": carbon,
      "pytorch_vs_onnx": compare,
  }
  json.dump(metrics, open(os.path.join(RESULTS, "metrics.json"), "w"), indent=2)
  log("done — wrote results/metrics.json and plots")

if __name__ == "__main__":
  main()
