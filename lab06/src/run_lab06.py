# Lab 6 studies: profile, workers, batch, schedulers, accum, resume

import json
import os
import sys
import time
from copy import deepcopy

import matplotlib.pyplot as plt
import psutil
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, os.path.dirname(__file__))
from train import CNN, get_loaders, load_config, set_seed, train_loop

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(os.path.join(RESULTS, "checkpoints"), exist_ok=True)
BASE = load_config(os.path.join(ROOT, "config.yaml"))
proc = psutil.Process()


def main():
  # TASK 1
  print("--- TASK 1 ---")
  cfg = deepcopy(BASE)
  cfg["checkpoint_name"] = "baseline.pt"
  r1 = train_loop(cfg, run_name="baseline")
  print("test_acc", r1["test_acc"])

  # TASK 2: profile one epoch
  print("--- TASK 2 ---")
  set_seed(BASE["seed"])
  model = CNN()
  opt = torch.optim.Adam(model.parameters(), lr=BASE["lr"])
  loss_fn = nn.CrossEntropyLoss()
  loader, _, _ = get_loaders(BASE, num_workers=0)
  for i, (x, y) in enumerate(loader):  # warm-up
    loss_fn(model(x), y).backward()
    opt.step()
    opt.zero_grad()
    if i >= 1:
      break

  times = {"data": 0.0, "forward": 0.0, "backward": 0.0, "optimizer": 0.0}
  it = iter(loader)
  with profile(activities=[ProfilerActivity.CPU]):
    for _ in range(len(loader)):
      t0 = time.perf_counter()
      x, y = next(it)
      times["data"] += time.perf_counter() - t0

      t0 = time.perf_counter()
      with record_function("forward"):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
      times["forward"] += time.perf_counter() - t0

      t0 = time.perf_counter()
      with record_function("backward"):
        loss.backward()
      times["backward"] += time.perf_counter() - t0

      t0 = time.perf_counter()
      with record_function("optimizer"):
        opt.step()
      times["optimizer"] += time.perf_counter() - t0
  total = sum(times.values()) or 1
  share = {k: round(v / total, 3) for k, v in times.items()}
  print("share", share)

  # TASK 3: workers
  print("--- TASK 3 ---")
  worker_rows = []
  for nw in [0, 1, 2, 4, 8]:
    try:
      set_seed(42)
      loader, _, _ = get_loaders(BASE, num_workers=nw)
      model = CNN()
      opt = torch.optim.Adam(model.parameters(), lr=BASE["lr"])
      loss_fn = nn.CrossEntropyLoss()
      t0 = time.perf_counter()
      data_t = 0.0
      it = iter(loader)
      for _ in range(len(loader)):
        td = time.perf_counter()
        x, y = next(it)
        data_t += time.perf_counter() - td
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
      wall = time.perf_counter() - t0
      worker_rows.append({"num_workers": nw, "epoch_s": wall, "data_s": data_t})
      print(f"workers={nw} epoch={wall:.2f}s data={data_t:.2f}s")
    except Exception as e:
      print("workers", nw, "failed:", e)

  ok = [r for r in worker_rows if "epoch_s" in r]
  plt.figure()
  plt.plot([r["num_workers"] for r in ok], [r["epoch_s"] for r in ok], "o-", label="epoch")
  plt.plot([r["num_workers"] for r in ok], [r["data_s"] for r in ok], "s--", label="data")
  plt.xlabel("num_workers"); plt.ylabel("seconds"); plt.legend()
  plt.savefig(os.path.join(RESULTS, "workers_plot.png"), dpi=120)
  plt.close()

  # TASK 4: batch size
  print("--- TASK 4 ---")
  batch_rows = []
  for bs in [32, 64, 128, 256, 512]:
    c = deepcopy(BASE)
    c.update(batch_size=bs, epochs=5, checkpoint_name=f"bs{bs}.pt", mlflow_experiment="lab06_batch")
    rss0 = proc.memory_info().rss / 1024 ** 2
    r = train_loop(c, run_name=f"bs{bs}")
    rss1 = proc.memory_info().rss / 1024 ** 2
    batch_rows.append({"bs": bs, "thr": r["throughput_samples_s"], "rss": max(rss0, rss1), "acc": r["test_acc"]})
    print(f"bs={bs} thr={r['throughput_samples_s']:.1f} acc={r['test_acc']:.4f}")

  # TASK 5: schedulers
  print("--- TASK 5 ---")
  sched_rows = []
  for opt_name in ["adam", "sgd"]:
    for sched in ["StepLR", "CosineAnnealingLR", "ReduceLROnPlateau"]:
      c = deepcopy(BASE)
      c.update(optimizer=opt_name, scheduler=sched, epochs=10,
               lr=0.001 if opt_name == "adam" else 0.05,
               checkpoint_name=f"{opt_name}_{sched}.pt", mlflow_experiment="lab06_sched")
      r = train_loop(c, run_name=f"{opt_name}_{sched}")
      sched_rows.append({"opt": opt_name, "sched": sched, "acc": r["test_acc"]})
      print(opt_name, sched, r["test_acc"])

  # TASK 6: grad accum
  print("--- TASK 6 ---")
  c1 = deepcopy(BASE); c1.update(batch_size=256, grad_accum_steps=1, epochs=5, checkpoint_name="true256.pt", mlflow_experiment="lab06_accum")
  c2 = deepcopy(BASE); c2.update(batch_size=64, grad_accum_steps=4, epochs=5, checkpoint_name="acc64x4.pt", mlflow_experiment="lab06_accum")
  r_true, r_acc = train_loop(c1, run_name="true256"), train_loop(c2, run_name="acc64x4")
  print("true256", r_true["test_acc"], "accum", r_acc["test_acc"])

  # TASK 7: resume
  print("--- TASK 7 ---")
  c = deepcopy(BASE)
  c.update(epochs=6, checkpoint_name="resume.pt", mlflow_experiment="lab06_resume")
  part = train_loop(c, stop_after_epoch=3, run_name="stop3")
  full = train_loop(c, resume_path=part["checkpoint"], run_name="resume")
  print("before", part["history"]["val_acc"])
  print("after", full["history"]["val_acc"])
  plt.figure()
  plt.plot(range(1, len(full["history"]["val_acc"]) + 1), full["history"]["val_acc"], "o-")
  plt.axvline(3.5, linestyle="--")
  plt.xlabel("epoch"); plt.ylabel("val acc")
  plt.savefig(os.path.join(RESULTS, "resume_curve.png"), dpi=120)
  plt.close()

  json.dump({
      "baseline": r1["test_acc"], "profile": share, "workers": worker_rows,
      "batch": batch_rows, "schedulers": sched_rows,
      "accum": {"true256": r_true["test_acc"], "acc64x4": r_acc["test_acc"]},
      "resume": full["history"]["val_acc"],
  }, open(os.path.join(RESULTS, "metrics.json"), "w"), indent=2)
  print("done")


if __name__ == "__main__":
  main()
