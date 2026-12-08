from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import requests

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results")
CONCURRENCY = [1, 10, 50, 100]
HOST = os.environ.get("LAB10_HOST", "http://127.0.0.1:8000")
RUN_SECONDS = int(os.environ.get("LAB10_LOCUST_SECONDS", "20"))

def log(msg):
  print(msg, flush=True)

def wait_healthy(timeout=60):
  t0 = time.time()
  while time.time() - t0 < timeout:
    try:
      r = requests.get(f"{HOST}/health", timeout=2)
      if r.status_code == 200 and r.json().get("model_loaded"):
        return True
    except Exception:
      pass
    time.sleep(0.5)
  return False

def run_locust(users: int):
  csv_prefix = os.path.join(RESULTS, f"locust_u{users}")
  cmd = [
      sys.executable, "-m", "locust",
      "-f", os.path.join(ROOT, "locustfile.py"),
      "--headless",
      "-u", str(users),
      "-r", str(max(1, users // 2)),
      "-t", f"{RUN_SECONDS}s",
      "--host", HOST,
      "--csv", csv_prefix,
      "--only-summary",
  ]
  log(f"--- concurrency={users} ---")
  subprocess.run(cmd, check=True, cwd=ROOT)
  stats_path = csv_prefix + "_stats.csv"
  import csv

  rows = list(csv.DictReader(open(stats_path, encoding="utf-8")))
  pick = None
  for row in rows:
    name = row.get("Name") or row.get("name") or ""
    if "predict" in name.lower():
      pick = row
      break
  if pick is None:
    for row in rows:
      if (row.get("Name") or "") == "Aggregated":
        pick = row
        break
  if pick is None:
    pick = rows[-1]

  def num(key_opts):
    for k in key_opts:
      if k in pick and pick[k] not in ("", "N/A", None):
        try:
          return float(pick[k])
        except ValueError:
          continue
    return None

  return {
      "concurrency": users,
      "requests": num(["Request Count", "request_count"]),
      "failures": num(["Failure Count", "failure_count"]),
      "p50_ms": num(["50%", "50%ile"]),
      "p95_ms": num(["95%", "95%ile"]),
      "p99_ms": num(["99%", "99%ile"]),
      "median_ms": num(["Median Response Time", "Median"]),
      "avg_ms": num(["Average Response Time", "Average"]),
  }

def main():
  os.makedirs(RESULTS, exist_ok=True)
  started_here = False
  proc = None
  if not wait_healthy(timeout=3):
    log("starting uvicorn...")
    env = os.environ.copy()
    env["LAB10_MODEL_PATH"] = os.path.abspath(
        os.path.join(ROOT, "..", "lab08", "results", "baseline.pt")
    )
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "app:app",
            "--host", "127.0.0.1", "--port", "8000",
        ],
        cwd=os.path.join(ROOT, "src"),
        env=env,
    )
    started_here = True
    assert wait_healthy(timeout=90), "API failed to become healthy"

  lab9_path = os.path.join(ROOT, "..", "lab09", "results", "metrics.json")
  lab9 = None
  if os.path.isfile(lab9_path):
    lab9 = json.load(open(lab9_path, encoding="utf-8"))["latency_single"]

  table = []
  try:
    for u in CONCURRENCY:
      table.append(run_locust(u))
      log(table[-1])
  finally:
    if started_here and proc is not None:
      proc.terminate()
      try:
        proc.wait(timeout=10)
      except subprocess.TimeoutExpired:
        proc.kill()

  out = {
      "host": HOST,
      "run_seconds": RUN_SECONDS,
      "online": table,
      "lab9_offline_single_sample_ms": lab9,
      "comparison_note": (
          "Online Locust latency includes HTTP + JSON + validation + logging; "
          "Lab 9 offline is in-process PyTorch only. Expect online >> offline."
      ),
  }
  path = os.path.join(RESULTS, "load_test.json")
  json.dump(out, open(path, "w", encoding="utf-8"), indent=2)
  log(f"wrote {path}")

if __name__ == "__main__":
  main()
