from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB10 = ROOT / "lab10"
RESULTS = LAB10 / "results"
MODEL = ROOT / "lab08" / "results" / "baseline.pt"
PY = sys.executable

def _run(env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
  env = os.environ.copy()
  env["LAB10_MODEL_PATH"] = str(MODEL)
  if env_extra:
    env.update(env_extra)
  return subprocess.run(
      [PY, "-m", "pytest", "-q", "tests"],
      cwd=str(LAB10),
      env=env,
      capture_output=True,
      text=True,
  )

def main() -> int:
  RESULTS.mkdir(parents=True, exist_ok=True)
  stamp = datetime.now(timezone.utc).isoformat()

  print("=== CI local: passing run (default threshold) ===")
  ok = _run()
  (RESULTS / "ci_local_pass.log").write_text(
      ok.stdout + ok.stderr, encoding="utf-8"
  )
  print(ok.stdout + ok.stderr)
  if ok.returncode != 0:
    print("ERROR: expected passing CI run to succeed", file=sys.stderr)
    return 1

  print("=== CI local: deliberate fail (REGRESSION_THRESHOLD=0.99) ===")
  bad = _run({"LAB10_REGRESSION_THRESHOLD": "0.99"})
  (RESULTS / "ci_local_fail.log").write_text(
      bad.stdout + bad.stderr, encoding="utf-8"
  )
  print(bad.stdout + bad.stderr)
  if bad.returncode == 0:
    print("ERROR: expected deliberate failure, but pytest passed", file=sys.stderr)
    return 1

  summary = {
      "time": stamp,
      "workflow": ".github/workflows/lab10-ci.yml",
      "note": "Local CI evidence only — no GitHub push.",
      "passing": {
          "command": "pytest -q tests",
          "exit_code": ok.returncode,
          "log": "results/ci_local_pass.log",
      },
      "deliberate_fail": {
          "command": "LAB10_REGRESSION_THRESHOLD=0.99 pytest -q tests",
          "exit_code": bad.returncode,
          "log": "results/ci_local_fail.log",
          "mechanism": "Impossible accuracy gate forces regression test to fail",
      },
      "model_path": str(MODEL),
  }
  (RESULTS / "ci_local.json").write_text(
      json.dumps(summary, indent=2), encoding="utf-8"
  )
  print("wrote results/ci_local.json, ci_local_pass.log, ci_local_fail.log")
  return 0

if __name__ == "__main__":
  raise SystemExit(main())
