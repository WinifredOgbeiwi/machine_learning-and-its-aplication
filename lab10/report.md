# Lab 10: Deployment and MLOps

Reading context: Reddi Ch. 13 (MLOps lifecycle, CI/CD, monitoring) applied to serving, tests, observability, drift, retraining, and technical debt.

## 1. Final artifact & schemas
- **Model:** Lab 8 Fashion-MNIST `BigCNN` (`lab08/results/baseline.pt`), Lab 8 test accuracy **0.88**.
- **Input:** `28×28` grayscale `float32` pixels in `[0, 1]` (ToTensor scale). Service applies training `Normalize(mean=0.2860, std=0.3530)`.
- **Output:** 10 class probabilities (softmax) + argmax label.
- **Regression gate:** accuracy on fixed 1000 test images ≥ **0.86** (= 0.88 − 0.02).

## 2. FastAPI service
- Load model **once** at startup (`lifespan`).
- `GET /health` — liveness + model_loaded.
- `POST /predict` — validated body; **400** on bad shape/range/NaN.
- Run: `uvicorn app:app --app-dir lab10/src --port 8000`
- Optional: `docker build -f lab10/Dockerfile .`

## 3. Tests (`pytest`)
- Unit: preprocessing shape/range/NaN.
- API: `TestClient` health, predict, 400 paths.
- Regression: 1000-image accuracy gate.
- Local: **9 passed** (`results/ci_local_pass.log`).

## 4. Load test (Locust)
Concurrency `[1,10,50,100]`, 15 s each (`results/load_test.json`).

| Concurrency | reqs | p50 (ms) | p95 (ms) | p99 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 81 | 11 | 21 | 320 |
| 10 | 1969 | 24 | 48 | 120 |
| 50 | 2546 | 200 | 320 | 500 |
| 100 | 2607 | 410 | 600 | 750 |

Lab 9 offline single-sample: p50 **2.67** / p95 18.6 / p99 36.2 ms.  
Online ≫ offline (HTTP + JSON + validation + JSONL logging + queueing under load). Latency rises sharply from 10→50→100 users.

## 5. CI (GitHub Actions + local evidence)
Workflow: `.github/workflows/lab10-ci.yml` — install deps, run `pytest` on push/PR touching `lab10/**`.

Because this lab was kept **local-only** (no GitHub push), CI graded evidence was reproduced with the same pytest gate the workflow runs:

| Run | How | Result | Evidence |
|-----|-----|--------|----------|
| Passing | `python lab10/src/run_ci_local.py` (default threshold **0.86**) | **9 passed** | `results/ci_local_pass.log`, `results/ci_local.json` |
| Deliberately failing | same script with `LAB10_REGRESSION_THRESHOLD=0.99` | **1 failed** (regression: acc≈0.895 < 0.99), 8 passed | `results/ci_local_fail.log` |

Deliberate-fail mechanism: impossible accuracy threshold via env override in `model_def.py` (no permanent code break). Re-run anytime: `python lab10/src/run_ci_local.py`.

## 6. Monitoring
- Every predict → `logs/requests.jsonl` (`time`, `input_hash`, `prediction`, `confidence`, `latency_ms`).
- Drift: KS (`ks_2samp`) + PSI vs training pixel reference (`results/train_reference.npz`).
- Alert if `p < 0.01` or `PSI > 0.2` → `logs/alerts.jsonl`.
- Demo (`run_drift_demo.py`): clean **no alert**; brightness-shifted inputs **alert** (KS p≈0, PSI≫0.2). See `results/drift_demo.json` and `logs/alerts_sample.jsonl`.

### Retraining trigger policy
Retrain / incident if:
1. drift alert for **3 consecutive days**, or
2. online/holdout accuracy drop **> 5%** absolute vs promoted baseline.

Then: page on-call, freeze risky deploys, evaluate labeled holdout, retrain candidate, promote only if regression gate passes.

### Hidden technical debt (two sources)
1. **Duplicated Normalize constants** across train scripts and `preprocess.py` → silent train/serve skew.
2. **Unbounded local JSONL logs** with no rotation → demo works; prod disk/SLO failure mode.

## 7. Commit / Docker / project milestone
- **Commit/push:** intentionally not done for this lab (local-only deliverable).
- **Docker:** `lab10/Dockerfile` (optional).
- **Project prototype:** LEDGAR API `project/src/serve_prototype.py` (`GET /health`, `POST /predict` on `baseline.joblib`).
  Run: `uvicorn serve_prototype:app --app-dir project/src --port 8001`
