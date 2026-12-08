# Individual project — LEDGAR clause classification

Baseline milestone for Lab 8 task 6.

## Pipeline (Lab 4 style)
1. Ingest `coastalcph/lex_glue` / `ledgar`
2. Validate (counts, empty texts, label range) → `results/validation_report.json`
3. Provenance sample hash → `results/processed_sha256.txt`
4. Train TF-IDF (50k, 1–2 grams) + multinomial Logistic Regression
5. Save `results/baseline.joblib` + `results/metrics.json`

## Run
```bash
python project/src/run_baseline.py
```

## Deployed prototype (Lab 10 milestone)
```bash
uvicorn serve_prototype:app --app-dir project/src --port 8001
# GET  /health
# POST /predict  {"text": "This agreement shall be governed by ..."}
```

## Baseline numbers
| Metric | Value | Budget |
| --- | ---: | --- |
| Test micro-F1 | 0.864 | ≥ 0.80 |
| Median latency | 27 ms | ≤ 50 ms |
| Model size | ~40 MB | ≤ 5 MB (not yet) |

Size overshoot is expected for dense TF-IDF+LR; later labs/project work will distill/quantize toward the 5 MB cap.
