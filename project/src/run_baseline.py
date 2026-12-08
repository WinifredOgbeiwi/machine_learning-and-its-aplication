
import hashlib
import json
import os
import time

import joblib
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

np.random.seed(42)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

def log(msg):
  print(msg, flush=True)

def sha256_file(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()

def main():
  log("--- ingest LEDGAR (lex_glue) ---")
  ds = load_dataset("coastalcph/lex_glue", "ledgar")
  train = ds["train"]
  val = ds["validation"]
  test = ds["test"]

  def to_xy(split):
    texts = list(split["text"])
    labels = list(split["label"])
    return texts, labels

  X_train, y_train = to_xy(train)
  X_val, y_val = to_xy(val)
  X_test, y_test = to_xy(test)

  validation = {
      "source": "coastalcph/lex_glue / ledgar",
      "license": "CC BY 4.0",
      "n_train": len(X_train),
      "n_val": len(X_val),
      "n_test": len(X_test),
      "n_classes": int(max(y_train + y_val + y_test) + 1),
      "empty_texts_train": int(sum(1 for t in X_train if not str(t).strip())),
      "avg_chars_train": float(np.mean([len(t) for t in X_train])),
      "label_min": int(min(y_train)),
      "label_max": int(max(y_train)),
      "dropped": 0,
  }
  json.dump(validation, open(os.path.join(RESULTS, "validation_report.json"), "w"), indent=2)
  log(validation)

  sample_path = os.path.join(DATA_DIR, "ledgar_train_head.txt")
  with open(sample_path, "w", encoding="utf-8") as f:
    for t, y in zip(X_train[:200], y_train[:200]):
      f.write(f"{y}\t{t.replace(chr(10), ' ')[:500]}\n")
  digest = sha256_file(sample_path)
  open(os.path.join(RESULTS, "processed_sha256.txt"), "w").write(digest + "\n")
  log(f"processed sample sha256={digest}")

  log("--- train baseline ---")
  pipe = Pipeline([
      ("tfidf", TfidfVectorizer(
          max_features=50000,
          ngram_range=(1, 2),
          min_df=2,
          sublinear_tf=True,
      )),
      ("clf", LogisticRegression(
          max_iter=200,
          solver="saga",
          n_jobs=-1,
          multi_class="multinomial",
          C=2.0,
      )),
  ])
  t0 = time.perf_counter()
  pipe.fit(X_train, y_train)
  train_s = time.perf_counter() - t0
  log(f"fit time {train_s:.1f}s")

  def eval_split(name, X, y):
    pred = pipe.predict(X)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "micro_f1": float(f1_score(y, pred, average="micro")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }

  metrics_val = eval_split("val", X_val, y_val)
  metrics_test = eval_split("test", X_test, y_test)
  log(f"val  {metrics_val}")
  log(f"test {metrics_test}")

  model_path = os.path.join(RESULTS, "baseline.joblib")
  joblib.dump(pipe, model_path)
  size_kb = os.path.getsize(model_path) / 1024

  sample = [X_test[0]]
  _ = pipe.predict(sample)
  times = []
  for _ in range(100):
    t0 = time.perf_counter()
    _ = pipe.predict(sample)
    times.append(time.perf_counter() - t0)
  latency_ms = float(np.median(times) * 1000)

  metrics = {
      "model": "TfidfVectorizer(max_features=50k, 1-2gram) + LogisticRegression",
      "val": metrics_val,
      "test": metrics_test,
      "train_seconds": train_s,
      "size_kb": size_kb,
      "latency_ms_median": latency_ms,
      "constraints": {
          "latency_ms_budget": 50,
          "size_mb_budget": 5,
          "latency_ok": latency_ms <= 50,
          "size_ok": size_kb / 1024 <= 5,
      },
      "validation_report": "results/validation_report.json",
      "model_path": "results/baseline.joblib",
  }
  json.dump(metrics, open(os.path.join(RESULTS, "metrics.json"), "w"), indent=2)
  log(f"size={size_kb:.1f}KB latency={latency_ms:.3f}ms")
  log("done — project baseline committed artifacts under project/results/")

if __name__ == "__main__":
  main()
