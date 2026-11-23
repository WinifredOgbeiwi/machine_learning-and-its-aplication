# Lab 4: Adult income pipeline (split before cleaning, no silent drops)

import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

np.random.seed(42)
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

NUM = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]
RANGES = {"age": (17, 90), "hours-per-week": (1, 99), "capital-gain": (0, 99999), "capital-loss": (0, 4356)}

# --- TASK 2: ingest ---
print("--- TASK 2 ---")
df = fetch_openml(name="adult", version=2, as_frame=True, parser="auto").frame.copy()
df = df.rename(columns={"class": "income"})
print("rows", len(df), "cols", df.shape[1])  # expect 48842 x 15

# '?' means missing (OpenML already used NaN)
for c in CAT + ["income"]:
  df[c] = df[c].astype(object).where(df[c].notna(), "?")

# --- TASK 3: validate (report only) ---
print("--- TASK 3 ---")
violations = []
for col, (lo, hi) in RANGES.items():
  v = pd.to_numeric(df[col], errors="coerce")
  n = int(((v < lo) | (v > hi)).sum())
  if n:
    violations.append({col: n})
missing = {c: int((df[c] == "?").sum()) for c in df.columns if (df[c] == "?").any()}
report = {
    "rows": len(df),
    "cols": df.shape[1],
    "missing": missing,
    "duplicates": int(df.duplicated().sum()),
    "violations": violations,
    "dropped": 0,
}
json.dump(report, open(os.path.join(RESULTS, "validation_report.json"), "w"), indent=2)
print(report)

# --- TASK 4: split THEN clean ---
print("--- TASK 4 ---")
y = (df["income"] == ">50K").astype(int)
X = df.drop(columns=["income"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_train, X_test = X_train.copy(), X_test.copy()

for c in CAT:
  X_train[c] = X_train[c].replace("?", np.nan)
  X_test[c] = X_test[c].replace("?", np.nan)

num_imp = SimpleImputer(strategy="median")
cat_imp = SimpleImputer(strategy="most_frequent")
X_train[NUM] = num_imp.fit_transform(X_train[NUM])
X_test[NUM] = num_imp.transform(X_test[NUM])
X_train[CAT] = cat_imp.fit_transform(X_train[CAT])
X_test[CAT] = cat_imp.transform(X_test[CAT])

bounds = {}
for c in NUM:
  lo, hi = np.percentile(X_train[c].astype(float), [1, 99])
  bounds[c] = [float(lo), float(hi)]
  X_train[c] = X_train[c].astype(float).clip(lo, hi)
  X_test[c] = X_test[c].astype(float).clip(lo, hi)

before = len(X_train)
mask = ~X_train.duplicated()
X_train, y_train = X_train.loc[mask], y_train.loc[mask]
print("train", len(X_train), "test", len(X_test), "dropped dups", before - len(X_train))
joblib.dump({"num_imp": num_imp, "cat_imp": cat_imp, "bounds": bounds},
            os.path.join(RESULTS, "preprocessor.joblib"))


def add_feats(X, fill=None):
  out = X.copy()
  out["capital_net"] = out["capital-gain"] - out["capital-loss"]
  hpa = out["hours-per-week"] / (out["age"] - 16)
  fill = hpa.median() if fill is None else fill
  out["hours_per_age"] = hpa.fillna(fill)
  return out, fill


def run_lr(Xtr, Xte, ytr, yte, tag):
  nums = [c for c in Xtr.columns if c not in CAT]
  pipe = Pipeline([
      ("prep", ColumnTransformer([
          ("num", StandardScaler(), nums),
          ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
      ])),
      ("clf", LogisticRegression(max_iter=2000, random_state=42)),
  ])
  pipe.fit(Xtr, ytr)
  pred = pipe.predict(Xte)
  acc, f1 = accuracy_score(yte, pred), f1_score(yte, pred)
  print(f"{tag}: acc={acc:.4f} f1={f1:.4f}")
  return acc, f1


# --- TASK 5: derived features ---
print("--- TASK 5 ---")
run_lr(X_train, X_test, y_train, y_test, "without")
Xtr2, fill = add_feats(X_train)
Xte2, _ = add_feats(X_test, fill)
run_lr(Xtr2, Xte2, y_train, y_test, "with_derived")

# --- TASK 6: label quality ---
print("--- TASK 6 ---")
conflicts = int((df.groupby(NUM + CAT)["income"].nunique() > 1).sum())
sample = df.sample(50, random_state=42)
bad = 0
for _, r in sample.iterrows():
  if not (17 <= r["age"] <= 90 and 1 <= r["hours-per-week"] <= 99):
    bad += 1
print("conflict groups", conflicts, "bad in sample of 50:", bad)
json.dump({"conflicts": conflicts, "sample_issues": bad},
          open(os.path.join(RESULTS, "label_quality.json"), "w"), indent=2)

# --- TASK 7: hash + config ---
print("--- TASK 7 ---")
train_out, _ = add_feats(X_train)
train_out["income"] = y_train.values
train_out["split"] = "train"
test_out, _ = add_feats(X_test, fill)
test_out["income"] = y_test.values
test_out["split"] = "test"
processed = pd.concat([train_out, test_out], ignore_index=True)
csv_path = os.path.join(RESULTS, "adult_processed.csv")
processed.to_csv(csv_path, index=False, lineterminator="\n")

h = hashlib.sha256(open(csv_path, "rb").read()).hexdigest()
open(os.path.join(RESULTS, "processed_sha256.txt"), "w").write(h + "\n")
yaml.safe_dump({
    "dataset": "adult openml v2",
    "seed": 42,
    "split": "70/30 stratified",
    "impute": "median/mode on train",
    "clip": "p01-p99 on train",
    "derived": ["capital_net", "hours_per_age"],
    "sha256": h,
}, open(os.path.join(RESULTS, "config.yaml"), "w"), sort_keys=False)
print("sha256", h)
print("done")
