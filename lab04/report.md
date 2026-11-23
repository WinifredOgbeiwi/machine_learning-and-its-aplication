# Lab 04: Data pipeline and quality

## 1. Goal / problem definition
Predict income `>50K` on UCI Adult (OpenML v2).
Inputs: 14 features. Metrics: accuracy + F1. Must avoid leakage and keep the pipeline reproducible.

## 2. Method
1. Load raw data (48842 × 15).
2. Validate ranges / missing `?` / duplicates — report only, do not drop.
3. Stratified 70/30 split **before** cleaning.
4. Impute (median/mode) and clip outliers using train stats only; drop train duplicates; save preprocessor.
5. Add `capital_net` and `hours_per_age`; compare LogisticRegression with/without them.
6. Check conflicting duplicate labels + 50 random rows.
7. Save processed CSV hash, config YAML, data card.

## 3. Results
- Violations: 0 | Missing cells: 6465 | Raw dups: 52
- Train/test after clean: 34159 / 14653
- Without derived: acc 0.8541, F1 0.6604
- With derived: acc **0.8578**, F1 **0.6698**
- Conflicting label groups: 5 | Issues in 50-row sample: 0
- SHA256: see `results/processed_sha256.txt`

## 4. Conclusions
1. Split-before-fit stops leakage.
2. Simple derived features helped a little.
3. “Clean” ranges can still hide missing values and label conflicts.
