# Kharcha-Suraksha — Engineering Progress Log

**Date:** 2026-12-22  
**Repository:** `Kharcha-Suraksha`  
**Target Column:** `is_fraud`

---

## 1. System Resource Baseline (Phase A)

| Resource | Measured Value | Constraint / Policy |
|---|---|---|
| OS | Windows 11 (64-bit) | Path-safe relative discovery |
| CPU | 4 physical / 8 logical cores | CPU-only training (no CUDA) |
| RAM | 8.27 GB total / ~1.33 GB available at audit | Chunked loading, pre-allocated `float32`/`int8`, never hold all splits at once |
| Disk | 510.33 GB total / 29.46 GB free | Keep >= 10 GB free safety reserve; no unnecessary file duplication |
| Python | 3.13.3 | `.venv` |
| Core Packages | `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `scipy`, `PyYAML` | Prefer built-in `HistGradientBoostingClassifier` over heavy extra installs |
| Optional Packages | `xgboost`, `lightgbm`, `catboost`, `shap`, `streamlit`, `pyarrow` NOT initially installed | Install only what adds clear practical value (e.g., `streamlit` for dashboard) |

---

## 2. Repository State & Defect Audit

### Existing Pipeline Artifacts
- **Raw datasets (preserved untouched):** `data/raw/fraudTrain.csv` (334.97 MB), `data/raw/fraudTest.csv` (143.39 MB).
- **Upstream engineered datasets (verified clean):**
  - `data/processed/fraudTrain_features_rolling.csv` (1,014.54 MB)
  - `data/processed/fraudTest_features_rolling.csv` (437.23 MB)
  - `reports/step_2_13_audit_summary.csv`: 0 invalid timestamps, 0 ordering violations, 0 infinite values, 0 rolling count violations, train strictly precedes test.
- **Step 2.14 (`notebooks/13_feature_selection_model_preparation.ipynb`):**
  - **Prior defect:** `create_model_matrix()` assigned pandas Series from chunked reads into a fresh `RangeIndex(0, len(chunk))` DataFrame, causing ~97.59% NaNs after chunk 1.
  - **Current verified state:** Defect ALREADY fixed in notebook (`chunk.reset_index(drop=True)` + `.to_numpy()` positional assignment). Full re-audit confirmed:
    - `fraudTrain_model_train.csv`: 1,037,340 rows | 5,968 fraud (0.5753%) | 0 NaNs in `amt`/`transaction_hour` | 0 bad category encodings
    - `fraudTrain_model_validation.csv`: 259,335 rows | 1,538 fraud (0.5931%) | 0 NaNs in `amt`/`transaction_hour` | 0 bad category encodings
    - `fraudTest_model_holdout.csv`: 555,719 rows | 2,145 fraud (0.3860%) | 0 NaNs in `amt`/`transaction_hour` | 0 bad category encodings
    - First 3 chunks match source `fraudTrain_features_rolling.csv` fraud counts exactly (`224, 224, 291`).
    - Zero negative elapsed times or negative transaction amounts in training data.
  - **Note on `Unnamed: 0`:** Confirmed to be an exported row index (`[0, 1, 2, 3, 4]`). It remains in the Step 2.14 CSVs/schema JSON, but is **excluded** in Step 2.15 (`preprocessing_manifest.json` dropped list) and excluded from all modelling.
  - **Equivalence verification (`seconds_since_previous_transaction` vs `customer_hours_since_last_activity * 3600`):** Verified across ALL 1,037,340 training rows (`1,036,376` valid pairs, 0 missing-pattern mismatches, 0 numerical mismatches, max absolute error `0.06` s from `float32` rounding). Dropping `seconds_since_previous_transaction` is justified.
- **Step 2.15 (`notebooks/14_missing_value_treatment_preprocessing.ipynb`):**
  - **Current verified state:** Re-run on repaired Step 2.14 outputs.
    - Exact schema: **84 model input features** (`42` continuous + `18` binary + `24` `__was_missing` indicators) + `1` target (`is_fraud`) = **85 columns**.
    - Dropped features: `['Unnamed: 0', 'seconds_since_previous_transaction']`.
    - `fraudTrain_model_train_preprocessed.csv`: 1,037,340 rows | 0 NaN | 0 inf | 5,968 fraud
    - `fraudTrain_model_validation_preprocessed.csv`: 259,335 rows | 0 NaN | 0 inf | 1,538 fraud
    - `fraudTest_model_holdout_preprocessed.csv`: 555,719 rows | 0 NaN | 0 inf | 2,145 fraud
    - Missingness counts match exact first-occurrence mathematics: 964 unique customers (964 missing mean, 1,928 missing std) and 693 unique merchants (693 missing mean, 1,386 missing std).
    - `preprocessing_artifacts.joblib` verified: `SimpleImputer` (median) + `RobustScaler` on 42 continuous features (fit on 84,000-row training sample only), `SimpleImputer` (most frequent) on 18 binary features.

### Gaps Identified
- No `README.md` or `requirements.txt`.
- No reusable Python modules (`src/`).
- No model training, evaluation, threshold optimization, explainability, holdout evaluation, inference workflow, or dashboard (Steps 2.16–2.20+).

---

## 3. Plan for Remaining Implementation
- [x] Phase A: Repository audit & resource check
- [x] Phase B: Verify repaired Step 2.14 & 2.15 outputs (no redundant rewrite needed)
- [x] Phase C: Build modular `src/` pipeline & execute Step 2.16 baseline + boosting models (`hist_gb_balanced` selected: val PR-AUC `0.9817`)
- [x] Phase D: Steps 2.17–2.20 evaluation, threshold tuning (`t=0.93`, val F1 `0.9406`), explainability, untouched holdout (PR-AUC `0.9593`, ROC-AUC `0.9989`, F1 `0.9078`) + prevalence shift investigation
- [x] Phase E: Reusable `src/predict.py` workflow (exact `3.81e-06` parity, 3 smoke tests passed) + lightweight Streamlit dashboard (`app/dashboard.py`, syntax verified; `streamlit` optional)
- [x] Phase F: Reports, `requirements.txt`, `README.md`, end-to-end verification & final implementation report
