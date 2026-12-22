# Kharcha-Suraksha

**Transaction Behaviour Analytics & Fraud-Risk Detection System**

`Kharcha-Suraksha` is an end-to-end, chronologically leak-free credit-card fraud detection and transaction behaviour analytics project built for constrained hardware (Windows laptop, Intel Core i5-1135G7, 8 GB RAM, CPU-only). It processes 1.85M+ transactions using chunked streaming, builds stateful customer and merchant behavioural histories, trains and compares 8 candidate classifiers, optimizes decision thresholds on validation data, explains predictions with permutation importance, validates on an untouched temporal holdout, and provides a standalone scoring module plus an optional Streamlit analyst dashboard.

---

## 1. Problem Statement & Motivation

Credit-card fraud is severely imbalanced (~0.58% fraud in training data; ~0.39% in the later holdout period). A trivial classifier predicting "Legitimate" for every transaction achieves **99.41% accuracy** while catching **zero** fraud. Kharcha-Suraksha focuses on:

- Strictly chronological, leakage-free behavioural feature engineering.
- Precision–Recall performance (`PR-AUC`, `F1`, `F2`, `MCC`) rather than raw accuracy.
- Explicit operating-point selection and risk tiering (`Low` / `Medium` / `High Risk`).
- Reproducible, memory-safe Python modules (`src/`) alongside exploratory notebooks (`notebooks/`).
- Human-readable risk explanations for analyst triage.

---

## 2. Dataset Overview & Provenance

Credit-card transaction dataset (`data/raw/fraudTrain.csv`, `data/raw/fraudTest.csv`; target column: `is_fraud`):

| Partition | Period | Total Transactions | Legitimate | Fraudulent | Fraud Rate |
|---|---|---:|---:|---:|---:|
| **Train** | 2019-01-01 → 2020-03-06 | 1,037,340 | 1,031,372 | 5,968 | 0.5753% |
| **Validation** | 2020-03-06 → 2020-06-21 | 259,335 | 257,797 | 1,538 | 0.5931% |
| **Holdout (Test)** | 2020-06-21 → 2020-12-31 | 555,719 | 553,574 | 2,145 | 0.3860% |
| **Total** | 2019-01-01 → 2020-12-31 | **1,852,394** | **1,842,743** | **9,651** | **0.5210%** |

Raw datasets are excluded from version control via `.gitignore` and are never modified.

---

## 3. Repository Structure

```text
Kharcha-Suraksha/
├── app/
│   └── dashboard.py                 # Lightweight Streamlit analyst dashboard
├── configs/
│   └── experiment_config.yaml       # Reproducible paths, seeds, model hyperparameters
├── data/                            # Git-ignored raw & processed datasets
│   ├── raw/
│   ├── processed/
│   └── external/
├── models/
│   ├── final_model.joblib           # Selected HistGradientBoostingClassifier (0.28 MB)
│   ├── model_metadata.json          # Schema, threshold, risk tiers, metrics
│   ├── *.joblib                     # All 8 candidate models
│   └── val_probs/                   # Saved validation probabilities (.npy)
├── notebooks/                       # 01–14 EDA, feature engineering, audit & prep
├── reports/
│   ├── figures/                     # PR/ROC curves, confusion matrices, importance, shift plots
│   ├── progress_log.md              # Engineering audit & phase log
│   ├── final_model_report.md        # Steps 2.16–2.20 consolidated findings
│   ├── step_2_13_audit_summary.csv
│   ├── step_2_14_*.csv
│   ├── step_2_15_*.csv
│   ├── step_2_16_model_comparison.csv
│   ├── step_2_18_*.csv
│   ├── step_2_19_*.csv / *.md / *.json
│   └── step_2_20_*.json / *.csv
├── src/
│   ├── config.py                    # Project root discovery, config & resource checks
│   ├── data_loader.py               # Pre-allocated float32/int8 chunked CSV loader
│   ├── preprocessing.py             # Exact Step 2.14 + 2.15 inference transformer
│   ├── evaluate.py                  # Imbalanced metrics & publication-quality plotters
│   ├── train_models.py              # Step 2.16 & 2.17 training & comparison
│   ├── threshold_analysis.py        # Step 2.18 validation threshold & risk tiers
│   ├── explainability.py            # Step 2.19 permutation importance & case studies
│   ├── holdout_eval.py              # Step 2.20 untouched holdout & prevalence shift
│   └── predict.py                   # Standalone single/batch FraudRiskScorer
├── requirements.txt
└── README.md
```

---

## 4. Data Processing, Feature Engineering & Leakage Prevention

1. **Base Features (Notebooks 05, 08–09):** Transaction amount, `amt_log1p`, calendar fields (`hour`, `day`, `month`, `day_of_week`, `is_weekend`), cyclical sin/cos encodings for hour and day-of-week, and customer-to-merchant Haversine distance.
2. **Stateful Chronological History (Notebook 10):** Sorted strictly chronologically (repairing an upstream 1,858-row ordering jump on `2019-02-28` in `fraudTrain`). Maintained running customer and merchant count/sum/sum-of-squares/last-timestamp across chunks and carried train history forward into test. Simultaneous transactions with identical timestamps do **not** leak into one another.
3. **Rolling Last-5 Behaviour (Notebook 11):** Per-entity `deque(maxlen=5)` tracking prior-5 mean, std, max, min, count, amount ratio, and deviation — updated *after* computing each timestamp group's features.
4. **Data Quality Audit (Notebook 12):** Verified 0 invalid timestamps, 0 ordering violations, 0 infinities, 0 rolling count violations, and strict train-precedes-test separation (`reports/step_2_13_audit_summary.csv`).
5. **Model Matrix & Index-Alignment Repair (Notebook 13 / Step 2.14):** Previously, assigning chunked pandas Series into a fresh `RangeIndex` DataFrame caused ~97.59% NaNs after chunk 1. Fixed via `chunk.reset_index(drop=True)` and positional `.to_numpy()` assignment. Verified `0` missing values in core features across all 3 partitions and exact match of fraud counts across chunks.
6. **Preprocessing & Redundancy Removal (Notebook 14 / Step 2.15):**
   - Dropped `Unnamed: 0` (row index) and `seconds_since_previous_transaction` (verified equal to `customer_hours_since_last_activity × 3600` across all `1,036,376` comparable training rows with `0` mismatches, max `float32` rounding error `0.06` s).
   - Fitted `SimpleImputer` (median for 42 continuous, most-frequent for 18 binary) and `RobustScaler` on an 84,000-row **training-only** sample.
   - Added 24 explicit `__was_missing` indicator flags → **84 model input features** + `is_fraud`.
   - Verified `0` NaNs and `0` infinities across all 3 preprocessed partitions.
   - Verified **exact training/serving parity** (`max_abs_diff = 3.81e-06` across 200 × 84 cells via `FraudPreprocessor`).

---

## 5. Model Comparison (Chronological Validation Partition, `t = 0.50`)

All 8 candidates were trained strictly on `train` (1,037,340 rows) and evaluated on `validation` (259,335 rows, 1,538 frauds):

| Model | PR-AUC | ROC-AUC | F1 | F2 | Precision | Recall | MCC | Accuracy | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hist_gb_balanced` (Selected)** | **0.9817** | 0.9996 | 0.8317 | 0.9147 | 0.7224 | **0.9798** | 0.8403 | 0.9976 | 30.9 |
| `hist_gb_unweighted` | 0.9802 | **0.9997** | **0.9316** | 0.9091 | **0.9718** | 0.8947 | **0.9320** | **0.9992** | 35.3 |
| `random_forest_balanced` | 0.9544 | 0.9982 | 0.8508 | 0.9051 | 0.7734 | 0.9454 | 0.8542 | 0.9980 | 156.7 |
| `logistic_regression_undersampled_1to10` | 0.7411 | 0.9890 | 0.6206 | 0.7299 | 0.4967 | 0.8270 | 0.6383 | 0.9940 | 1.6 |
| `logistic_regression_balanced` | 0.6450 | 0.9911 | 0.3053 | 0.5160 | 0.1817 | 0.9558 | 0.4107 | 0.9742 | 39.7 |
| `decision_tree_balanced` | 0.6128 | 0.9876 | 0.5125 | 0.7178 | 0.3471 | 0.9792 | 0.5796 | 0.9890 | 59.3 |
| `sgd_logistic_balanced` | 0.1586 | 0.9754 | 0.2341 | 0.4226 | 0.1343 | 0.9122 | 0.3425 | 0.9646 | 6.2 |
| `dummy_most_frequent` | 0.0059 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9941 | 0.5 |

**Selection rationale:** `hist_gb_balanced` achieved the highest validation **PR-AUC (`0.9817`)**, trains in 31 seconds on CPU, and serializes to only `0.28 MB`.

---

## 6. Threshold Optimization & Risk Classification (Validation Data)

Because `class_weight="balanced"` shifts predicted log-odds upward, default `t = 0.50` over-alerts (579 false positives). Tuning strictly on validation data produced these operating points:

| Operating Point | Threshold | Precision | Recall | F1 | F2 | TP | FP | FN | Alert Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| High Recall (Recall ≥ 0.90) | 0.97 | 0.9667 | 0.9057 | 0.9352 | 0.9173 | 1,393 | 48 | 145 | 0.556% |
| Best F2 (Recall-weighted) | 0.90 | 0.9204 | 0.9551 | 0.9375 | 0.9480 | 1,469 | 127 | 69 | 0.615% |
| **Best F1 (Balanced — Selected)** | **0.93** | **0.9391** | **0.9421** | **0.9406** | **0.9415** | **1,449** | **94** | **89** | **0.595%** |
| High Precision (Precision ≥ 0.85) | 0.77 | 0.8522 | 0.9707 | 0.9076 | 0.9445 | 1,493 | 259 | 45 | 0.676% |
| Default | 0.50 | 0.7224 | 0.9798 | 0.8317 | 0.9147 | 1,507 | 579 | 31 | 0.804% |

**Risk Tiers** (probability ranges from `hist_gb_balanced`):
- **Low Risk:** `[0.00, 0.30)` — Auto-approve / standard logging
- **Medium Risk:** `[0.30, 0.93)` — Secondary verification / analyst watchlist
- **High Risk:** `[0.93, 1.00]` — Flag for fraud analyst review / step-up check

---

## 7. Final Untouched Holdout Evaluation & Reliability Upgrade

The initial baseline (`hist_gb_balanced` raw, `t=0.93`) was preserved untouched in `models/baseline_hist_gb_balanced.joblib`. After conducting a full leakage, separability, burst-fraud, entity-disjoint, and calibration audit (`reports/model_overfitting_leakage_generalisation_audit.md`, `reports/fraud_detection_generalisation_improvement.md`), we promoted the validation-selected **`blend_with_early_detection`** strategy (`models/improved_calibrated_bundle.joblib`, `t=0.31`, cold-start routed to `early_detection_no_prev5`):

| Metric (Untouched Holdout: 555,719 tx, 2,145 frauds) | Baseline (`hist_gb_balanced` raw, `t=0.93`) | Improved (`blend_with_early_detection`, `t=0.31`) |
|---|---:|---:|
| **PR-AUC** | 0.9593 | **0.9618** |
| **ROC-AUC** | 0.9989 | **0.9991** |
| **Precision** | 0.9233 | **0.9286** |
| **Recall** | **0.8928** | 0.8909 |
| **F1-Score** | 0.9078 | **0.9094** |
| **MCC** | 0.9076 | **0.9092** |
| **False Positives** | 159 | **147** |
| **First-Observed Fraud PR-AUC** | 0.7076 | **0.7552 (+0.0476)** |
| **First-Observed Fraud Recall** | 0.7477 | **0.7615 (+0.0138)** |
| **Brier Score** | 0.001553 | **0.000538 (2.9× better)** |
| **10-Bin ECE** | 0.003279 | **0.000355 (9.2× better)** |

### Isolated Entity-Disjoint Generalisation (No State Leakage)
| Protocol | Customer Overlap | Merchant Overlap | PR-AUC | F1 (`t=0.93`) | 1st-Fraud Recall |
|---|---:|---:|---:|---:|---:|
| Existing Chronological Val | 97.95% | 100.0% | 0.9817 | 0.9406 | 0.8239 |
| Customer-Disjoint | 0.00% | 100.0% | 0.9722 | 0.9268 | 0.8025 |
| Merchant-Disjoint | 100.0% | 0.00% | 0.8756 | 0.8079 | 0.7573 |
| Both-Disjoint | 0.00% | 0.00% | 0.8540 | 0.8000 | 0.6767 |

**Prevalence Shift Investigation:** Holdout fraud prevalence (`0.3860%`) is lower than train (`0.5753%`) and validation (`0.5931%`). Monthly breakdown (`reports/step_2_20_prevalence_shift_monthly.csv`) shows **December 2020** had `139,538` transactions with only `258` frauds (`0.185%`), compared to **December 2019** (`141,060` tx, `592` frauds, `0.420%`) and **Jan–Feb 2019** (`0.963%`–`1.037%`).

> **Important disclaimer:** This project benchmarks on a **Sparkov-style synthetic dataset** with tight category-locked amount bands, `84.81%` overnight fraud (`22:00–03:59`), and single 48-hour fraud bursts per compromised card. Do **not** treat these scores as proof of real-world banking performance.

---

## 8. Explainability Highlights

Permutation importance (PR-AUC drop, 5 repeats, 26,538 stratified validation rows) shows the model relies on legitimate behavioural and transaction signals (not IDs or leakage):

1. **Transaction Amount (`amt`)** — `0.0841`
2. **Amount Minus Merchant Avg (`merchant_amount_deviation`)** — `0.0087`
3. **Category: `grocery_pos` (`category__04`)** — `0.0059`
4. **Customer Prev-5 Max Amount (`customer_prev5_amt_max`)** — `0.0052`
5. **Customer Prev-5 Mean Amount (`customer_prev5_amt_mean`)** — `0.0051`
6. **Merchant Historical Spend Std (`merchant_prior_std_amount`)** — `0.0036`
7. **Hour of Day (`transaction_hour_cos`)** — `0.0034`
8. **Hours Since Customer's Last Tx (`customer_hours_since_last_activity`)** — `0.0015`

*Caveat:* Feature importance reflects predictive contribution within this model, **not causality**.

---

## 9. Installation & Execution

```powershell
# 1. Activate virtual environment & install core dependencies
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run training, evaluation, explainability, and holdout pipeline
python -m src.train_models
python -m src.threshold_analysis
python -m src.explainability
python -m src.holdout_eval

# 3. Test standalone single-transaction fraud-risk scorer
python -m src.predict

# 4. Optional: launch the analyst dashboard
pip install streamlit
streamlit run app/dashboard.py
```

---

## 10. Limitations & Future Improvements

- **Synthetic dataset:** Generated transaction patterns (Sparkov-style) exhibit cleaner separation than noisy real-world card-network streams; real production metrics would typically be lower.
- **No business cost matrix:** Threshold `0.93` maximizes validation F1; production deployment should align threshold selection with actual fraud-loss vs false-decline/review costs.
- **Class-weighted probability calibration:** `class_weight="balanced"` inflates raw probabilities; isotonic or Platt calibration could improve probability interpretability if downstream systems consume raw scores directly.
- **Local explanation proxy:** Individual transaction explanations currently use permutation-weighted scaled deviations; installing `shap` enables exact TreeSHAP additive attributions.
- **Linear model convergence:** `LogisticRegression` reached `max_iter=300` without full L-BFGS convergence on `RobustScaler` features; tighter outlier handling or quantile/standard scaling could improve linear baselines.
- **Cold-start history:** When customer or merchant prior history is unavailable at scoring time, missing fields are imputed with training medians and explicitly flagged in the prediction response.
- **Geo-velocity caveat:** Implied velocity measures movement between *successive merchant coordinates* (including card-not-present online merchants), not confirmed physical travel.
- **Dashboard runtime verification:** `app/dashboard.py` passed syntax verification (`py_compile`); `streamlit` was left as an optional install to preserve free disk space.
