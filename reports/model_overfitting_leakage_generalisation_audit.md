# Kharcha-Suraksha — Model Overfitting, Target Leakage & Generalisation Audit

**Date:** 2026-12-22  
**Audited Model:** `hist_gb_balanced` (`models/final_model.joblib`, unchanged)  
**Decision Threshold:** `0.93` (validation Best-F1, unchanged)  
**Hardware Context:** Windows 11 x64, Intel Core i5-1135G7 (4C/8T), 8.27 GB RAM (`~1.64 GB` available at audit start), `38.02 GB` free disk, CPU-only.  
**Methodology:** Read-only diagnostic audit of the existing model, feature pipeline, partitions, calibration, and controlled validation-only feature-group ablations. **No model, threshold, or holdout split was modified or tuned.**

---

## Executive Verdict Summary

| Investigated Issue | Verdict | Key Evidence |
|---|---|---|
| **Direct target leakage (`is_fraud` in inputs or feature generation)** | **Not detected** | `0` `is_fraud` references in notebooks `09`–`11`; `forbidden_features_in_model_matrix = []` in `preprocessing_manifest.json`. |
| **Temporal / future / self-inclusion leakage** | **Not detected** | `0` ordering violations, `0` negative elapsed hours, `0` first-tx non-zero priors, `0` same-timestamp prior differences, `0.0` single-customer arithmetic error; strict `train < val < holdout` split. |
| **Duplicate / row-index / identifier leakage** | **Not detected** | `0` duplicate `trans_num` (within or across splits), `0` near-duplicate `(cc_num, timestamp, merchant, amt)` tuples; `Unnamed: 0` and all IDs excluded. |
| **Closed-population entity overlap** | **Confirmed** | `97.95%` of validation cards and `98.27%` of holdout cards appear in training; **`100%`** of merchants overlap across all splits (only 16 holdout-only cards). |
| **Severe overfitting** | **Not detected** *(mild gap only)* | At `t = 0.93`: Train → Val gap is `-0.0122` PR-AUC (`0.9939 → 0.9817`), `-0.0003` ROC-AUC, `-0.0159` F1 (`0.9565 → 0.9406`). |
| **Temporal & category generalisation degradation** | **Confirmed** *(moderate, localized)* | Holdout PR-AUC `0.9593` (`-0.0224` vs val), F1 `0.9078` (`-0.0328`). Weakest months: `2020-07` (`F1=0.8736`), `2020-12` (`F1=0.8842`, `0.185%` fraud). Weakest categories: `travel` (`F1=0.6154`), `food_dining` (`F1=0.6824`), `personal_care` (`F1=0.7000`). |
| **Synthetic dataset (Sparkov) separability** | **Confirmed** | `84.81%` of frauds occur in `22:00–03:59`; tight non-overlapping category fraud amount bands (e.g. `grocery_pos`: `$237–$398`, `shopping_net`: `$718–$1,295`). `amt + category + hour` alone gets **`0.8576` PR-AUC / `0.9976` ROC-AUC**. |
| **Burst-fraud autocorrelation driving rolling prev-5 lift** | **Confirmed** | Removing `rolling_prev5` drops validation PR-AUC **`0.9817 → 0.9191` (`-0.0626`)** and Best-F1 **`0.9406 → 0.8442` (`-0.0964`)**. Fraud `customer_prev5_amt_mean` median is `$377.80` vs `$55.87` for legit (`6.76×`) — legitimate *past* data, but reflects Sparkov fraud bursts. |
| **Raw probability miscalibration in `hist_gb_balanced`** | **Confirmed** | `class_weight="balanced"` severely over-estimates probabilities in `[0.1, 0.9)`: bin `[0.8, 0.9)` averages `0.854` predicted vs **`0.169` actual** (`68.4%` gap). Brier `0.001746` vs `0.000614` (`hist_gb_unweighted`). Post-hoc Platt calibration fixes Brier to `0.000581` and ECE to `0.000267`. |

---

## 1. Summary of Initial Model Performance

- **Selected model:** `hist_gb_balanced` (`HistGradientBoostingClassifier`, `max_iter=200`, `learning_rate=0.08`, `max_leaf_nodes=31`, `max_depth=8`, `min_samples_leaf=50`, `l2_regularization=1.0`, `class_weight="balanced"`, `early_stopping=True`).
- **Validation (`t=0.93`):** PR-AUC `0.9817`, ROC-AUC `0.9996`, Precision `0.9391`, Recall `0.9421`, F1 `0.9406`.
- **Holdout (`t=0.93`):** PR-AUC `0.9593`, ROC-AUC `0.9989`, Precision `0.9233`, Recall `0.8928`, F1 `0.9078`, MCC `0.9076`, FPR `0.029%` (`TP=1,915`, `FP=159`, `TN=553,415`, `FN=230`).
- **Dataset:** Sparkov-style synthetic credit-card transaction stream (`1,852,394` total rows; holdout prevalence `0.3860%`).

---

## 2. Train vs Validation vs Holdout Comparison

All three partitions were scored with the saved `hist_gb_balanced` model without retraining (`src/audit_reliability.py`, saved to `reports/audit/partition_comparison.csv`).

### A. At Default Threshold (`t = 0.50`)

| Partition | PR-AUC | ROC-AUC | Precision | Recall | F1 | F2 | MCC | Accuracy | FPR | FNR | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 0.9939 | 0.9999 | 0.6795 | 0.9985 | 0.8087 | 0.9128 | 0.8226 | 0.9973 | 0.0027 | 0.0015 | 5,959 | 2,811 | 1,028,561 | 9 |
| **Validation** | 0.9817 | 0.9996 | 0.7224 | 0.9798 | 0.8317 | 0.9147 | 0.8403 | 0.9976 | 0.0022 | 0.0202 | 1,507 | 579 | 257,218 | 31 |
| **Holdout** | 0.9593 | 0.9989 | 0.6561 | 0.9632 | 0.7805 | 0.8807 | 0.7940 | 0.9979 | 0.0020 | 0.0368 | 2,066 | 1,083 | 552,491 | 79 |

### B. At Selected Validation Threshold (`t = 0.93`)

| Partition | PR-AUC | ROC-AUC | Precision | Recall | F1 | F2 | MCC | Accuracy | FPR | FNR | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 0.9939 | 0.9999 | 0.9313 | 0.9831 | 0.9565 | 0.9723 | 0.9566 | 0.9995 | 0.00042 | 0.0169 | 5,867 | 433 | 1,030,939 | 101 |
| **Validation** | 0.9817 | 0.9996 | 0.9391 | 0.9421 | 0.9406 | 0.9415 | 0.9403 | 0.9993 | 0.00037 | 0.0579 | 1,449 | 94 | 257,703 | 89 |
| **Holdout** | 0.9593 | 0.9989 | 0.9233 | 0.8928 | 0.9078 | 0.8987 | 0.9076 | 0.9993 | 0.00029 | 0.1072 | 1,915 | 159 | 553,415 | 230 |

### Interpretation
- **No severe overfitting:** Train→Val PR-AUC gap is **`-0.0122`** and F1 gap is **`-0.0159`** (at `t=0.93`). Early stopping (`validation_fraction=0.1`), `max_depth=8`, `min_samples_leaf=50`, and `l2_regularization=1.0` effectively controlled tree complexity.
- **Val→Holdout gap (`-0.0224` PR-AUC, `-0.0328` F1):** Recall moves from `0.9421 → 0.8928` while FPR actually *drops* (`0.00037 → 0.00029`). This is consistent with lower H2 2020 fraud prevalence (`0.3860%` vs `0.5931%`) and minor temporal drift in lower-volume categories (Section 4).
- **Threshold note:** At `t=0.50`, F1 is *lower* on Train (`0.8087`) than Validation (`0.8317`) purely because `class_weight="balanced"` inflates raw positive scores across all splits, driving high FP counts at `0.50`. Always compare partitions at identical thresholds.

---

## 3. Strict Target Leakage Audit

Audited via both **static code inspection** and **full-dataset empirical verification** (`reports/audit/leakage_audit.json`).

| Leakage Vector | Verification Method | Evidence | Verdict |
|---|---|---|---|
| **Direct target leakage** | Scanned notebooks `09`, `10`, `11` + `preprocessing_manifest.json` | `0` references to `is_fraud` in feature engineering; `is_fraud` absent from 84 model inputs. | **Not detected** |
| **Identifier / row-index artifacts** | Checked `preprocessing_manifest.json` `dropped_features` & active list | `Unnamed: 0`, `trans_num`, `cc_num`, `merchant`, names, address, `zip`, raw lat/long, `unix_time`, `dob`, `job`, `gender` all excluded (`forbidden_features_in_model_matrix = []`). | **Not detected** |
| **Temporal / split boundary leakage** | Verified min/max timestamps across all 3 splits | Train: `2019-01-01 00:00:18` → `2020-03-06 07:15:17`; Val: `2020-03-06 07:16:43` → `2020-06-21 12:13:37`; Holdout: `2020-06-21 12:14:25` → `2020-12-31 23:59:34`. Strictly ordered (`True`). | **Not detected** |
| **Chronological ordering / future rows** | Full scan of `rolling_train` and `rolling_test` | `0` ordering violations in both files; `0` negative `customer_hours_since_last_activity` or `merchant_hours_since_last_activity`. (Earlier `2019-02-28` jump was repaired prior to regenerating notebooks 10–14.) | **Not detected** |
| **Self-inclusion in stateful & prev-5 features** | First-tx-per-customer test + 8-row single-customer running-sum check | `0` customers with non-zero `prior_count`, non-null `prior_avg`, or non-zero `prev5_count` on their 1st tx. Single-customer running sum error = **`0.0`**. Code (`nb 10` `prior = base + cumsum - current`; `nb 11` deque updated *after* scoring). | **Not detected** |
| **Simultaneous-timestamp leakage** | Checked all duplicate `(cc_num, trans_date_trans_time)` groups | `0` groups with differing `customer_prior_transaction_count`. | **Not detected** |
| **Duplicate / near-duplicate transactions** | Scanned `trans_num` & `(cc_num, ts, merchant, amt)` across all splits | `0` duplicate `trans_num` in train, `0` in holdout, `0` cross-split; `0` near-duplicate tuples. | **Not detected** |
| **Preprocessing fit leakage** | Inspected `nb 13`, `nb 14`, `preprocessing_manifest.json` | `SimpleImputer`, `RobustScaler`, and `category_mapping` fitted strictly on training partition only. | **Not detected** |
| **Entity-level overlap (structural characteristic)** | Compared unique `cc_num` & `merchant` sets | Train/Val/Holdout cards: `964 / 927 / 924` (`98.27%` of holdout cards seen in train; only `16` cold-start cards). Merchants: `693 / 693 / 693` (`100%` overlap). | **Confirmed** *(expected in closed synthetic population; limits cold-start realism)* |

**Conclusion:** The unusually high performance is **not** caused by direct, temporal, future, duplicate, or identifier leakage.

---

## 4. Temporal & Category Generalisation Audit (`t = 0.93`)

Full tables saved in `reports/audit/monthly_performance_t093.csv` and `reports/audit/category_performance_t093.csv`. Plot: `reports/figures/audit_monthly_generalisation.png`.

### A. Validation & Holdout Monthly Performance (`t = 0.93`)

| Partition | Month | Transactions | Frauds | Fraud % | Precision | Recall | F1 | PR-AUC | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 2020-03 | 60,353 | 375 | 0.6213% | 0.9418 | 0.9493 | 0.9456 | 0.9845 | 22 | 19 |
| validation | 2020-04 | 66,892 | 302 | 0.4515% | 0.9201 | 0.9536 | 0.9366 | 0.9825 | 25 | 14 |
| validation | 2020-05 | 74,343 | 527 | 0.7089% | 0.9385 | 0.9564 | 0.9474 | 0.9884 | 33 | 23 |
| validation | 2020-06 | 57,747 | 334 | 0.5784% | 0.9556 | 0.9012 | 0.9276 | 0.9679 | 14 | 33 |
| holdout | 2020-06 | 30,058 | 133 | 0.4425% | 0.9111 | 0.9248 | 0.9179 | 0.9605 | 12 | 10 |
| **holdout** | **2020-07** | **85,848** | **321** | **0.3739%** | **0.8980** | **0.8505** | **0.8736** | **0.9376** | **31** | **48** |
| holdout | 2020-08 | 88,759 | 415 | 0.4676% | 0.9488 | 0.8940 | 0.9206 | 0.9622 | 20 | 44 |
| holdout | 2020-09 | 69,533 | 340 | 0.4890% | 0.9271 | 0.8971 | 0.9118 | 0.9672 | 24 | 35 |
| holdout | 2020-10 | 69,348 | 384 | 0.5537% | 0.9404 | 0.9036 | 0.9216 | 0.9655 | 22 | 37 |
| holdout | 2020-11 | 72,635 | 294 | 0.4048% | 0.9336 | 0.9082 | 0.9207 | 0.9698 | 19 | 27 |
| **holdout** | **2020-12** | **139,538** | **258** | **0.1849%** | **0.8808** | **0.8876** | **0.8842** | **0.9528** | **31** | **29** |

- **Observation 1:** Ranking quality degrades mildly from early validation (`0.9845` PR-AUC in Mar 2020) to `0.95–0.97` across H2 2020 — stable, no collapse over a 6-month horizon.
- **Observation 2:** **July 2020** shows the sharpest dip (`PR-AUC=0.9376`, `Recall=0.8505`, `F1=0.8736`).
- **Observation 3:** **December 2020** has strong ranking (`PR-AUC=0.9528`) despite half the fraud rate (`0.1849%`); its lower precision (`0.8808`) is mathematically driven by 2× holiday legitimate volume (`31` FP vs `29` FN — roughly identical FP count to every other month!).

### B. Holdout Performance by Category (`t = 0.93`)

High-fraud, sharply separated categories perform near-ceiling, while **low-prevalence, low-amount fraud categories** suffer substantial recall loss at `t = 0.93`:

- **Strongest:** `grocery_pos` (`F1=0.9877`, `PR-AUC=0.9980`, 485 frauds), `shopping_net` (`F1=0.9534`, 506 frauds), `gas_transport` (`F1=0.9511`, 154 frauds), `misc_net` (`F1=0.9150`, 267 frauds), `entertainment` (`F1=0.9106`, 59 frauds), `shopping_pos` (`F1=0.9007`, 213 frauds).
- **Weakest (Recall drop from Val → Holdout):**
  - `travel` (40 frauds): `PR-AUC=0.6880`, `Recall=0.5000`, `F1=0.6154` (Val F1: `0.7429`)
  - `food_dining` (54 frauds): `PR-AUC=0.7559`, `Recall=0.5370`, `F1=0.6824` (Val F1: `0.8333`)
  - `personal_care` (70 frauds): `PR-AUC=0.7247`, `Recall=0.6000`, `F1=0.7000` (Val F1: `0.8696`)
  - `grocery_net` (41 frauds): `PR-AUC=0.8428`, `Recall=0.6098`, `F1=0.7143` (Val F1: `0.8444`)
  - `kids_pets` (65 frauds): `PR-AUC=0.8024`, `Recall=0.6308`, `F1=0.7130` (Val F1: `0.8842`)
  - `misc_pos` (72 frauds): `PR-AUC=0.8159`, `Recall=0.6528`, `F1=0.7402` (Val F1: `0.7963`)

---

## 5. Synthetic Dataset Separability Investigation

Saved in `reports/audit/separability_*.csv` and `reports/figures/audit_synthetic_separability.png`.

### A. Feature-Level Separation (Training Sample: All Frauds + 10k Legit/chunk)

| Feature | Legit Median | Legit P90 | Fraud P10 | Fraud Median | Fraud P90 | Ratio (Fraud/Legit) |
|---|---:|---:|---:|---:|---:|---:|
| `amt` | $47.06 | $133.53 | $11.91 | **$397.84** | $1,025.42 | **8.45×** |
| `customer_prev5_amt_mean` | $55.87 | $113.40 | $69.94 | **$377.80** | $717.37 | **6.76×** |
| `customer_amount_ratio` | 0.66× | 2.01× | 0.17× | **5.16×** | 15.34× | **7.80×** |
| `merchant_amount_ratio` | 0.74× | 1.89× | 0.20× | **5.79×** | 12.40× | **7.80×** |
| `customer_hours_since_last_activity` | 4.64 h | 22.22 h | 0.13 h | **1.33 h** | 19.31 h | **0.29×** |
| `transaction_hour` | 14:00 | 22:00 | 01:00 | **22:00** | 23:00 | — |
| `customer_to_merchant_distance_km` | 78.08 km | 112.68 km | 35.59 km | **77.86 km** | 112.79 km | **1.00× (noise)** |

### B. Deterministic Sparkov Generator Signatures
1. **Late-night clock concentration:** **`84.81%`** of all frauds occur between **`22:00` and `03:59`**.
2. **Tight, category-locked fraud amount bands:**
   - `grocery_pos` (1,387 frauds): **`$237.04 – $397.97`** (median `$309.90`)
   - `shopping_net` (1,370 frauds): **`$718.11 – $1,294.83`** (median `$997.40`)
   - `misc_net` (737 frauds): **`$576.10 – $1,112.91`** (median `$792.10`)
   - `shopping_pos` (661 frauds): **`$598.90 – $1,371.81`** (median `$867.28`)
   - `gas_transport` (493 frauds): **`$5.93 – $24.84`** (median `$10.73`)
   - `entertainment` (184 frauds): **`$337.24 – $695.53`**; `home` (151): **`$177.41 – $443.25`**; `food_dining` (119): **`$92.79 – $149.42`**; `grocery_net` (110): **`$5.97 – $18.24`**; `health_fitness` (103): **`$15.18 – $26.47`**; `travel` (98): **`$1.18 – $13.11`**.
3. **Fraud-burst autocorrelation:** `customer_prev5_amt_mean` has fraud median `$377.80` vs legit `$55.87` because Sparkov injects **consecutive bursts** of fraud on compromised cards. While **strictly historical (not leakage)**, real-world first-time fraud alerts lack preceding fraud bursts.

> **Key takeaway:** These high metrics reflect genuine learning of Sparkov's **deterministic synthetic rules + burst dynamics** — **not** real-world card-network performance.

---

## 6. Feature-Group Ablation Results (Validation Only)

Run via `src/audit_ablations.py` using identical `hist_gb_balanced` hyperparameters and chronological train/validation splits (**holdout never touched**). Saved to `reports/audit/ablation_results.csv` and `reports/figures/audit_ablation_study.png`.

| Experiment | Features | Val PR-AUC | Val ROC-AUC | Best Val F1 (Best `t`) | F1 @ `0.93` | Δ PR-AUC vs `tx+temp` |
|---|---:|---:|---:|---:|---:|---:|
| `1_transaction_only` | 19 | 0.7801 | 0.9958 | 0.7208 (`0.98`) | 0.6564 | — |
| `2_amt_category_hour_only` | 21 | 0.8576 | 0.9976 | 0.7887 (`0.98`) | 0.6639 | — |
| `3_tx_plus_temporal` | 28 | 0.8572 | 0.9977 | 0.7834 (`0.98`) | 0.7383 | baseline |
| `5_tx_temp_plus_merchant_hist` | 40 | 0.8598 | 0.9977 | 0.7884 (`0.98`) | 0.7252 | `+0.0026` |
| `6_tx_temp_plus_geo` | 34 | 0.8794 | 0.9980 | 0.8080 (`0.98`) | 0.7611 | `+0.0222` |
| `4_tx_temp_plus_customer_hist` | 40 | 0.9180 | 0.9987 | 0.8453 (`0.93`) | 0.8453 | **`+0.0608`** |
| `8_all_except_rolling_prev5` | 70 | 0.9191 | 0.9987 | 0.8442 (`0.96`) | 0.8416 | **`+0.0619`** |
| **`7_tx_temp_plus_rolling_prev5`** | 54 | **0.9723** | **0.9995** | **0.9207 (`0.98`)** | **0.9009** | **`+0.1151`** |
| **`9_complete_feature_set`** | 84 | **0.9817** | **0.9996** | **0.9406 (`0.93`)** | **0.9406** | **`+0.1245`** |

### Key Ablation Insights
1. **`amt + category + hour` alone** hits **`0.8576` PR-AUC / `0.9976` ROC-AUC** — direct proof of synthetic dataset separability.
2. **Rolling prev-5 features** provide the single largest engineering gain (**`+0.1151` PR-AUC**, **`+0.1373` F1**), capturing multi-transaction fraud bursts on compromised cards.
3. **Customer history** adds a substantial **`+0.0608` PR-AUC** even without prev-5.
4. **Merchant history** adds minimal standalone lift (`+0.0026`), though `merchant_amount_deviation` still ranks high in full-model permutation importance.
5. **Geo features** add modest lift (`+0.0222`) from successive-merchant velocity/distance (since static `customer_to_merchant_distance_km` is uniform noise).

---

## 7. Probability Calibration Analysis

Saved in `reports/audit/calibration_summary.json`, `calibration_bins_*.csv`, and `reports/figures/audit_calibration_reliability.png`.

### A. Full Validation Calibration Metrics

| Model / Method | Brier Score | 10-Bin ECE | Notes |
|---|---:|---:|---|
| `hist_gb_balanced` (raw) | `0.001746` | `0.003728` | **Miscalibrated** in `[0.1, 0.9)` due to `class_weight="balanced"` |
| **`hist_gb_unweighted` (raw)** | **`0.000614`** | **`0.000308`** | **2.8× lower Brier, 12.1× lower ECE** |

### B. `hist_gb_balanced` Score Range Reality (Validation)

| Predicted Score Range | Transactions | Mean Predicted | Actual Fraud Rate | Calibration Gap |
|---|---:|---:|---:|---:|
| `[0.0, 0.1)` | 255,892 | 0.0011 | 0.00005 | 0.0010 |
| `[0.5, 0.6)` | 137 | 0.5477 | **0.0146** | **0.5331** |
| `[0.7, 0.8)` | 118 | 0.7480 | **0.0847** | **0.6633** |
| `[0.8, 0.9)` | 124 | 0.8537 | **0.1694** | **0.6844** |
| `[0.90, 0.95)` | 92 | — | **0.4239** | — |
| `[0.93, 1.00]` | 1,543 | — | **0.9391** | — |

**Critical warning:** A raw `hist_gb_balanced` score of **`0.85` does NOT mean 85% fraud probability** — its actual validation fraud rate is **`~17%`**. Only the `[0.93, 1.00]` bucket reaches `~94%` empirical precision.

### C. Post-Hoc Calibration Test (Fit 1st Half Val → Eval 2nd Half Val; Holdout Untouched)

| Method | Brier Score | 10-Bin ECE | PR-AUC |
|---|---:|---:|---:|
| Raw `hist_gb_balanced` | `0.001737` | `0.003539` | — |
| **Platt scaling (logit LR)** | **`0.000581`** | **`0.000267`** | `0.9795` |
| **Isotonic regression** | `0.000587` | **`0.000231`** | `0.9754` |

Platt scaling eliminates the balanced-weight distortion while preserving nearly identical ranking (`0.9795` PR-AUC).

---

## 8. Recommendations (Prioritized, Without Modifying Current Artifacts Yet)

1. **Report calibrated probabilities for analyst UI/risk tiers:** Either switch the production risk-scorer to **`hist_gb_unweighted`** (native Brier `0.000614`, ECE `0.000308`, PR-AUC `0.9802`, F1 `0.9316` at `t=0.50`) or wrap `hist_gb_balanced` with **Platt calibration** fitted on a dedicated temporal calibration fold (never holdout). Re-label raw `hist_gb_balanced` outputs as *"uncalibrated risk scores"* until then.
2. **Add a burst-robust evaluation benchmark:** Evaluate and track performance specifically on **first-in-burst fraud transactions** (where `customer_prev5_amt_mean` does not yet contain prior fraud) alongside overall metrics. That is the true operational test of early fraud detection.
3. **Investigate low-amount categories separately:** `travel`, `food_dining`, `personal_care`, `grocery_net`, `kids_pets`, and `misc_pos` lose substantial recall (`0.50–0.65`) at global `t=0.93`. Consider category-aware thresholds or reporting per-category recall in analyst dashboards.
4. **Prune uninformative noise in future iterations:** `customer_to_merchant_distance_km` has zero univariate signal (`78.1` vs `77.9 km`) in Sparkov data; validate whether dropping redundant high-correlation features improves linear baselines and simplifies explainability.
5. **Preserve honesty in portfolio claims:** Explicitly state in README/presentations that `0.96` holdout PR-AUC reflects a **clean, closed-population Sparkov synthetic stream with burst fraud**, not real-world production fraud rates.
6. **Optional next step for real-world validation:** Benchmark the exact same modular `src/` pipeline on a realistic, anonymized, non-Sparkov dataset (e.g., IEEE-CIS Fraud Detection or PaySim) when disk space and memory allow.
