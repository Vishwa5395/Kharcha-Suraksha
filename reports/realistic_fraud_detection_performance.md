# Kharcha-Suraksha — Realistic Fraud Detection Performance Report

**Date:** 2026-12-22  
**Purpose:** Replace misleading headline ordinary accuracy (`99.9314%`) with rigorous, imbalance-aware, multi-protocol performance reporting — **without modifying holdout labels, natural prevalence, models, or thresholds.**

---

## 1. Why Ordinary Accuracy Is Misleading on This Dataset

On the untouched natural-prevalence holdout (**555,719** transactions, **2,145** frauds = **`0.3860%`** prevalence):

- Predicting **"Legitimate" for every single transaction** (`dummy_most_frequent`) scores **`99.6140%` ordinary accuracy** — *higher* than our working `logistic_regression_undersampled_1to10` baseline (`99.4773%`)!
- Yet `dummy_most_frequent` catches **zero frauds** (`Recall = 0.0000`, `Precision = 0.0000`, `F1 = 0.0000`, `PR-AUC = 0.0039`, `MCC = 0.0000`, **`Balanced Accuracy = 50.0000%`**).

$$\text{Balanced Accuracy} = \frac{\text{Recall (Fraud)} + \text{Specificity (Legitimate)}}{2} = \frac{\frac{TP}{TP+FN} + \frac{TN}{TN+FP}}{2}$$

On the natural-prevalence holdout, **ordinary accuracy** weights `553,574` legitimate rows **258× more heavily** than `2,145` fraudulent rows. **Balanced accuracy** weights both classes equally (`50%` each).

---

## 2. Full 11-Metric Comparison Across All Protocols

Source CSV: [realistic_performance_all_protocols.csv](file:///c:/Users/tiwar/OneDrive/Desktop/PROJECTS/Kharcha-Suraksha/reports/generalisation/realistic_performance_all_protocols.csv)  
Visual summary: [realistic_acc_vs_balanced_acc.png](file:///c:/Users/tiwar/OneDrive/Desktop/PROJECTS/Kharcha-Suraksha/reports/figures/realistic_acc_vs_balanced_acc.png)

| Evaluation Protocol | Thr | Fraud % | Ord. Acc. | **Bal. Acc.** | Prec. | Recall | Spec. | F1 | F2 | PR-AUC | ROC-AUC | MCC | TP / FP / TN / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Holdout: `dummy_most_frequent`** | 0.50 | 0.386% | `99.614%` | **`50.000%`** | 0.0000 | 0.0000 | 1.000000 | 0.0000 | 0.0000 | 0.0039 | 0.5000 | 0.0000 | 0 / 0 / 553,574 / 2,145 |
| **Holdout: `logistic_regression_1to10`** | 0.50 | 0.386% | `99.477%` | **`89.103%`** | 0.4081 | 0.7865 | 0.995580 | 0.5373 | 0.6634 | 0.6685 | 0.9785 | 0.5644 | 1,687 / 2,447 / 551,127 / 458 |
| **Holdout: `hist_gb_balanced` (raw)** | 0.93 | 0.386% | `99.930%` | **`94.624%`** | 0.9233 | **0.8928** | 0.999713 | 0.9078 | **0.8987** | 0.9593 | 0.9989 | 0.9076 | 1,915 / 159 / 553,415 / 230 |
| **Holdout: `blend_with_early_detection`** | 0.31 | 0.386% | `99.931%` | **`94.532%`** | **0.9286** | 0.8909 | **0.999734** | **0.9094** | 0.8982 | **0.9618** | **0.9991** | **0.9092** | 1,911 / 147 / 553,427 / 234 |
| **1st Fraud vs Legit: `hist_gb_balanced`** | 0.93 | 0.039% | `99.961%` | **`87.371%`** | 0.5062 | 0.7477 | 0.999713 | 0.6037 | 0.6826 | 0.7076 | **0.9963** | 0.6150 | 163 / 159 / 553,415 / 55 |
| **1st Fraud vs Legit: `blend_with_early`** | 0.31 | 0.039% | `99.964%` | **`88.060%`** | **0.5304** | **0.7615** | **0.999734** | **0.6252** | **0.7004** | **0.7552** | 0.9959 | **0.6353** | 166 / 147 / 553,427 / 52 |
| **Burst Fraud vs Legit: `hist_gb_balanced`** | 0.93 | 0.347% | `99.940%` | **`95.445%`** | 0.9168 | **0.9092** | 0.999713 | 0.9130 | **0.9107** | 0.9659 | 0.9992 | 0.9127 | 1,752 / 159 / 553,415 / 175 |
| **Burst Fraud vs Legit: `blend_with_early`** | 0.31 | 0.347% | `99.941%` | **`95.264%`** | **0.9223** | 0.9056 | **0.999734** | **0.9139** | 0.9089 | **0.9679** | **0.9994** | **0.9136** | 1,745 / 147 / 553,427 / 182 |
| **Cold-Start (`prior<5`): `early_detection`** | 0.31 | **100.0%** | `96.250%` | **N/A*** | 1.0000 | 0.9625 | **N/A*** | 0.9809 | 0.9698 | **N/A*** | **N/A*** | 0.0000 | 77 / 0 / 0 / 3 |
| **Entity-Disjoint: `customer_disjoint`** | 0.93 | 0.629% | `99.908%` | **`96.346%`** | 0.9262 | 0.9274 | 0.999532 | 0.9268 | 0.9272 | 0.9722 | 0.9993 | 0.9263 | 1,405 / 112 / 239,204 / 110 |
| **Entity-Disjoint: `merchant_disjoint`** | 0.93 | 0.553% | `99.786%` | **`90.676%`** | 0.8012 | 0.8146 | 0.998876 | 0.8079 | 0.8119 | 0.8756 | 0.9955 | 0.8068 | 1,169 / 290 / 257,675 / 266 |
| **Entity-Disjoint: `both_disjoint` (0%/0%)** | 0.93 | 0.611% | `99.769%` | **`87.842%`** | 0.8473 | 0.7577 | 0.999161 | 0.8000 | 0.7741 | 0.8540 | 0.9926 | 0.8001 | 222 / 40 / 47,620 / 71 |

*\*Cold-start holdout note: All `80` rows (`16` newly introduced cards) with `customer_prior_transaction_count < 5` are **100% fraudulent (`0` legitimate rows)** — a Sparkov generator artifact! Because `TN + FP = 0`, Specificity, Balanced Accuracy, PR-AUC, and ROC-AUC are mathematically undefined.*

---

## 3. Separate Balanced 1:1 Diagnostic Sample *(NOT Natural Holdout)*

To illustrate accuracy equivalence when class prevalence is strictly 50/50, we sampled **all `2,145` holdout frauds + `2,145` random holdout legitimate transactions** (`n = 4,290`, `seed = 42`). **Do NOT report these Precision/PR-AUC values as real-world operational metrics.**

| Model (50/50 Diagnostic Sample) | Ord. Acc. | Bal. Acc. | Recall | Specificity | Prec. (inflated by 50% prev.) | F1 | MCC | TP / FP / TN / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hist_gb_balanced` (`t=0.93`) | **`94.615%`** | **`94.615%`** | 0.8928 | 0.999534 | 0.9995 | 0.9431 | 0.8974 | 1,915 / 1 / 2,144 / 230 |
| `blend_with_early_detection` (`t=0.31`) | **`94.499%`** | **`94.499%`** | 0.8909 | 0.999068 | 0.9990 | 0.9418 | 0.8952 | 1,911 / 2 / 2,143 / 234 |

---

## 4. First-Observed Fraud vs Subsequent Fraud Burst (Holdout)

Ordinary accuracy on **`1st Fraud vs Legit`** reads **`99.9641%`** — even *higher* than full holdout (`99.9314%`) simply because the cohort fraud rate dropped from `0.386%` to `0.0394%`! Yet the **realistic metrics reveal the exact true difficulty**:

- **Baseline (`hist_gb_balanced`, `t=0.93`):** Balanced Accuracy **`87.37%`**, Precision **`0.5062`**, Recall **`0.7477`**, **F1 `0.6037`**, **PR-AUC `0.7076`**.
- **Improved (`blend_with_early_detection`, `t=0.31`):** Balanced Accuracy **`88.06%` (`+0.69 pp`)**, Precision **`0.5304` (`+2.42 pp`)**, Recall **`0.7615` (`+1.38 pp`)**, **F1 `0.6252` (`+2.15 pp`)**, **PR-AUC `0.7552` (`+4.76 pp`)**.
- By contrast, on **burst continuations** (`1,927` rows), balanced accuracy is `95.26%–95.44%` and F1 is `0.913–0.914`.

---

## 5. Evidence of Synthetic Dataset Separability

Verified across prior audit & ablation runs (`reports/model_overfitting_leakage_generalisation_audit.md`, `reports/fraud_detection_generalisation_improvement.md`):
- **`84.81%`** of training fraud occurs overnight (`22:00–03:59`).
- **Tight category-specific fraud amount bands** (`grocery_pos`: `$237–$398`, `shopping_net`: `$718–$1,295`, `gas_transport`: `$6–$25`).
- **`amount + category` alone** scores `0.7790` val PR-AUC (`0.7400` 1st-fraud PR-AUC).
- **100.0%** of consecutive same-card fraud pairs in training occur within **48 hours** (`99.68%` within 24 h; median `1.08 h`).
- **100%** of holdout cold-start rows (`prior_count < 5`, `n=80`) and **100%** of validation cold-start rows (`n=95`) are fraudulent.
- **Closed entity universe:** `98.27%` of holdout cards and `100%` of holdout merchants appear in training.

---

## 6. External Generalisation Investigation (`data/external/`)

No independent real-world fraud dataset exists in `data/external/` (directory is empty).

### Feature-Mapping Compatibility With Major Public Real-World Fraud Datasets
| Public Real-World Dataset | Schema / Features | Direct Compatibility With Kharcha-Suraksha Model |
|---|---|---|
| **ULB European Credit Card Fraud** (`284,807` tx, `0.17%` fraud) | `Time`, `Amount`, PCA-anonymized `V1..V28` | **Incompatible** — no `cc_num`, `merchant`, `category`, or coordinates; cannot build stateful/rolling/geo features. |
| **IEEE-CIS Fraud Detection** (`590,540` tx, `3.5%` fraud) | Anonymized `card1..card6`, `TransactionAmt`, `ProductCD`, `C1..C14`, `D1..D15`, `V1..V339` | **Partial (requires re-engineering)** — supports entity history (`card1`) & amount/time features, but lacks merchant coordinates & identical category taxonomy. |
| **PaySim Mobile Money** (`6.3M` tx) | `step`, `type`, `amount`, `nameOrig`, `nameDest`, balances | **Synthetic** — different domain & synthetic generator, not real-world card-network validation. |

**Recommended external benchmark path:** Treat this repository as a **behavioural fraud-analytics methodology benchmark** on Sparkov data. To test real-world generalisation separately, run the same leak-free chronological training, calibration, and first-fraud evaluation framework (`src/evaluate.py`, `src/threshold_analysis.py`, `src/realistic_evaluation.py`) on **IEEE-CIS Fraud Detection** with dataset-specific feature adapters (never mix schemas).

---

## 7. Recommended Headline Metrics & Final Justified Model Selection

**Never lead with `99.93%` ordinary accuracy.** Report these headline metrics in order:
1. **PR-AUC** (primary ranking metric under extreme imbalance)
2. **First-Observed Fraud PR-AUC / F1 / Recall** (early-detection capability before a burst builds)
3. **Balanced Accuracy & MCC** (class-symmetric thresholded performance)
4. **Precision / Recall / F1 / F2** at the documented operating threshold
5. **Brier Score & ECE** (probability calibration reliability)
6. **Entity-Disjoint Balanced Accuracy & PR-AUC** (unseen-entity realism)

**Final Selected Model:** **`blend_with_early_detection`** (`models/improved_calibrated_bundle.joblib`, calibrated `t=0.31`, cold-start routed to `early_detection_no_prev5`).
- Chosen over `hist_gb_balanced` **not** because ordinary accuracy edged from `99.930%` to `99.931%`, but because on untouched holdout it delivers:
  - **Higher First-Observed Fraud PR-AUC (`0.7552` vs `0.7076`, `+4.8 pp`)** & **Balanced Accuracy (`88.06%` vs `87.37%`)**
  - **Higher overall PR-AUC (`0.9618` vs `0.9593`), F1 (`0.9094` vs `0.9078`), MCC (`0.9092` vs `0.9076`), and fewer false positives (`147` vs `159`)**
  - **Dramatically better probability calibration (ECE `0.000355` vs `0.003279`, 9.2× improvement; Brier `0.000538` vs `0.001553`)**
- Original baseline (`models/baseline_hist_gb_balanced.joblib`) remains preserved unchanged for reference.
