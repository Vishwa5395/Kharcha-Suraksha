# Kharcha-Suraksha — Fraud Detection Generalisation Improvement & Reliability Report

**Date:** 2026-12-22  
**Original Baseline (preserved):** `models/baseline_hist_gb_balanced.joblib` (raw `hist_gb_balanced`, `t=0.93`)  
**Improved Active Strategy:** `models/improved_calibrated_bundle.joblib` (**`blend_with_early_detection`**, `t=0.31`)  
- **Established customers (`prior_count >= 5`):** `0.40 * Platt(hist_gb_balanced) + 0.40 * hist_gb_unweighted + 0.20 * early_detection_no_prev5`  
- **Cold-start customers (`prior_count < 5`):** routed strictly to `early_detection_no_prev5` (excludes raw `prior_count`, `prior_total_value`, and `rolling_prev5` to avoid Sparkov's `prior_count < 5 = 100% fraud` artifact!)

---

## 1. Executive Comparison: Original Baseline vs Improved (Untouched Holdout)

| Metric | Baseline (`hist_gb_balanced` raw, `t=0.93`) | Improved (`blend_with_early_detection`, `t=0.31`) | Change |
|---|---:|---:|---:|
| **Overall PR-AUC** | `0.9593` | **`0.9618`** | **`+0.0025`** |
| **Overall ROC-AUC** | `0.9989` | **`0.9991`** | **`+0.0002`** |
| **Overall Precision** | `0.9233` | **`0.9286`** | **`+0.0052`** |
| **Overall Recall** | **`0.8928`** (`1,915/2,145`) | `0.8909` (`1,911/2,145`) | `-0.0019` (`-4` TP) |
| **Overall F1** | `0.9078` | **`0.9094`** | **`+0.0016`** |
| **Overall F2** | **`0.8987`** | `0.8982` | `-0.0005` |
| **MCC** | `0.9076` | **`0.9092`** | **`+0.0016`** |
| **False Positives** | `159` | **`147`** | **`-12` FP (`-7.5%`)** |
| **First-Observed Fraud PR-AUC** | `0.7076` | **`0.7552`** | **`+0.0476` (+4.8 pp)** |
| **First-Observed Fraud Recall** | `0.7477` | **`0.7615`** | **`+0.0138` (+1.4 pp)** |
| **Subsequent Burst Recall** | **`0.9092`** | `0.9056` | `-0.0036` |
| **Brier Score (calibration)** | `0.001553` | **`0.000538`** | **`-65.4%` (2.9× better)** |
| **10-Bin ECE (calibration)** | `0.003279` | **`0.000355`** | **`-89.2%` (9.2× better)** |

*Holdout was evaluated **once** after all strategy, calibration, blending, and threshold decisions were finalized strictly on the validation partition.*

---

## 2. Why Original Performance Was Unusually High

1. **Conventional overfitting:** **Not detected** (`Train→Val` gap at `t=0.93`: `-0.0122` PR-AUC, `-0.0159` F1).
2. **Direct/temporal/duplicate leakage:** **Not detected** across full code & data scans.
3. **Synthetic Sparkov separability (Confirmed):** `84.81%` of frauds occur between `22:00` and `03:59`, with tight category-specific amount bands (`grocery_pos`: `$237–$398`, `shopping_net`: `$718–$1,295`). `amt + category + hour` alone achieves `0.8576` PR-AUC / `0.9976` ROC-AUC.
4. **Fraud-burst autocorrelation (Confirmed):** On training data (`5,365` consecutive fraud pairs), **`99.68%`** occur within **24 hours** and **`100.00%`** within **48 hours** (median gap `1.08 h`). Zero validation fraud cards had prior fraud in training — every compromised card experiences one ~48-hour burst.
5. **Closed-population overlap (Confirmed):** `97.95%` of validation cards, `98.27%` of holdout cards, and **`100%`** of merchants appear in training.
6. **Cold-start synthetic artifact (Confirmed):** All `95` validation transactions with `customer_prior_transaction_count < 5` (`19` newly introduced cards) were **`100%` fraudulent** — a pure generator artifact mitigated at inference via cold-start routing to `early_detection_no_prev5`.

---

## 3. Phase B — First-Observed Fraud vs Subsequent Burst Fraud (Validation)

| Cohort (`hist_gb_balanced`, `t=0.93`) | Fraud Tx | Unique Cards | TP | FN | Recall | PR-AUC (vs all legit) | Score P10 | Score Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`first_ever_global` (1st fraud ever)** | **159** | **159** | 131 | 28 | **`0.8239`** | **`0.8298`** | `0.7871` | `0.9971` |
| **`subsequent_in_episode_7d` (burst)** | **1,379** | **159** | 1,318 | 61 | **`0.9558`** | **`0.9844`** | `0.9840` | `0.9994` |
| `cold_start_prior_lt_5` *(100% fraud quirk)* | 95 | 19 | 94 | 1 | `0.9895` | `0.9901` | `0.9980` | `0.9998` |
| `all_fraud` | 1,538 | 159 | 1,449 | 89 | `0.9421` | `0.9817` | `0.9742` | `0.9993` |

- **Burst gap:** Subsequent-in-episode recall is **`+13.2 pp` higher** and PR-AUC is **`+0.1546` higher** than first-ever fraud!

---

## 4. Phase C — Isolated Unseen-Customer & Unseen-Merchant Generalisation

Entity histories (`prior_*`, `prev5_*`, `geo_velocity_*`) were **recomputed completely isolated** inside each split — zero training-entity state leaked into held-out entities (`src/phase_c_entity_disjoint.py`).

| Evaluation Protocol | Customer Overlap | Merchant Overlap | PR-AUC | ROC-AUC | Precision (`0.93`) | Recall (`0.93`) | F1 (`0.93`) | 1st-Fraud Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing chronological val | 97.95% | 100.0% | `0.9817` | `0.9996` | `0.9391` | `0.9421` | `0.9406` | `0.8239` |
| **Customer-disjoint (C1)** | **0.00%** | 100.0% | **`0.9722`** | `0.9993` | `0.9262` | `0.9274` | **`0.9268`** | **`0.8025`** |
| **Merchant-disjoint (C2)** | 100.0% | **0.00%** | **`0.8756`** | `0.9955` | `0.8012` | `0.8146` | **`0.8079`** | **`0.7573`** |
| **Both-disjoint (C3)** | **0.00%** | **0.00%** | **`0.8540`** | `0.9926` | `0.8473` | `0.7577` | **`0.8000`** | **`0.6767`** |

- **Customer generalisation is strong** (`-0.0095` PR-AUC at 0% overlap).
- **Merchant generalisation drops sharply** (`-0.1061` PR-AUC, `-0.1327` F1), reflecting both merchant-baseline dependence and partial thinning of each card's burst sequence when 20% of merchants are held out.
- **Cold-start both-disjoint first-fraud recall drops to `0.6767`** — a far more realistic upper bound for unseen real-world onboarding than `0.94`.

---

## 5. Phase D — 14-Configuration Ablation & Sensitivity Summary (Validation)

Full CSV: `reports/generalisation/phase_d_14_ablation_results.csv`.

| Config | Features | Val PR-AUC | **1st-Fraud PR-AUC** | Best Val F1 (`t`) |
|---|---:|---:|---:|---:|
| `01_amount_only` | 2 | `0.3623` | `0.0465` | `0.4611` (`0.99`) |
| `02_amount_plus_category` | 18 | **`0.7790`** | **`0.7400`** | `0.7298` (`0.99`) |
| `03_amount_category_hour` | 21 | `0.8576` | `0.7299` | `0.7887` (`0.98`) |
| `04_tx_without_amount` | 17 | `0.0123` | `0.0014` | `0.0293` (`0.63`) |
| `08_tx_plus_rolling_prev5` | 45 | **`0.9607`** | `0.6397` | `0.9110` (`0.98`) |
| `11_complete_no_rolling_prev5` | 70 | `0.9191` | `0.8075` | `0.8442` (`0.96`) |
| `12_complete_no_hour` | 81 | `0.9683` | **`0.7166`** | `0.9211` (`0.97`) |
| `13_complete_no_amount` | 82 | `0.9795` | `0.8182` | `0.9353` (`0.97`) |
| `10_complete_feature_set` | 84 | **`0.9817`** | **`0.8298`** | **`0.9406`** (`0.93`) |

- **Sensitivity slices (`t=0.93`):** Overnight (`22:00–03:59`, `2.13%` fraud) → PR-AUC `0.9900`, F1 `0.9513` vs Daytime (`0.12%` fraud) → PR-AUC `0.9236`, F1 `0.8814`. Amount Q3 (`n=64,809`, only **`14` frauds**) → PR-AUC `0.7542`, Recall `0.6429` vs Q4 (`1,209` frauds) → PR-AUC `0.9924`, F1 `0.9534`.

---

## 6. Phase F — Calibration Comparison (Fit 1st Half Val → Eval 2nd Half Val)

| Candidate | Val2 PR-AUC | Val2 1st-Fraud PR-AUC | Brier | 10-Bin ECE | Best `t` | Best F1 |
|---|---:|---:|---:|---:|---:|---:|
| `hist_gb_balanced_raw` | `0.9795` | `0.7965` | `0.001737` | `0.003539` | `0.91` | `0.9414` |
| `hist_gb_balanced_platt` | `0.9795` | `0.7965` | `0.000581` | `0.000267` | `0.31` | `0.9410` |
| `hist_gb_balanced_isotonic` | `0.9750` | `0.7834` | `0.000587` | `0.000231` | `0.62` | `0.9401` |
| `hist_gb_unweighted_raw` | `0.9790` | `0.7806` | `0.000665` | `0.000366` | `0.28` | `0.9353` |
| `blend_bal_platt_plus_unw` | **`0.9814`** | `0.7987` | **`0.000567`** | **`0.000222`** | `0.44` | **`0.9465`** |
| **`blend_with_early_detection` (Selected)** | **`0.9807`** | **`0.8196`** | **`0.000603`** | **`0.000486`** | **`0.30`** | **`0.9433`** |

Selected `blend_with_early_detection` for achieving the highest **first-fraud PR-AUC (`0.8196`)** among all well-calibrated candidates (`Brier < 0.0007`, `ECE < 0.0005`).

---

## 7. Phase G — Holdout Monthly & Category Breakdown (Baseline vs Improved)

- **Notable monthly wins:** `2020-07` F1 **`0.8736 → 0.8875`** (PR-AUC `0.9376 → 0.9454`); `2020-11` F1 **`0.9207 → 0.9331`** (PR-AUC `0.9698 → 0.9747`); `2020-06` F1 `0.9179 → 0.9213`.
- **Minor regression:** `2020-12` (`0.1849%` fraud) F1 `0.8842 → 0.8738` (`+1` FP, `+4` FN).
- **Category PR-AUC improved on 11 of 14 categories**, notably `misc_pos` (`0.8159 → 0.8661`), `grocery_net` (`0.8428 → 0.8764`, F1 `0.7143 → 0.7945`), `personal_care` (`0.7247 → 0.7449`), `kids_pets` (`0.8024 → 0.8242`), and `travel` (`0.6880 → 0.7068`). Small fraud counts (`40–72` per category) warrant caution when interpreting single-threshold recall dips (`travel` `0.500 → 0.475`, `food_dining` `0.537 → 0.482`, `personal_care` `0.600 → 0.557`).

---

## 8. Remaining Limitations
- Benchmark reflects **Sparkov synthetic data** (closed entities, 48h fraud bursts, category-locked amounts, overnight skew) — not real-world card networks.
- Merchant-disjoint performance (`0.8756` PR-AUC) and both-disjoint first-fraud recall (`0.6767`) show real sensitivity to unseen merchants.
- Low-amount fraud categories still need lower/category-aware thresholds if business policy prioritizes recall there.
- Future validation should evaluate this exact `src/` pipeline on a non-Sparkov dataset (e.g., IEEE-CIS or PaySim).
