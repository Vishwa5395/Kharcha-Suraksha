# Kharcha-Suraksha — Final Modelling, Evaluation & Holdout Report

**Date:** 2026-12-22  
**Selected Model:** `hist_gb_balanced` (`HistGradientBoostingClassifier`, `class_weight="balanced"`)  
**Decision Threshold:** `0.93` (Validation Best-F1)  
**Saved Model Artifact:** `models/final_model.joblib` (`0.28 MB`)

---

## 1. Executive Summary

Across 8 systematically compared classifiers trained on **1,037,340** chronological transactions and validated on **259,335** subsequent transactions, **`hist_gb_balanced`** achieved the highest validation **PR-AUC (`0.9817`)** with fast CPU training (`30.9s`). After tuning the decision threshold on validation data (`0.50 → 0.93`), validation F1 rose from `0.8317` to **`0.9406`** (false positives cut from `579` to `94`).

On the **untouched final holdout** (**555,719** transactions, H2 2020), the model retained strong generalization:

- **PR-AUC:** `0.9593` (validation: `0.9817`)
- **ROC-AUC:** `0.9989` (validation: `0.9996`)
- **Precision:** `0.9233` | **Recall:** `0.8928` | **F1:** `0.9078` | **MCC:** `0.9076`
- **Confusion Matrix:** `TP = 1,915`, `FP = 159`, `TN = 553,415`, `FN = 230` (`FPR = 0.029%`)

---

## 2. Step 2.16 & 2.17 — Candidate Model Comparison (Validation, `t = 0.50`)

- `dummy_most_frequent`: PR-AUC `0.0059`, ROC-AUC `0.5000`, F1 `0.0000`, Accuracy `0.9941` — proves accuracy is misleading under severe imbalance.
- `sgd_logistic_balanced`: PR-AUC `0.1586`, ROC-AUC `0.9754`, F1 `0.2341`, Recall `0.9122`
- `decision_tree_balanced`: PR-AUC `0.6128`, ROC-AUC `0.9876`, F1 `0.5125`, Recall `0.9792`
- `logistic_regression_balanced`: PR-AUC `0.6450`, ROC-AUC `0.9911`, F1 `0.3053`, Recall `0.9558`
- `logistic_regression_undersampled_1to10`: PR-AUC `0.7411`, ROC-AUC `0.9890`, F1 `0.6206`, Precision `0.4967` — demonstrates 1:10 training-only undersampling substantially improved linear precision/PR-AUC over balanced class weights.
- `random_forest_balanced`: PR-AUC `0.9544`, ROC-AUC `0.9982`, F1 `0.8508`, fit `156.7s`, size `2.08 MB`
- `hist_gb_unweighted`: PR-AUC `0.9802`, ROC-AUC `0.9997`, F1 `0.9316`, Precision `0.9718`, Recall `0.8947`, fit `35.3s`, size `0.34 MB`
- **`hist_gb_balanced` (Selected):** PR-AUC **`0.9817`**, ROC-AUC `0.9996`, F1 `0.8317`, Recall `0.9798`, fit `30.9s`, size `0.28 MB`

Note: `hist_gb_unweighted` achieved nearly identical PR-AUC (`0.9802`) and better out-of-the-box calibration at `t=0.50` (`F1=0.9316`). It is preserved in `models/hist_gb_unweighted.joblib` as a strong runner-up if calibrated raw probabilities are prioritized without post-hoc calibration.

---

## 3. Step 2.18 — Operating Points & Risk Tiers

See `reports/step_2_18_operating_points.csv` and `reports/figures/val_threshold_tradeoffs.png`.

Why `t = 0.93`? Balanced class weighting scales positive log-odds by roughly `ln(N_neg / N_pos) ≈ ln(172.8) ≈ 5.15`, pushing well-separated scores above `0.90`. Threshold `0.93` maximizes validation F1 without assuming an invented business cost matrix.

Alternative operating points (depending on analyst capacity):
- **Recall-focused (`t = 0.90`, Best F2):** captures `1,469/1,538` frauds (`95.5%`) with `127` false positives.
- **High-Recall (`t = 0.77`, P ≥ 0.85):** captures `1,493/1,538` frauds (`97.1%`) with `259` false positives.
- **Precision-focused (`t = 0.97`, R ≥ 0.90):** captures `1,393/1,538` frauds (`90.6%`) with only `48` false positives (`96.7%` precision).

---

## 4. Step 2.20 — Prevalence Shift Analysis

Monthly breakdown (`reports/step_2_20_prevalence_shift_monthly.csv`, `reports/figures/monthly_fraud_prevalence_shift.png`) explains the drop from `0.575%`/`0.593%` (train/val) to `0.386%` (holdout):

- **Early 2019 (train):** peak fraud rates (`2019-01`: `0.963%`, `2019-02`: `1.037%`).
- **Late 2019 (train):** `2019-12` volume surge (`141,060` tx) with `592` frauds (`0.420%`).
- **Validation (Mar–Jun 2020):** moderate volume (`60k–74k` tx/mo), `0.451%–0.709%` fraud rate.
- **Holdout (Jun–Dec 2020):** summer dip (`2020-07`: `0.374%`) plus a dramatic **December 2020** drop (`139,538` tx, `258` frauds = **`0.185%`**).

Lower prevalence mechanically compresses precision and PR-AUC even when ranking quality stays nearly constant (`ROC-AUC: 0.9996 → 0.9989`).

---

## 5. Generated Figures

- `reports/figures/val_pr_curves.png`
- `reports/figures/val_roc_curves.png`
- `reports/figures/val_model_comparison.png`
- `reports/figures/val_cm_dummy.png`, `val_cm_winner_t05.png`, `val_cm_runner_up_t05.png`, `val_cm_winner_optimal.png`
- `reports/figures/val_threshold_tradeoffs.png`
- `reports/figures/val_permutation_importance_top20.png`
- `reports/figures/holdout_pr_curve.png`, `holdout_roc_curve.png`, `holdout_cm_optimal.png`
- `reports/figures/val_vs_holdout_comparison.png`
- `reports/figures/monthly_fraud_prevalence_shift.png`
