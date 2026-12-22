"""Phases E, F, G, H: Early-detection model test, probability calibration, validation selection & final once-only holdout comparison."""

from __future__ import annotations

import gc
import json
import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import load_config, resolve_path
from src.data_loader import load_preprocessed_arrays
from src.evaluate import compute_binary_metrics


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_prob[m].mean()) - float(y_true[m].mean()))
    return float(ece)


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.98, 94):
        f1 = float(f1_score(y_true, (y_prob >= t).astype(np.int8), zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 4), round(best_f1, 4)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "generalisation"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    time_col = cfg["project"]["time_col"]
    target_col = cfg["project"]["target_col"]
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        split_ts = pd.to_datetime(json.load(fh)["split_timestamp"])

    # Build chronological fraud-order masks for validation (holdout untouched!)
    tr_meta = pd.read_csv(
        resolve_path(cfg["paths"]["rolling_train"]),
        usecols=[time_col, "cc_num", target_col, "customer_prior_transaction_count"],
        dtype={"cc_num": "string"},
    )
    tr_meta["ts"] = pd.to_datetime(tr_meta[time_col])
    all_f = tr_meta[tr_meta[target_col] == 1].sort_values(["cc_num", "ts"])
    first_ever_trval_idx = set(all_f.groupby("cc_num").head(1).index)
    val_mask_all = (tr_meta["ts"] >= split_ts).to_numpy()
    val_meta = tr_meta.loc[val_mask_all].copy()
    val_first_ever = val_meta.index.isin(first_ever_trval_idx)
    val_cold_start = (val_meta["customer_prior_transaction_count"].to_numpy() < 5)
    del tr_meta, all_f, val_meta
    gc.collect()

    # Load train + val arrays
    X_train, y_train, feature_names = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["train_preprocessed"]),
        target_col=target_col,
        chunksize=50000,
    )
    X_val, y_val, _ = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["val_preprocessed"]),
        target_col=target_col,
        chunksize=50000,
        feature_columns=feature_names,
    )
    is_legit_val = y_val == 0
    is_subseq_val = (y_val == 1) & (~val_first_ever)

    # --- Phase E: Train dedicated Early-Detection model (NO rolling_prev5 & NO raw prior_count volume shortcuts!) ---
    drop_for_early = {
        "customer_prev5_count", "customer_prev5_amt_mean", "customer_prev5_amt_std",
        "customer_prev5_amt_max", "customer_prev5_amt_min",
        "customer_amt_vs_prev5_mean_ratio", "customer_amt_minus_prev5_mean",
        "merchant_prev5_count", "merchant_prev5_amt_mean", "merchant_prev5_amt_std",
        "merchant_prev5_amt_max", "merchant_prev5_amt_min",
        "merchant_amt_vs_prev5_mean_ratio", "merchant_amt_minus_prev5_mean",
        "customer_prior_transaction_count", "merchant_prior_transaction_count",
        "customer_prior_total_value", "merchant_prior_total_value",
    }
    early_idxs = [i for i, f in enumerate(feature_names) if f not in drop_for_early and f.replace("__was_missing", "") not in drop_for_early]
    early_names = [feature_names[i] for i in early_idxs]

    print(f"=== [Phase E] Training Early-Detection Model ({len(early_idxs)} features, unweighted calibrated HistGB) ===")
    t0 = time.perf_counter()
    early_clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        max_depth=7,
        min_samples_leaf=60,
        l2_regularization=2.0,
        class_weight=None,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=seed,
    )
    early_clf.fit(X_train[:, early_idxs], y_train)
    p_early_val = early_clf.predict_proba(X_val[:, early_idxs])[:, 1]
    print(f"Trained early_detection model in {time.perf_counter()-t0:.1f}s")

    # Compare full balanced, full unweighted, early_detection, and blend (50/50 avg with calibrated/unweighted)
    p_bal_val = np.load(models_dir / "val_probs" / "hist_gb_balanced_val_probs.npy").astype(np.float64)
    p_unw_val = np.load(models_dir / "val_probs" / "hist_gb_unweighted_val_probs.npy").astype(np.float64)

    # Free X_train before calibration & holdout!
    del X_train, y_train
    gc.collect()

    # --- Phase F: Probability Calibration on dedicated temporal split (1st half val fit -> 2nd half val eval) ---
    print("\n=== [Phase F] Probability Calibration Comparison (Fit 1st Half Val -> Eval 2nd Half Val) ===")
    mid = len(y_val) // 2
    y_cf, y_ce = y_val[:mid], y_val[mid:]
    fe_ce = val_first_ever[mid:]
    leg_ce = y_ce == 0

    platt_bal = LogisticRegression(solver="lbfgs").fit(safe_logit(p_bal_val[:mid]), y_cf)
    p_bal_platt_val = platt_bal.predict_proba(safe_logit(p_bal_val))[:, 1]

    iso_bal = IsotonicRegression(out_of_bounds="clip").fit(p_bal_val[:mid], y_cf)
    p_bal_iso_val = iso_bal.predict(p_bal_val)

    platt_unw = LogisticRegression(solver="lbfgs").fit(safe_logit(p_unw_val[:mid]), y_cf)
    p_unw_platt_val = platt_unw.predict_proba(safe_logit(p_unw_val))[:, 1]

    # Blend of calibrated hist_gb_balanced (Platt) + hist_gb_unweighted + early_detection
    p_blend_val = 0.50 * p_bal_platt_val + 0.50 * p_unw_val
    p_early_blend_val = 0.40 * p_bal_platt_val + 0.40 * p_unw_val + 0.20 * p_early_val

    cal_rows = []
    for name, probs_full in [
        ("hist_gb_balanced_raw", p_bal_val),
        ("hist_gb_balanced_platt", p_bal_platt_val),
        ("hist_gb_balanced_isotonic", p_bal_iso_val),
        ("hist_gb_unweighted_raw", p_unw_val),
        ("hist_gb_unweighted_platt", p_unw_platt_val),
        ("early_detection_no_prev5", p_early_val),
        ("blend_bal_platt_plus_unw", p_blend_val),
        ("blend_with_early_detection", p_early_blend_val),
    ]:
        pe = probs_full[mid:]
        pr_all = float(average_precision_score(y_ce, pe))
        roc_all = float(roc_auc_score(y_ce, pe))
        brier = float(brier_score_loss(y_ce, pe))
        ece = ece_score(y_ce, pe, n_bins=10)
        # First-ever fraud PR-AUC (vs legit in 2nd half val)
        y_fe = np.concatenate([y_ce[fe_ce], y_ce[leg_ce]])
        p_fe = np.concatenate([pe[fe_ce], pe[leg_ce]])
        fe_pr = float(average_precision_score(y_fe, p_fe)) if fe_ce.sum() > 0 else float("nan")
        bt, bf1 = find_best_f1_threshold(y_ce, pe)
        pred_bt = (pe >= bt).astype(np.int8)
        cal_rows.append({
            "candidate": name,
            "val2_pr_auc": round(pr_all, 4),
            "val2_first_fraud_pr_auc": round(fe_pr, 4),
            "val2_roc_auc": round(roc_all, 4),
            "val2_brier": round(brier, 6),
            "val2_ece_10bin": round(ece, 6),
            "val2_best_t": bt,
            "val2_best_f1": bf1,
            "val2_precision": round(float(precision_score(y_ce, pred_bt, zero_division=0)), 4),
            "val2_recall": round(float(recall_score(y_ce, pred_bt, zero_division=0)), 4),
            "val2_first_fraud_recall": round(float((pe[fe_ce] >= bt).mean()), 4) if fe_ce.sum() > 0 else float("nan"),
        })

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out_dir / "phase_ef_calibration_and_candidates.csv", index=False)
    print(cal_df.to_string(index=False))

    # Full-validation threshold tuning for the winning calibrated architecture:
    # Check `hist_gb_unweighted_raw` vs `hist_gb_balanced_platt` vs `blend_bal_platt_plus_unw`
    # Selection rule (transparent, validation-only):
    #   Highest composite PR-AUC + Calibration (Brier < 0.0007, ECE < 0.0005) + First-fraud PR-AUC!
    qualified = cal_df[(cal_df["val2_brier"] < 0.0007) & (cal_df["val2_ece_10bin"] < 0.0005)].copy()
    if qualified.empty:
        winner_key = "hist_gb_unweighted_raw"
    else:
        qualified["rank_score"] = qualified["val2_pr_auc"] + qualified["val2_first_fraud_pr_auc"]
        winner_key = str(qualified.sort_values("rank_score", ascending=False).iloc[0]["candidate"])

    print(f"\n=== Selected Improved Strategy (Validation Only): {winner_key} ===")

    # Refit Platt calibrator for hist_gb_balanced on FULL validation ONLY if winner uses Platt (never holdout!)
    # Actually keep the 1st-half-val calibrator OR refit on full validation (still strictly pre-holdout!).
    platt_bal_full = LogisticRegression(solver="lbfgs").fit(safe_logit(p_bal_val), y_val)
    platt_unw_full = LogisticRegression(solver="lbfgs").fit(safe_logit(p_unw_val), y_val)

    # Save the early_detection auxiliary model as well (always useful for cold-start analysis & fallback!)
    joblib.dump(
        {"model": early_clf, "feature_names": early_names, "feature_indices": early_idxs, "name": "early_detection_no_prev5"},
        models_dir / "early_detection_model.joblib",
        compress=3,
    )

    # Helper to map winner_key to calibrated validation probs + optimal threshold
    probs_map_full_val = {
        "hist_gb_balanced_raw": p_bal_val,
        "hist_gb_balanced_platt": platt_bal_full.predict_proba(safe_logit(p_bal_val))[:, 1],
        "hist_gb_balanced_isotonic": p_bal_iso_val,
        "hist_gb_unweighted_raw": p_unw_val,
        "hist_gb_unweighted_platt": platt_unw_full.predict_proba(safe_logit(p_unw_val))[:, 1],
        "early_detection_no_prev5": p_early_val,
        "blend_bal_platt_plus_unw": 0.50 * platt_bal_full.predict_proba(safe_logit(p_bal_val))[:, 1] + 0.50 * p_unw_val,
        "blend_with_early_detection": 0.40 * platt_bal_full.predict_proba(safe_logit(p_bal_val))[:, 1] + 0.40 * p_unw_val + 0.20 * p_early_val,
    }
    w_val_probs = probs_map_full_val[winner_key]
    best_t_val, best_f1_val = find_best_f1_threshold(y_val, w_val_probs)
    # Also compute recall-oriented (F2) threshold for reporting
    best_t_f2, best_f2_val = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 91):
        f2 = float(fbeta_score(y_val, (w_val_probs >= t).astype(np.int8), beta=2.0, zero_division=0))
        if f2 > best_f2_val:
            best_f2_val, best_t_f2 = f2, float(t)

    print(f"Validation optimal threshold (Best F1) for {winner_key}: t={best_t_val:.2f} (F1={best_f1_val:.4f}) | Best F2: t={best_t_f2:.2f} (F2={best_f2_val:.4f})")

    # Save improved bundle (preserving baseline_hist_gb_balanced.joblib untouched!)
    bal_bundle = joblib.load(models_dir / "baseline_hist_gb_balanced.joblib")
    unw_bundle = joblib.load(models_dir / "hist_gb_unweighted.joblib")
    improved_bundle = {
        "strategy": winner_key,
        "model_balanced": bal_bundle["model"],
        "model_unweighted": unw_bundle["model"],
        "model_early": early_clf,
        "early_feature_indices": early_idxs,
        "early_feature_names": early_names,
        "platt_bal": platt_bal_full,
        "platt_unw": platt_unw_full,
        "feature_names": feature_names,
        "clip_abs": None,
        "decision_threshold": best_t_val,
        "risk_tiers": {"low_max": 0.15, "medium_max": round(best_t_val, 2)},
    }
    joblib.dump(improved_bundle, models_dir / "improved_calibrated_bundle.joblib", compress=3)

    def score_strategy(bundle: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (raw_balanced_score, calibrated_probability)."""
        strat = bundle["strategy"]
        p_b = bundle["model_balanced"].predict_proba(X)[:, 1]
        p_u = bundle["model_unweighted"].predict_proba(X)[:, 1]
        p_bp = bundle["platt_bal"].predict_proba(safe_logit(p_b))[:, 1]
        p_up = bundle["platt_unw"].predict_proba(safe_logit(p_u))[:, 1]
        if strat == "hist_gb_balanced_platt":
            return p_b, p_bp
        if strat == "hist_gb_unweighted_raw":
            return p_b, p_u
        if strat == "hist_gb_unweighted_platt":
            return p_b, p_up
        if strat == "blend_bal_platt_plus_unw":
            return p_b, 0.50 * p_bp + 0.50 * p_u
        if strat == "blend_with_early_detection":
            p_e = bundle["model_early"].predict_proba(X[:, bundle["early_feature_indices"]])[:, 1]
            return p_b, 0.40 * p_bp + 0.40 * p_u + 0.20 * p_e
        return p_b, p_u

    # Free val arrays before loading holdout!
    del X_val
    gc.collect()

    # --- Phase G & H: ONCE-ONLY UNTOUCHED HOLDOUT EVALUATION (Baseline vs Improved) ---
    print("\n=== [Phase H] ONCE-ONLY UNTOUCHED HOLDOUT EVALUATION (Baseline vs Improved) ===")
    X_hold, y_hold, _ = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["holdout_preprocessed"]),
        target_col=target_col,
        chunksize=50000,
        feature_columns=feature_names,
    )
    h_raw_bal, h_cal = score_strategy(improved_bundle, X_hold)
    del X_hold
    gc.collect()

    # Load holdout metadata for first-vs-subsequent & monthly/category analysis
    h_meta = pd.read_csv(
        resolve_path(cfg["paths"]["rolling_test"]),
        usecols=[time_col, "cc_num", "category", target_col],
        dtype={"cc_num": "string"},
    )
    h_meta["ts"] = pd.to_datetime(h_meta[time_col])
    assert len(h_meta) == len(y_hold)
    # Identify holdout first-observed fraud per customer
    hf = h_meta[h_meta[target_col] == 1].sort_values(["cc_num", "ts"])
    h_first_idx = set(hf.groupby("cc_num").head(1).index)
    h_is_first = h_meta.index.isin(h_first_idx)
    h_is_subseq = (y_hold == 1) & (~h_is_first)
    h_is_legit = y_hold == 0

    base_t = 0.93
    imp_t = best_t_val
    m_base = compute_binary_metrics(y_hold, h_raw_bal, threshold=base_t, model_name="baseline_hist_gb_balanced_raw")
    m_base["brier"] = round(float(brier_score_loss(y_hold, h_raw_bal)), 6)
    m_base["ece_10bin"] = round(ece_score(y_hold, h_raw_bal, 10), 6)
    m_base["first_fraud_recall"] = round(float((h_raw_bal[h_is_first] >= base_t).mean()), 4)
    m_base["subseq_fraud_recall"] = round(float((h_raw_bal[h_is_subseq] >= base_t).mean()), 4)
    m_base["first_fraud_pr_auc"] = round(float(average_precision_score(
        np.concatenate([y_hold[h_is_first], y_hold[h_is_legit]]),
        np.concatenate([h_raw_bal[h_is_first], h_raw_bal[h_is_legit]]),
    )), 4)

    m_imp = compute_binary_metrics(y_hold, h_cal, threshold=imp_t, model_name=f"improved_{winner_key}")
    m_imp["brier"] = round(float(brier_score_loss(y_hold, h_cal)), 6)
    m_imp["ece_10bin"] = round(ece_score(y_hold, h_cal, 10), 6)
    m_imp["first_fraud_recall"] = round(float((h_cal[h_is_first] >= imp_t).mean()), 4)
    m_imp["subseq_fraud_recall"] = round(float((h_cal[h_is_subseq] >= imp_t).mean()), 4)
    m_imp["first_fraud_pr_auc"] = round(float(average_precision_score(
        np.concatenate([y_hold[h_is_first], y_hold[h_is_legit]]),
        np.concatenate([h_cal[h_is_first], h_cal[h_is_legit]]),
    )), 4)

    comp_df = pd.DataFrame([m_base, m_imp])
    comp_df.to_csv(out_dir / "phase_h_baseline_vs_improved_holdout.csv", index=False)
    print(comp_df[["model", "threshold", "pr_auc", "roc_auc", "precision", "recall", "f1", "f2", "mcc", "brier", "ece_10bin", "first_fraud_recall", "first_fraud_pr_auc", "subseq_fraud_recall", "tp", "fp", "fn"]].to_string(index=False))

    # Plot Before vs After Reliability Diagram on Holdout (for diagnostic verification only!)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    fp_b, mp_b = calibration_curve(y_hold, h_raw_bal, n_bins=10, strategy="uniform")
    fp_i, mp_i = calibration_curve(y_hold, h_cal, n_bins=10, strategy="uniform")
    axes[0].plot(mp_b, fp_b, marker="o", lw=2, color="#e53e3e", label=f"Baseline raw (ECE={m_base['ece_10bin']:.4f})")
    axes[0].plot(mp_i, fp_i, marker="s", lw=2, color="#38a169", label=f"Improved {winner_key} (ECE={m_imp['ece_10bin']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    axes[0].set_title("Holdout Reliability Diagram: Before vs After")
    axes[0].set_xlabel("Mean Predicted Score / Probability")
    axes[0].set_ylabel("Actual Fraud Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Bar comparison of key metrics
    mk = ["pr_auc", "precision", "recall", "f1", "first_fraud_pr_auc", "first_fraud_recall"]
    ml = ["PR-AUC", "Precision", "Recall", "F1", "1st-Fraud\nPR-AUC", "1st-Fraud\nRecall"]
    x = np.arange(len(mk))
    w = 0.35
    axes[1].bar(x - w / 2, [m_base[k] for k in mk], w, label=f"Baseline raw (t={base_t})", color="#e53e3e", alpha=0.85)
    axes[1].bar(x + w / 2, [m_imp[k] for k in mk], w, label=f"Improved (t={imp_t:.2f})", color="#38a169", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ml, fontsize=8.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Untouched Holdout: Baseline vs Improved")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "gen_phase_h_before_vs_after.png", dpi=150)
    plt.close()

    # Phase G: Monthly & Category holdout breakdown for Improved model
    h_meta["ym"] = h_meta["ts"].dt.strftime("%Y-%m")
    h_meta["p_base"] = h_raw_bal
    h_meta["p_imp"] = h_cal
    m_rows = []
    for ym, g in h_meta.groupby("ym", sort=True):
        yv = g[target_col].to_numpy()
        pb, pi = g["p_base"].to_numpy(), g["p_imp"].to_numpy()
        m_rows.append({
            "year_month": ym,
            "transactions": len(yv),
            "fraud_count": int(yv.sum()),
            "fraud_rate_pct": round(float(yv.mean() * 100), 4),
            "base_f1": round(float(f1_score(yv, (pb >= base_t).astype(np.int8), zero_division=0)), 4),
            "imp_f1": round(float(f1_score(yv, (pi >= imp_t).astype(np.int8), zero_division=0)), 4),
            "imp_precision": round(float(precision_score(yv, (pi >= imp_t).astype(np.int8), zero_division=0)), 4),
            "imp_recall": round(float(recall_score(yv, (pi >= imp_t).astype(np.int8), zero_division=0)), 4),
            "imp_pr_auc": round(float(average_precision_score(yv, pi)), 4),
            "imp_fp": int(((pi >= imp_t) & (yv == 0)).sum()),
            "imp_fn": int(((pi < imp_t) & (yv == 1)).sum()),
        })
    pd.DataFrame(m_rows).to_csv(out_dir / "phase_g_holdout_monthly_comparison.csv", index=False)

    c_rows = []
    for cat, g in h_meta.groupby("category"):
        yv = g[target_col].to_numpy()
        pb, pi = g["p_base"].to_numpy(), g["p_imp"].to_numpy()
        c_rows.append({
            "category": cat,
            "transactions": len(yv),
            "fraud_count": int(yv.sum()),
            "fraud_rate_pct": round(float(yv.mean() * 100), 4),
            "base_recall": round(float(recall_score(yv, (pb >= base_t).astype(np.int8), zero_division=0)), 4),
            "imp_recall": round(float(recall_score(yv, (pi >= imp_t).astype(np.int8), zero_division=0)), 4),
            "base_f1": round(float(f1_score(yv, (pb >= base_t).astype(np.int8), zero_division=0)), 4),
            "imp_f1": round(float(f1_score(yv, (pi >= imp_t).astype(np.int8), zero_division=0)), 4),
            "imp_pr_auc": round(float(average_precision_score(yv, pi)), 4),
            "imp_fp": int(((pi >= imp_t) & (yv == 0)).sum()),
            "imp_fn": int(((pi < imp_t) & (yv == 1)).sum()),
        })
    cdf = pd.DataFrame(c_rows).sort_values("fraud_count", ascending=False)
    cdf.to_csv(out_dir / "phase_g_holdout_category_comparison.csv", index=False)

    # Save improved metadata
    imp_meta = {
        "strategy": winner_key,
        "bundle_file": "improved_calibrated_bundle.joblib",
        "baseline_backup": "baseline_hist_gb_balanced.joblib",
        "decision_threshold": best_t_val,
        "f2_threshold_alternative": best_t_f2,
        "risk_tiers": {"low_max": 0.15, "medium_max": round(best_t_val, 2)},
        "calibrated": True,
        "holdout_baseline_metrics": m_base,
        "holdout_improved_metrics": m_imp,
        "validation_candidate_comparison": cal_rows,
        "holdout_first_observed_fraud_count": int(h_is_first.sum()),
        "holdout_subsequent_fraud_count": int(h_is_subseq.sum()),
    }
    with open(models_dir / "improved_model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(imp_meta, fh, indent=2)

    print("\nSaved models/improved_calibrated_bundle.joblib and models/improved_model_metadata.json")
    print("Original baseline remains preserved in models/baseline_hist_gb_balanced.joblib")


if __name__ == "__main__":
    main()
