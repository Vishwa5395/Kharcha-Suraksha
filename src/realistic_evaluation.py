"""Establish realistic, balanced-accuracy-centered fraud detection evaluation across all protocols."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import load_config, resolve_path
from src.data_loader import load_preprocessed_arrays


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def full_metrics(label: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float, note: str = "") -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    bal_acc = float(0.5 * (rec + spec)) if not np.isnan(spec) else float("nan")
    ord_acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred)) if (len(np.unique(y_pred)) > 1 and len(np.unique(y_true)) > 1) else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if (0 < y_true.sum() < len(y_true)) else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob)) if (0 < y_true.sum() < len(y_true)) else float("nan")

    return {
        "evaluation": label,
        "threshold": round(float(threshold), 4),
        "n_rows": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
        "fraud_rate_pct": round(float(y_true.mean() * 100), 4),
        "ordinary_accuracy": round(ord_acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 6),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "mcc": round(mcc, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "note": note,
    }


def reconstruct_disjoint_metrics(row: pd.Series) -> dict[str, Any]:
    """Reconstruct exact integer confusion matrix & balanced accuracy from saved Phase C CSV."""
    n = int(row["eval_rows"])
    pos = int(row["eval_fraud"])
    neg = n - pos
    rec = float(row["recall_t093"])
    prec = float(row["precision_t093"])
    tp = int(round(rec * pos))
    fn = pos - tp
    pred_pos = int(round(tp / prec)) if prec > 0 else tp
    fp = max(0, pred_pos - tp)
    tn = max(0, neg - fp)
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    rec_exact = tp / pos if pos > 0 else float("nan")
    bal_acc = 0.5 * (rec_exact + spec)
    ord_acc = (tp + tn) / n
    f1 = 2 * prec * rec_exact / (prec + rec_exact) if (prec + rec_exact) > 0 else 0.0
    f2 = 5 * prec * rec_exact / (4 * prec + rec_exact) if (4 * prec + rec_exact) > 0 else 0.0
    denom = float(np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "evaluation": f"Entity-Disjoint: {row['protocol']}",
        "threshold": 0.93,
        "n_rows": n,
        "n_fraud": pos,
        "fraud_rate_pct": round(float(row["eval_fraud_pct"]), 4),
        "ordinary_accuracy": round(ord_acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "precision": round(prec, 4),
        "recall": round(rec_exact, 4),
        "specificity": round(spec, 6),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "pr_auc": round(float(row["pr_auc"]), 4),
        "roc_auc": round(float(row["roc_auc"]), 4),
        "mcc": round(mcc, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "note": f"cust_overlap={row['customer_overlap_pct']}%, merch_overlap={row['merchant_overlap_pct']}% (reconstructed from Phase C)",
    }


def main() -> None:
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    rdir = resolve_path(cfg["paths"]["reports_dir"])
    gdir = rdir / "generalisation"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    gdir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load saved untouched holdout data ONCE
    bundle = joblib.load(models_dir / "improved_calibrated_bundle.joblib")
    feature_names = bundle["feature_names"]
    imp_t = float(bundle["decision_threshold"])  # 0.31
    base_t = 0.93

    dummy_bundle = joblib.load(models_dir / "dummy_most_frequent.joblib")
    lr_bundle = joblib.load(models_dir / "logistic_regression_undersampled_1to10.joblib")

    print("Loading untouched holdout preprocessed partition once...")
    X_hold, y_hold, _ = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["holdout_preprocessed"]),
        target_col=cfg["project"]["target_col"],
        chunksize=50000,
        feature_columns=feature_names,
    )

    # Score all 4 models on untouched holdout (never tuning!)
    p_dummy = dummy_bundle["model"].predict_proba(X_hold)[:, 1]
    clip_lr = lr_bundle["clip_abs"]
    p_lr = lr_bundle["model"].predict_proba(np.clip(X_hold, -clip_lr, clip_lr))[:, 1]
    p_bal = bundle["model_balanced"].predict_proba(X_hold)[:, 1]
    p_bal_platt = bundle["platt_bal"].predict_proba(safe_logit(p_bal))[:, 1]
    p_unw = bundle["model_unweighted"].predict_proba(X_hold)[:, 1]
    p_early = bundle["model_early"].predict_proba(X_hold[:, bundle["early_feature_indices"]])[:, 1]
    p_imp = 0.40 * p_bal_platt + 0.40 * p_unw + 0.20 * p_early
    del X_hold
    gc.collect()

    # Load holdout metadata for cohorts (first-observed fraud, subsequent burst, cold-start)
    h_meta = pd.read_csv(
        resolve_path(cfg["paths"]["rolling_test"]),
        usecols=[cfg["project"]["time_col"], "cc_num", "is_fraud", "customer_prior_transaction_count"],
        dtype={"cc_num": "string"},
    )
    h_meta["ts"] = pd.to_datetime(h_meta[cfg["project"]["time_col"]])
    assert len(h_meta) == len(y_hold)

    hf = h_meta[h_meta["is_fraud"] == 1].sort_values(["cc_num", "ts"])
    h_first_idx = set(hf.groupby("cc_num").head(1).index)
    is_first = h_meta.index.isin(h_first_idx)
    is_subseq = (y_hold == 1) & (~is_first)
    is_legit = y_hold == 0
    is_cold = h_meta["customer_prior_transaction_count"].to_numpy() < 5

    rows = [
        # 1. Full untouched holdout (natural 0.3860% prevalence)
        full_metrics("Holdout: dummy_most_frequent", y_hold, p_dummy, 0.50, "Natural prevalence (0.3860%)"),
        full_metrics("Holdout: logistic_regression_1to10", y_hold, p_lr, 0.50, "Simpler linear baseline (natural prev.)"),
        full_metrics("Holdout: hist_gb_balanced (raw)", y_hold, p_bal, base_t, "Original baseline (t=0.93, natural prev.)"),
        full_metrics("Holdout: blend_with_early_detection", y_hold, p_imp, imp_t, "Improved calibrated (t=0.31, natural prev.)"),
        # 2. First-observed fraud vs ALL legit (holdout)
        full_metrics(
            "Holdout 1st Fraud vs Legit: hist_gb_balanced",
            np.concatenate([y_hold[is_first], y_hold[is_legit]]),
            np.concatenate([p_bal[is_first], p_bal[is_legit]]),
            base_t,
            f"{int(is_first.sum())} unique compromised cards",
        ),
        full_metrics(
            "Holdout 1st Fraud vs Legit: blend_with_early",
            np.concatenate([y_hold[is_first], y_hold[is_legit]]),
            np.concatenate([p_imp[is_first], p_imp[is_legit]]),
            imp_t,
            f"{int(is_first.sum())} unique compromised cards",
        ),
        # 3. Subsequent burst fraud vs ALL legit (holdout)
        full_metrics(
            "Holdout Burst Fraud vs Legit: hist_gb_balanced",
            np.concatenate([y_hold[is_subseq], y_hold[is_legit]]),
            np.concatenate([p_bal[is_subseq], p_bal[is_legit]]),
            base_t,
            "Burst continuation rows",
        ),
        full_metrics(
            "Holdout Burst Fraud vs Legit: blend_with_early",
            np.concatenate([y_hold[is_subseq], y_hold[is_legit]]),
            np.concatenate([p_imp[is_subseq], p_imp[is_legit]]),
            imp_t,
            "Burst continuation rows",
        ),
        # 4. Cold-start slice on holdout (prior_count < 5)
        full_metrics(
            "Holdout Cold-Start (prior<5): early_detection",
            y_hold[is_cold],
            p_early[is_cold],
            imp_t,
            "Routed to early_detection_no_prev5 (check fraud rate!)",
        ),
    ]

    # 5. Balanced 1:1 Diagnostic Sample (clearly labelled DIAGNOSTIC ONLY — NOT natural prevalence!)
    rng = np.random.default_rng(42)
    pos_idx = np.flatnonzero(is_first | is_subseq)
    neg_idx = rng.choice(np.flatnonzero(is_legit), size=len(pos_idx), replace=False)
    bal_idx = np.concatenate([pos_idx, neg_idx])
    rows.append(
        full_metrics(
            "Diagnostic 1:1 Sample: hist_gb_balanced",
            y_hold[bal_idx],
            p_bal[bal_idx],
            base_t,
            "BALANCED 50/50 SAMPLE (DIAGNOSTIC ONLY, NOT NATURAL HOLDOUT)",
        )
    )
    rows.append(
        full_metrics(
            "Diagnostic 1:1 Sample: blend_with_early",
            y_hold[bal_idx],
            p_imp[bal_idx],
            imp_t,
            "BALANCED 50/50 SAMPLE (DIAGNOSTIC ONLY, NOT NATURAL HOLDOUT)",
        )
    )

    # 6. Reconstruct exact balanced accuracy & specificity for Phase C entity-disjoint protocols
    phase_c_df = pd.read_csv(gdir / "phase_c_entity_disjoint_comparison.csv")
    for _, crow in phase_c_df.iterrows():
        if crow["protocol"] == "existing_chronological_val":
            continue
        rows.append(reconstruct_disjoint_metrics(crow))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(gdir / "realistic_performance_all_protocols.csv", index=False)

    # Save concise summary CSV for cold-start cohort check
    cold_summary = {
        "holdout_cold_start_rows": int(is_cold.sum()),
        "holdout_cold_start_fraud": int(y_hold[is_cold].sum()),
        "holdout_cold_start_legit": int((y_hold[is_cold] == 0).sum()),
        "holdout_cold_start_unique_cards": int(h_meta.loc[is_cold, "cc_num"].nunique()),
        "holdout_first_observed_fraud": int(is_first.sum()),
        "holdout_subsequent_fraud": int(is_subseq.sum()),
    }
    (gdir / "realistic_holdout_cohort_counts.json").write_text(json.dumps(cold_summary, indent=2), encoding="utf-8")

    # Plot: Ordinary Accuracy vs Balanced Accuracy vs PR-AUC vs F1 across protocols
    plot_items = [
        ("Dummy\n(Holdout)", res_df.iloc[0]),
        ("LogReg 1:10\n(Holdout)", res_df.iloc[1]),
        ("Baseline GB\n(Holdout)", res_df.iloc[2]),
        ("Improved Blend\n(Holdout)", res_df.iloc[3]),
        ("1st-Fraud\n(Improved)", res_df.iloc[5]),
        ("Cust-Disjoint\n(0% Cards)", res_df[res_df["evaluation"] == "Entity-Disjoint: customer_disjoint"].iloc[0]),
        ("Merch-Disjoint\n(0% Merch)", res_df[res_df["evaluation"] == "Entity-Disjoint: merchant_disjoint"].iloc[0]),
        ("Both-Disjoint\n(0% / 0%)", res_df[res_df["evaluation"] == "Entity-Disjoint: both_disjoint"].iloc[0]),
    ]
    labels = [x[0] for x in plot_items]
    ord_a = [x[1]["ordinary_accuracy"] for x in plot_items]
    bal_a = [x[1]["balanced_accuracy"] for x in plot_items]
    pr_a = [x[1]["pr_auc"] for x in plot_items]
    f1_a = [x[1]["f1"] for x in plot_items]

    x = np.arange(len(labels))
    w = 0.20
    plt.figure(figsize=(12.5, 5.4))
    plt.bar(x - 1.5 * w, ord_a, w, label="Ordinary Accuracy (misleading under imbalance!)", color="#a0aec0")
    plt.bar(x - 0.5 * w, bal_a, w, label="Balanced Accuracy = (Recall + Specificity)/2", color="#2b6cb0")
    plt.bar(x + 0.5 * w, pr_a, w, label="PR-AUC", color="#38a169")
    plt.bar(x + 1.5 * w, f1_a, w, label="F1-Score", color="#dd6b20")
    plt.xticks(x, labels, fontsize=8.5)
    plt.ylim(0, 1.08)
    plt.ylabel("Score")
    plt.title("Why Ordinary Accuracy Misleads vs Realistic Fraud Metrics Across Protocols")
    plt.legend(loc="lower left", fontsize=8.5)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "realistic_acc_vs_balanced_acc.png", dpi=150)
    plt.close()

    print("\n=== COLD-START HOLDOUT COHORT ===")
    print(json.dumps(cold_summary, indent=2))
    print("\n=== REALISTIC EVALUATION ACROSS ALL PROTOCOLS ===")
    show_cols = ["evaluation", "threshold", "fraud_rate_pct", "ordinary_accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "f2", "pr_auc", "mcc"]
    print(res_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
