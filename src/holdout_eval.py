"""Step 2.20: Untouched final holdout evaluation & empirical prevalence-shift investigation."""

from __future__ import annotations

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import check_resources, load_config, resolve_path
from src.data_loader import load_preprocessed_arrays
from src.evaluate import compute_binary_metrics, plot_confusion_matrix, plot_pr_curves, plot_roc_curves


def investigate_prevalence_shift(cfg: dict) -> pd.DataFrame:
    """Compare monthly fraud prevalence & key transaction traits across train/val/holdout."""
    time_col = cfg["project"]["time_col"]
    target_col = cfg["project"]["target_col"]
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        split_ts = pd.to_datetime(json.load(fh)["split_timestamp"])

    monthly_rows = []
    for source_label, path_key in [("train_file", "rolling_train"), ("holdout_file", "rolling_test")]:
        path = resolve_path(cfg["paths"][path_key])
        agg = {}
        for ch in pd.read_csv(path, usecols=[time_col, target_col, "amt", "category"], chunksize=100000):
            ts = pd.to_datetime(ch[time_col])
            ym = ts.dt.strftime("%Y-%m")
            if source_label == "train_file":
                part = np.where(ts < split_ts, "train", "validation")
            else:
                part = np.full(len(ch), "holdout")
            tmp = pd.DataFrame({"ym": ym, "partition": part, "is_fraud": ch[target_col], "amt": ch["amt"]})
            g = tmp.groupby(["partition", "ym"]).agg(
                rows=("is_fraud", "size"),
                fraud=("is_fraud", "sum"),
                amt_sum=("amt", "sum"),
            )
            for idx, r in g.iterrows():
                if idx not in agg:
                    agg[idx] = [0, 0, 0.0]
                agg[idx][0] += int(r["rows"])
                agg[idx][1] += int(r["fraud"])
                agg[idx][2] += float(r["amt_sum"])

        for (part, ym), (rows, fraud, amt_sum) in sorted(agg.items()):
            monthly_rows.append(
                {
                    "partition": part,
                    "year_month": ym,
                    "transactions": rows,
                    "fraud_transactions": fraud,
                    "fraud_rate_pct": fraud / rows * 100,
                    "avg_amount": amt_sum / rows,
                }
            )

    df = pd.DataFrame(monthly_rows).sort_values(["year_month", "partition"]).reset_index(drop=True)
    return df


def main() -> None:
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])

    with open(models_dir / "model_metadata.json", "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    model_name = metadata["selected_model"]
    threshold = float(metadata["decision_threshold"])
    if threshold is None:
        raise ValueError("Decision threshold has not been set. Run threshold_analysis.py first.")

    bundle = joblib.load(models_dir / "final_model.joblib")
    model = bundle["model"]
    clip_abs = bundle["clip_abs"]
    feature_names = bundle["feature_names"]

    check_resources("before holdout load", cfg["resources"]["disk_safety_reserve_gb"])
    print(f"Loading untouched holdout partition for final evaluation of {model_name} (t={threshold:.4f})...")
    X_hold, y_hold, _ = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["holdout_preprocessed"]),
        target_col=cfg["project"]["target_col"],
        chunksize=50000,
        feature_columns=feature_names,
    )
    if clip_abs is not None:
        X_hold = np.clip(X_hold, -clip_abs, clip_abs)

    t0 = time.perf_counter()
    hold_probs = model.predict_proba(X_hold)[:, 1].astype(np.float64)
    pred_seconds = time.perf_counter() - t0

    hold_metrics_opt = compute_binary_metrics(y_hold, hold_probs, threshold=threshold, model_name=f"{model_name} (holdout, t={threshold:.2f})")
    hold_metrics_050 = compute_binary_metrics(y_hold, hold_probs, threshold=0.50, model_name=f"{model_name} (holdout, t=0.50)")
    val_metrics_opt = metadata["validation_metrics_at_optimal_threshold"]

    # Holdout plots
    plot_pr_curves(
        y_hold,
        {f"{model_name} (Holdout)": hold_probs},
        figures_dir / "holdout_pr_curve.png",
        title=f"Precision-Recall Curve — Untouched Holdout ({model_name})",
    )
    plot_roc_curves(
        y_hold,
        {f"{model_name} (Holdout)": hold_probs},
        figures_dir / "holdout_roc_curve.png",
        title=f"ROC Curve — Untouched Holdout ({model_name})",
    )
    plot_confusion_matrix(
        y_hold,
        (hold_probs >= threshold).astype(np.int8),
        figures_dir / "holdout_cm_optimal.png",
        title=f"Confusion Matrix: {model_name} (Holdout, t={threshold:.2f})",
    )

    # Validation vs Holdout bar comparison
    metrics_compare = ["pr_auc", "roc_auc", "precision", "recall", "f1", "f2", "mcc"]
    val_vals = [float(val_metrics_opt.get(m, metadata["validation_metrics_at_050"].get(m, 0.0))) for m in metrics_compare]
    hold_vals = [float(hold_metrics_opt[m]) for m in metrics_compare]
    x = np.arange(len(metrics_compare))
    w = 0.36
    plt.figure(figsize=(9.5, 5.2))
    plt.bar(x - w / 2, val_vals, w, label="Validation", color="#3182ce")
    plt.bar(x + w / 2, hold_vals, w, label="Untouched Holdout", color="#dd6b20")
    plt.xticks(x, metrics_compare)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title(f"Validation vs Untouched Holdout — {model_name} (t={threshold:.2f})")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "val_vs_holdout_comparison.png", dpi=150)
    plt.close()

    # Investigate prevalence shift
    print("Investigating monthly temporal prevalence shift across train, validation, and holdout...")
    monthly_df = investigate_prevalence_shift(cfg)
    monthly_df.to_csv(reports_dir / "step_2_20_prevalence_shift_monthly.csv", index=False)

    plt.figure(figsize=(11, 4.8))
    colors = {"train": "#2b6cb0", "validation": "#38a169", "holdout": "#dd6b20"}
    for part, grp in monthly_df.groupby("partition", sort=False):
        plt.plot(grp["year_month"], grp["fraud_rate_pct"], marker="o", label=part.capitalize(), color=colors.get(part, "gray"), lw=2)
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.ylabel("Fraud Rate (%)")
    plt.title("Monthly Fraud Prevalence Across Chronological Partitions")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "monthly_fraud_prevalence_shift.png", dpi=150)
    plt.close()

    # Also summarize risk tier distribution on holdout
    low_max = metadata["risk_tiers"]["low_max"]
    med_max = metadata["risk_tiers"]["medium_max"]
    tier_low = int((hold_probs < low_max).sum())
    tier_med = int(((hold_probs >= low_max) & (hold_probs < med_max)).sum())
    tier_high = int((hold_probs >= med_max).sum())
    tier_fraud_capture = {
        "low": {"count": tier_low, "fraud_actual": int(y_hold[hold_probs < low_max].sum())},
        "medium": {"count": tier_med, "fraud_actual": int(y_hold[(hold_probs >= low_max) & (hold_probs < med_max)].sum())},
        "high": {"count": tier_high, "fraud_actual": int(y_hold[hold_probs >= med_max].sum())},
    }

    holdout_summary = {
        "model": model_name,
        "selected_threshold": threshold,
        "holdout_rows": int(len(y_hold)),
        "holdout_fraud": int(y_hold.sum()),
        "holdout_fraud_pct": float(y_hold.mean() * 100),
        "holdout_pred_seconds": round(pred_seconds, 2),
        "holdout_metrics_at_optimal_threshold": hold_metrics_opt,
        "holdout_metrics_at_050": hold_metrics_050,
        "validation_metrics_at_optimal_threshold": val_metrics_opt,
        "holdout_risk_tier_distribution": tier_fraud_capture,
    }
    with open(reports_dir / "step_2_20_holdout_evaluation.json", "w", encoding="utf-8") as fh:
        json.dump(holdout_summary, fh, indent=2)

    # Update metadata with final holdout metrics (read-only record — never tuned on!)
    metadata["holdout_metrics_at_optimal_threshold"] = hold_metrics_opt
    metadata["holdout_risk_tier_distribution"] = tier_fraud_capture
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print("\n=== UNTOUCHED HOLDOUT EVALUATION ===")
    print(json.dumps(hold_metrics_opt, indent=2))
    print("\nRisk Tier Distribution on Holdout:", json.dumps(tier_fraud_capture, indent=2))
    print("\nMonthly Prevalence Summary:")
    print(monthly_df.groupby("partition")[["transactions", "fraud_transactions"]].sum())
    print(monthly_df.to_string(index=False))


if __name__ == "__main__":
    main()
