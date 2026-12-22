"""Step 2.19: Model explainability, permutation importance, and local analyst signal reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import load_config, resolve_path
from src.data_loader import load_preprocessed_arrays


def map_feature_to_business_label(feature: str, category_mapping: dict[str, str]) -> str:
    """Translate encoded feature name into human-readable analyst label."""
    inv_cat = {v: k for k, v in category_mapping.items()}
    if feature in inv_cat:
        return f"Category: {inv_cat[feature]}"
    if feature == "category__missing":
        return "Category: Missing"
    if feature == "category__unknown":
        return "Category: Unknown"
    if feature.endswith("__was_missing"):
        base = feature.replace("__was_missing", "").replace("_", " ").title()
        return f"Missing Flag: {base}"
    custom_labels = {
        "amt": "Transaction Amount ($)",
        "amt_log1p": "Log Transaction Amount",
        "city_pop": "Cardholder City Population",
        "transaction_hour": "Hour of Day (0-23)",
        "transaction_day": "Day of Month",
        "transaction_month": "Month of Year",
        "transaction_day_of_week": "Day of Week",
        "is_weekend": "Weekend Transaction Flag",
        "transaction_hour_sin": "Hour of Day (sin cyclical)",
        "transaction_hour_cos": "Hour of Day (cos cyclical)",
        "day_of_week_sin": "Day of Week (sin cyclical)",
        "day_of_week_cos": "Day of Week (cos cyclical)",
        "customer_to_merchant_distance_km": "Customer-to-Merchant Distance (km)",
        "customer_prior_transaction_count": "Customer Prior Tx Count",
        "customer_prior_total_value": "Customer Prior Total Spend ($)",
        "customer_prior_avg_amount": "Customer Historical Avg Amount ($)",
        "customer_prior_std_amount": "Customer Historical Spend Std ($)",
        "customer_hours_since_last_activity": "Hours Since Customer's Last Tx",
        "merchant_prior_transaction_count": "Merchant Prior Tx Count",
        "merchant_prior_total_value": "Merchant Prior Total Volume ($)",
        "merchant_prior_avg_amount": "Merchant Historical Avg Amount ($)",
        "merchant_prior_std_amount": "Merchant Historical Spend Std ($)",
        "merchant_hours_since_last_activity": "Hours Since Merchant's Last Tx",
        "distance_between_transactions_km": "Distance Between Successive Merchants (km)",
        "geo_velocity_kmh": "Implied Merchant-to-Merchant Velocity (km/h)",
        "geo_velocity_ambiguous": "Ambiguous Geo-Velocity Flag",
        "customer_amount_deviation": "Amount Minus Customer Avg ($)",
        "customer_amount_ratio": "Amount / Customer Avg Ratio",
        "merchant_amount_deviation": "Amount Minus Merchant Avg ($)",
        "merchant_amount_ratio": "Amount / Merchant Avg Ratio",
        "customer_prev5_count": "Customer Prev-5 Available Count",
        "customer_prev5_amt_mean": "Customer Prev-5 Mean Amount ($)",
        "customer_prev5_amt_std": "Customer Prev-5 Std Amount ($)",
        "customer_prev5_amt_max": "Customer Prev-5 Max Amount ($)",
        "customer_prev5_amt_min": "Customer Prev-5 Min Amount ($)",
        "customer_amt_vs_prev5_mean_ratio": "Amount / Customer Prev-5 Mean Ratio",
        "customer_amt_minus_prev5_mean": "Amount Minus Customer Prev-5 Mean ($)",
        "merchant_prev5_count": "Merchant Prev-5 Available Count",
        "merchant_prev5_amt_mean": "Merchant Prev-5 Mean Amount ($)",
        "merchant_prev5_amt_std": "Merchant Prev-5 Std Amount ($)",
        "merchant_prev5_amt_max": "Merchant Prev-5 Max Amount ($)",
        "merchant_prev5_amt_min": "Merchant Prev-5 Min Amount ($)",
        "merchant_amt_vs_prev5_mean_ratio": "Amount / Merchant Prev-5 Mean Ratio",
        "merchant_amt_minus_prev5_mean": "Amount Minus Merchant Prev-5 Mean ($)",
    }
    return custom_labels.get(feature, feature.replace("_", " ").title())


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])

    with open(models_dir / "model_metadata.json", "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        schema = json.load(fh)

    bundle = joblib.load(models_dir / "final_model.joblib")
    model = bundle["model"]
    clip_abs = bundle["clip_abs"]
    feature_names: list[str] = list(bundle["feature_names"])
    category_mapping: dict[str, str] = schema["category_mapping"]

    print(f"Loading validation partition for explainability ({metadata['selected_model']})...")
    X_val, y_val, _ = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["val_preprocessed"]),
        target_col=cfg["project"]["target_col"],
        chunksize=50000,
        feature_columns=feature_names,
    )
    if clip_abs is not None:
        X_val = np.clip(X_val, -clip_abs, clip_abs)

    # Stratified validation sample for fast, reliable permutation importance:
    # keep ALL 1,538 fraud rows + 25,000 legitimate rows (~26.5k total)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_val == 1)
    neg_idx = np.flatnonzero(y_val == 0)
    sampled_neg = rng.choice(neg_idx, size=min(25_000, len(neg_idx)), replace=False)
    sample_idx = np.concatenate([pos_idx, sampled_neg])
    rng.shuffle(sample_idx)
    X_sample = X_val[sample_idx]
    y_sample = y_val[sample_idx]

    print(f"Computing permutation importance (PR-AUC) on {len(sample_idx):,} validation rows (n_repeats=5)...")
    perm = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=2,
    )

    perm_df = pd.DataFrame(
        {
            "feature": feature_names,
            "business_label": [map_feature_to_business_label(f, category_mapping) for f in feature_names],
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    perm_df.to_csv(reports_dir / "step_2_19_permutation_importance.csv", index=False)

    # Save top-20 permutation importance plot
    top20 = perm_df.head(20).iloc[::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(top20["business_label"], top20["importance_mean"], xerr=top20["importance_std"], color="#2b6cb0", alpha=0.88)
    plt.axvline(0, color="gray", lw=1)
    plt.xlabel("Mean Decrease in PR-AUC (Permutation Importance)")
    plt.title(f"Top 20 Most Influential Fraud Signals — {metadata['selected_model']}")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "val_permutation_importance_top20.png", dpi=150)
    plt.close()

    # Also save built-in feature_importances_ or coef_ for tree/linear interpretability reference
    rf_bundle = joblib.load(models_dir / "random_forest_balanced.joblib")
    rf_model = rf_bundle["model"]
    if hasattr(rf_model, "feature_importances_"):
        rf_imp_df = pd.DataFrame(
            {
                "feature": feature_names,
                "business_label": [map_feature_to_business_label(f, category_mapping) for f in feature_names],
                "rf_gini_importance": rf_model.feature_importances_,
            }
        ).sort_values("rf_gini_importance", ascending=False).reset_index(drop=True)
        rf_imp_df.to_csv(reports_dir / "step_2_19_rf_feature_importance.csv", index=False)

    # Local explanation examples on validation (high-prob TP, borderline, FP, FN)
    val_probs = np.load(models_dir / "val_probs" / f"{metadata['selected_model']}_val_probs.npy")
    threshold = float(metadata["decision_threshold"])
    # Deviation-based signal attribution against validation median (=0 on RobustScaled space)
    top_features = perm_df.head(12)["feature"].tolist()
    top_indices = [feature_names.index(f) for f in top_features]
    top_weights = np.maximum(perm_df.head(12)["importance_mean"].to_numpy(), 0.0)

    def summarize_case(idx: int, case_type: str) -> dict[str, Any]:
        z_vals = X_val[idx, top_indices]
        signals = []
        for f_name, f_idx, z, w in zip(top_features, top_indices, z_vals, top_weights):
            signals.append(
                {
                    "feature": f_name,
                    "business_label": map_feature_to_business_label(f_name, category_mapping),
                    "scaled_value": round(float(z), 3),
                    "perm_weight": round(float(w), 4),
                    "abs_impact_proxy": round(float(abs(z) * w), 4),
                }
            )
        signals = sorted(signals, key=lambda s: s["abs_impact_proxy"], reverse=True)[:5]
        return {
            "case_type": case_type,
            "val_row_index": int(idx),
            "actual_label": int(y_val[idx]),
            "fraud_probability": round(float(val_probs[idx]), 4),
            "predicted_label": int(val_probs[idx] >= threshold),
            "top_contributing_signals": signals,
        }

    tp_idx = np.flatnonzero((y_val == 1) & (val_probs >= threshold))
    fp_idx = np.flatnonzero((y_val == 0) & (val_probs >= threshold))
    fn_idx = np.flatnonzero((y_val == 1) & (val_probs < threshold))
    tn_idx = np.flatnonzero((y_val == 0) & (val_probs < threshold))

    examples = []
    if len(tp_idx) > 0:
        examples.append(summarize_case(int(tp_idx[np.argmax(val_probs[tp_idx])]), "True Positive (Highest-risk Fraud)"))
    if len(fp_idx) > 0:
        examples.append(summarize_case(int(fp_idx[np.argmax(val_probs[fp_idx])]), "False Positive (Flagged Legit)"))
    if len(fn_idx) > 0:
        examples.append(summarize_case(int(fn_idx[np.argmin(val_probs[fn_idx])]), "False Negative (Missed Fraud)"))
    if len(tn_idx) > 0:
        examples.append(summarize_case(int(tn_idx[np.argmin(val_probs[tn_idx])]), "True Negative (Typical Legit)"))

    with open(reports_dir / "step_2_19_local_explanation_examples.json", "w", encoding="utf-8") as fh:
        json.dump(examples, fh, indent=2)

    # Write analyst-oriented explainability report
    lines = [
        "# Step 2.19 — Model Explainability & Feature Importance Report",
        "",
        f"**Selected Model:** `{metadata['selected_model']}`  ",
        f"**Decision Threshold:** `{threshold:.4f}`  ",
        f"**Method:** Permutation importance (PR-AUC scoring, 5 repeats) on {len(sample_idx):,} stratified validation transactions (all {len(pos_idx):,} fraud + {len(sampled_neg):,} legitimate).  ",
        "",
        "> **Important caveat:** Feature importance measures *predictive contribution* within this model — **not causality**. High correlation among amount/deviation/prev5 features means importance can split across correlated signals.",
        "",
        "## Top 15 Most Influential Signals",
        "",
        "| Rank | Feature | Business Meaning | Mean PR-AUC Drop | Std |",
        "|---:|---|---|---:|---:|",
    ]
    for i, row in perm_df.head(15).iterrows():
        lines.append(
            f"| {i+1} | `{row['feature']}` | {row['business_label']} | {row['importance_mean']:.5f} | {row['importance_std']:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Local Explanation Case Studies",
            "",
            "Each case highlights the top 5 high-importance signals with the largest scaled deviation from the typical training median (proxy for analyst triage — exact TreeSHAP values can be added if `shap` is installed later).",
            "",
        ]
    )
    for ex in examples:
        lines.append(f"### {ex['case_type']}")
        lines.append(f"- **Probability:** `{ex['fraud_probability']:.4f}` | **Predicted:** `{ex['predicted_label']}` | **Actual:** `{ex['actual_label']}`")
        for s in ex["top_contributing_signals"]:
            lines.append(f"  - {s['business_label']} (`{s['feature']}`): scaled = `{s['scaled_value']:+.2f}` (importance weight `{s['perm_weight']:.4f}`)")
        lines.append("")

    (reports_dir / "step_2_19_explainability_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== TOP 15 PERMUTATION IMPORTANCE FEATURES ===")
    print(perm_df.head(15)[["feature", "business_label", "importance_mean", "importance_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
