"""Section 7: Controlled feature-group ablation experiments on chronological validation partition ONLY."""

from __future__ import annotations

import gc
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.config import load_config, resolve_path
from src.data_loader import load_preprocessed_arrays


def select_columns(all_features: list[str], prefixes_or_names: set[str]) -> list[int]:
    """Return column indices matching exact feature names or prefixes (including __was_missing flags)."""
    selected = []
    for idx, f in enumerate(all_features):
        base = f.replace("__was_missing", "")
        if f in prefixes_or_names or base in prefixes_or_names:
            selected.append(idx)
    return selected


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    hcfg = cfg["models"]["hist_gradient_boosting"]
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "audit"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading train & validation partitions for controlled ablation study (holdout NOT touched)...")
    X_train, y_train, feature_names = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["train_preprocessed"]),
        target_col=cfg["project"]["target_col"],
        chunksize=50000,
    )
    X_val, y_val, _ = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["val_preprocessed"]),
        target_col=cfg["project"]["target_col"],
        chunksize=50000,
        feature_columns=feature_names,
    )

    # Define clean, non-overlapping feature groups
    cat_cols = {f for f in feature_names if f.startswith("category__")}
    tx_only = {"amt", "amt_log1p", "city_pop"} | cat_cols
    temporal = {
        "transaction_hour", "transaction_day", "transaction_month",
        "transaction_day_of_week", "is_weekend",
        "transaction_hour_sin", "transaction_hour_cos",
        "day_of_week_sin", "day_of_week_cos",
    }
    tx_amt_cat_hour = {"amt", "amt_log1p", "transaction_hour", "transaction_hour_sin", "transaction_hour_cos"} | cat_cols
    customer_hist = {
        "customer_prior_transaction_count", "customer_prior_total_value",
        "customer_prior_avg_amount", "customer_prior_std_amount",
        "customer_hours_since_last_activity",
        "customer_amount_deviation", "customer_amount_ratio",
    }
    merchant_hist = {
        "merchant_prior_transaction_count", "merchant_prior_total_value",
        "merchant_prior_avg_amount", "merchant_prior_std_amount",
        "merchant_hours_since_last_activity",
        "merchant_amount_deviation", "merchant_amount_ratio",
    }
    geo = {
        "customer_to_merchant_distance_km",
        "distance_between_transactions_km",
        "geo_velocity_kmh", "geo_velocity_ambiguous",
    }
    rolling_prev5 = {
        "customer_prev5_count", "customer_prev5_amt_mean", "customer_prev5_amt_std",
        "customer_prev5_amt_max", "customer_prev5_amt_min",
        "customer_amt_vs_prev5_mean_ratio", "customer_amt_minus_prev5_mean",
        "merchant_prev5_count", "merchant_prev5_amt_mean", "merchant_prev5_amt_std",
        "merchant_prev5_amt_max", "merchant_prev5_amt_min",
        "merchant_amt_vs_prev5_mean_ratio", "merchant_amt_minus_prev5_mean",
    }

    experiments = [
        ("1_transaction_only", tx_only),
        ("2_amt_category_hour_only", tx_amt_cat_hour),
        ("3_tx_plus_temporal", tx_only | temporal),
        ("4_tx_temp_plus_customer_hist", tx_only | temporal | customer_hist),
        ("5_tx_temp_plus_merchant_hist", tx_only | temporal | merchant_hist),
        ("6_tx_temp_plus_geo", tx_only | temporal | geo),
        ("7_tx_temp_plus_rolling_prev5", tx_only | temporal | rolling_prev5),
        ("8_all_except_rolling_prev5", set(feature_names) - rolling_prev5),
        ("9_complete_feature_set", set(feature_names)),
    ]

    results = []
    for exp_name, cols_set in experiments:
        idxs = select_columns(feature_names, cols_set)
        print(f"\nRunning ablation: {exp_name} ({len(idxs)} features)...")
        t0 = time.perf_counter()
        clf = HistGradientBoostingClassifier(
            max_iter=hcfg["max_iter"],
            learning_rate=hcfg["learning_rate"],
            max_leaf_nodes=hcfg["max_leaf_nodes"],
            max_depth=hcfg["max_depth"],
            min_samples_leaf=hcfg["min_samples_leaf"],
            l2_regularization=hcfg["l2_regularization"],
            class_weight=hcfg["class_weight"],
            early_stopping=hcfg["early_stopping"],
            validation_fraction=hcfg["validation_fraction"],
            n_iter_no_change=hcfg["n_iter_no_change"],
            random_state=seed,
        )
        clf.fit(X_train[:, idxs], y_train)
        fit_s = time.perf_counter() - t0
        probs = clf.predict_proba(X_val[:, idxs])[:, 1]
        pred_05 = (probs >= 0.50).astype(np.int8)
        pred_93 = (probs >= 0.93).astype(np.int8)
        pr_auc = float(average_precision_score(y_val, probs))
        roc_auc = float(roc_auc_score(y_val, probs))
        f1_05 = float(f1_score(y_val, pred_05, zero_division=0))
        f1_93 = float(f1_score(y_val, pred_93, zero_division=0))
        p_93 = float(precision_score(y_val, pred_93, zero_division=0))
        r_93 = float(recall_score(y_val, pred_93, zero_division=0))

        # Best F1 across coarse validation grid to compare fairly regardless of shift
        best_f1, best_t = 0.0, 0.5
        for t in np.linspace(0.5, 0.98, 49):
            f1_t = float(f1_score(y_val, (probs >= t).astype(np.int8), zero_division=0))
            if f1_t > best_f1:
                best_f1, best_t = f1_t, float(t)

        row = {
            "experiment": exp_name,
            "n_features": len(idxs),
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "best_val_f1": round(best_f1, 4),
            "best_val_threshold": round(best_t, 2),
            "f1_at_050": round(f1_05, 4),
            "f1_at_093": round(f1_93, 4),
            "precision_at_093": round(p_93, 4),
            "recall_at_093": round(r_93, 4),
            "fit_seconds": round(fit_s, 1),
        }
        results.append(row)
        print(
            f"  PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} | Best-F1={best_f1:.4f} (t={best_t:.2f}) | "
            f"fit={fit_s:.1f}s"
        )
        del clf, probs
        gc.collect()

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "ablation_results.csv", index=False)

    # Plot ablation PR-AUC & Best-F1
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_pos = np.arange(len(df))
    h = 0.36
    ax.barh(y_pos - h / 2, df["pr_auc"], h, label="Validation PR-AUC", color="#2b6cb0")
    ax.barh(y_pos + h / 2, df["best_val_f1"], h, label="Best Validation F1", color="#dd6b20")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["experiment"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.set_title("Feature-Group Ablation Study (hist_gb_balanced, Validation Only)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "audit_ablation_study.png", dpi=150)
    plt.close()

    print("\n=== ABLATION SUMMARY ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
