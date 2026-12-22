"""Phase D: Complete 14-configuration ablation & first-in-burst shortcut sensitivity suite (Validation Only)."""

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
from sklearn.metrics import average_precision_score, f1_score, fbeta_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score

from src.config import load_config, resolve_path
from src.data_loader import load_preprocessed_arrays


def select_cols(all_features: list[str], names: set[str]) -> list[int]:
    return [i for i, f in enumerate(all_features) if f in names or f.replace("__was_missing", "") in names]


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    hcfg = cfg["models"]["hist_gradient_boosting"]
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "generalisation"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load first-ever fraud mask on validation (aligned 1-to-1 with val_preprocessed)
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        split_ts = pd.to_datetime(json.load(fh)["split_timestamp"])
    meta = pd.read_csv(
        resolve_path(cfg["paths"]["rolling_train"]),
        usecols=[cfg["project"]["time_col"], "cc_num", "is_fraud", "amt", "transaction_hour", "category"],
        dtype={"cc_num": "string"},
    )
    meta["ts"] = pd.to_datetime(meta[cfg["project"]["time_col"]])
    all_f = meta[meta["is_fraud"] == 1].sort_values(["cc_num", "ts"])
    first_ever_indices = set(all_f.groupby("cc_num").head(1).index)
    val_mask = (meta["ts"] >= split_ts).to_numpy()
    val_meta = meta.loc[val_mask].copy()
    val_first_ever = val_meta.index.isin(first_ever_indices)
    val_meta = val_meta.reset_index(drop=True)
    del meta, all_f
    gc.collect()

    print("Loading train & validation arrays (holdout NOT touched)...")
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
    assert len(y_val) == len(val_meta)
    is_legit = y_val == 0
    is_subseq = (y_val == 1) & (~val_first_ever)

    # Feature groups
    cat_cols = {f for f in feature_names if f.startswith("category__")}
    amt_cols = {"amt", "amt_log1p"}
    hour_cols = {"transaction_hour", "transaction_hour_sin", "transaction_hour_cos"}
    temporal = hour_cols | {"transaction_day", "transaction_month", "transaction_day_of_week", "is_weekend", "day_of_week_sin", "day_of_week_cos"}
    tx_base = amt_cols | {"city_pop"} | cat_cols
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
    geo = {"customer_to_merchant_distance_km", "distance_between_transactions_km", "geo_velocity_kmh", "geo_velocity_ambiguous"}
    rolling_prev5 = {
        "customer_prev5_count", "customer_prev5_amt_mean", "customer_prev5_amt_std",
        "customer_prev5_amt_max", "customer_prev5_amt_min",
        "customer_amt_vs_prev5_mean_ratio", "customer_amt_minus_prev5_mean",
        "merchant_prev5_count", "merchant_prev5_amt_mean", "merchant_prev5_amt_std",
        "merchant_prev5_amt_max", "merchant_prev5_amt_min",
        "merchant_amt_vs_prev5_mean_ratio", "merchant_amt_minus_prev5_mean",
    }

    configs = [
        ("01_amount_only", amt_cols),
        ("02_amount_plus_category", amt_cols | cat_cols),
        ("03_amount_category_hour", amt_cols | cat_cols | hour_cols),
        ("04_tx_without_amount", tx_base - amt_cols),
        ("05_tx_plus_temporal", tx_base | temporal),
        ("06_tx_plus_customer_hist", tx_base | customer_hist),
        ("07_tx_plus_merchant_hist", tx_base | merchant_hist),
        ("08_tx_plus_rolling_prev5", tx_base | rolling_prev5),
        ("09_tx_plus_geo", tx_base | geo),
        ("10_complete_feature_set", set(feature_names)),
        ("11_complete_no_rolling_prev5", set(feature_names) - rolling_prev5),
        ("12_complete_no_hour", set(feature_names) - hour_cols),
        ("13_complete_no_amount", set(feature_names) - amt_cols),
        ("14_complete_no_customer_hist", set(feature_names) - customer_hist),
    ]

    rows = []
    for name, cset in configs:
        idxs = select_cols(feature_names, cset)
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

        pr_auc = float(average_precision_score(y_val, probs))
        roc_auc = float(roc_auc_score(y_val, probs))

        # Best validation F1 threshold for fair comparison across feature subsets
        best_f1, best_t = 0.0, 0.5
        for t in np.linspace(0.50, 0.99, 50):
            f = float(f1_score(y_val, (probs >= t).astype(np.int8), zero_division=0))
            if f > best_f1:
                best_f1, best_t = f, float(t)
        pred_best = (probs >= best_t).astype(np.int8)

        # First-ever fraud PR-AUC & recall at best_t (vs all legit)
        y_fe = np.concatenate([y_val[val_first_ever], y_val[is_legit]])
        p_fe = np.concatenate([probs[val_first_ever], probs[is_legit]])
        fe_pr_auc = float(average_precision_score(y_fe, p_fe))
        fe_rec = float((probs[val_first_ever] >= best_t).mean())
        sub_rec = float((probs[is_subseq] >= best_t).mean())

        r = {
            "config": name,
            "n_features": len(idxs),
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "best_val_t": round(best_t, 2),
            "precision": round(float(precision_score(y_val, pred_best, zero_division=0)), 4),
            "recall": round(float(recall_score(y_val, pred_best, zero_division=0)), 4),
            "f1": round(best_f1, 4),
            "f2": round(float(fbeta_score(y_val, pred_best, beta=2.0, zero_division=0)), 4),
            "mcc": round(float(matthews_corrcoef(y_val, pred_best)), 4),
            "first_fraud_pr_auc": round(fe_pr_auc, 4),
            "first_fraud_recall": round(fe_rec, 4),
            "subseq_fraud_recall": round(sub_rec, 4),
            "fit_seconds": round(fit_s, 1),
        }
        rows.append(r)
        print(f"{name:30s} | f={len(idxs):2d} | PR-AUC={pr_auc:.4f} | 1st-PR={fe_pr_auc:.4f} | F1={best_f1:.4f} (t={best_t:.2f}) | {fit_s:.1f}s")
        del clf, probs
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase_d_14_ablation_results.csv", index=False)

    # Sensitivity slices on baseline hist_gb_balanced validation predictions
    p_base = np.load(resolve_path(cfg["paths"]["models_dir"]) / "val_probs" / "hist_gb_balanced_val_probs.npy")
    sens_rows = []
    # Daytime vs Overnight
    hrs = val_meta["transaction_hour"].to_numpy()
    for label, mask in [
        ("Overnight (22:00-03:59)", np.isin(hrs, [22, 23, 0, 1, 2, 3])),
        ("Daytime (04:00-21:59)", ~np.isin(hrs, [22, 23, 0, 1, 2, 3])),
    ]:
        y_s, p_s = y_val[mask], p_base[mask]
        pred = (p_s >= 0.93).astype(np.int8)
        sens_rows.append({
            "slice_group": "time_window",
            "slice": label,
            "n": int(len(y_s)),
            "fraud": int(y_s.sum()),
            "fraud_rate_pct": round(float(y_s.mean() * 100), 4),
            "pr_auc": round(float(average_precision_score(y_s, p_s)), 4),
            "precision_t093": round(float(precision_score(y_s, pred, zero_division=0)), 4),
            "recall_t093": round(float(recall_score(y_s, pred, zero_division=0)), 4),
            "f1_t093": round(float(f1_score(y_s, pred, zero_division=0)), 4),
        })

    # Amount quantile bands
    q_labels = ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]
    q_bins = pd.qcut(val_meta["amt"], q=4, labels=q_labels)
    for ql in q_labels:
        mask = (q_bins == ql).to_numpy()
        y_s, p_s = y_val[mask], p_base[mask]
        pred = (p_s >= 0.93).astype(np.int8)
        sens_rows.append({
            "slice_group": "amount_quartile",
            "slice": ql,
            "n": int(len(y_s)),
            "fraud": int(y_s.sum()),
            "fraud_rate_pct": round(float(y_s.mean() * 100), 4),
            "pr_auc": round(float(average_precision_score(y_s, p_s)), 4) if y_s.sum() > 0 else float("nan"),
            "precision_t093": round(float(precision_score(y_s, pred, zero_division=0)), 4),
            "recall_t093": round(float(recall_score(y_s, pred, zero_division=0)), 4),
            "f1_t093": round(float(f1_score(y_s, pred, zero_division=0)), 4),
        })

    sdf = pd.DataFrame(sens_rows)
    sdf.to_csv(out_dir / "phase_d_sensitivity_slices.csv", index=False)
    print("\n=== SENSITIVITY SLICES (Validation, t=0.93) ===")
    print(sdf.to_string(index=False))

    # Plot 14-config ablation: Overall PR-AUC vs First-Ever Fraud PR-AUC
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    y_pos = np.arange(len(df))
    h = 0.36
    ax.barh(y_pos - h / 2, df["pr_auc"], h, label="Overall Val PR-AUC", color="#2b6cb0")
    ax.barh(y_pos + h / 2, df["first_fraud_pr_auc"], h, label="First-Ever Fraud PR-AUC", color="#e53e3e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["config"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("PR-AUC (Validation)")
    ax.set_title("14-Configuration Ablation: Overall vs First-Ever Fraud Detection")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "gen_phase_d_14_ablation.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
