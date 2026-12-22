"""Comprehensive reliability audit: Train/Val/Holdout, leakage checks, temporal & category breakdown, separability, calibration."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import load_config, resolve_path
from src.data_loader import load_preprocessed_arrays
from src.evaluate import compute_binary_metrics


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, pd.DataFrame]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({"bin": f"[{lo:.1f}, {hi:.1f}{']' if i==n_bins-1 else ')'}", "count": 0, "mean_pred": np.nan, "actual_rate": np.nan, "abs_gap": np.nan})
            continue
        mp = float(y_prob[mask].mean())
        ar = float(y_true[mask].mean())
        gap = abs(mp - ar)
        ece += (cnt / n) * gap
        rows.append({"bin": f"[{lo:.1f}, {hi:.1f}{']' if i==n_bins-1 else ')'}", "count": cnt, "mean_pred": mp, "actual_rate": ar, "abs_gap": gap})
    return float(ece), pd.DataFrame(rows)


def section3_partition_comparison(cfg: dict, model: Any, feature_names: list[str], threshold: float, out_dir: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    print("\n=== [Section 3] Train vs Validation vs Holdout Comparison ===")
    target_col = cfg["project"]["target_col"]
    rows = []
    saved_probs = {}
    for split, key in [
        ("train", "train_preprocessed"),
        ("validation", "val_preprocessed"),
        ("holdout", "holdout_preprocessed"),
    ]:
        t0 = time.perf_counter()
        X, y, _ = load_preprocessed_arrays(resolve_path(cfg["paths"][key]), target_col=target_col, chunksize=50000, feature_columns=feature_names)
        probs = model.predict_proba(X)[:, 1].astype(np.float32)
        dt = time.perf_counter() - t0
        del X
        gc.collect()
        print(f"Scored {split}: n={len(y):,}, fraud={int(y.sum()):,} in {dt:.1f}s")
        for thr in (0.50, threshold):
            m = compute_binary_metrics(y, probs, threshold=thr, model_name=f"hist_gb_balanced")
            m["partition"] = split
            rows.append(m)
        saved_probs[f"{split}_y"] = y
        saved_probs[f"{split}_p"] = probs

    df = pd.DataFrame(rows)
    cols = ["partition", "threshold", "pr_auc", "roc_auc", "precision", "recall", "f1", "f2", "mcc", "accuracy", "fpr", "fnr", "tp", "fp", "tn", "fn"]
    df = df[cols].sort_values(["threshold", "partition"]).reset_index(drop=True)
    df.to_csv(out_dir / "partition_comparison.csv", index=False)
    print(df.to_string(index=False))
    return df, saved_probs


def section4_leakage_checks(cfg: dict, out_dir: Path) -> dict[str, Any]:
    print("\n=== [Section 4] Empirical Target & Data Leakage Checks ===")
    time_col = cfg["project"]["time_col"]
    target_col = cfg["project"]["target_col"]
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        schema = json.load(fh)
    split_ts = pd.to_datetime(schema["split_timestamp"])

    train_path = resolve_path(cfg["paths"]["rolling_train"])
    test_path = resolve_path(cfg["paths"]["rolling_test"])

    # 1. Exact duplicate trans_num, duplicate feature tuples, boundary check, timestamp monotonicity, negative elapsed
    train_trans_nums = set()
    test_trans_nums = set()
    train_dup_trans = 0
    test_dup_trans = 0
    train_dup_key = 0
    test_dup_key = 0
    train_cards = set()
    val_cards = set()
    test_cards = set()
    train_merchs = set()
    val_merchs = set()
    test_merchs = set()

    usecols = [
        "trans_num", "trans_date_trans_time", "cc_num", "merchant", "amt", "is_fraud",
        "customer_prior_transaction_count", "customer_prior_total_value", "customer_prior_avg_amount",
        "customer_hours_since_last_activity", "merchant_hours_since_last_activity",
        "customer_prev5_count", "customer_prev5_amt_mean", "geo_velocity_kmh",
    ]
    prev_ts_tr = None
    tr_order_viol = 0
    tr_neg_cust_hrs = 0
    tr_neg_merch_hrs = 0
    tr_self_leak_hits = 0
    tr_first_tx_non_null_avg = 0
    tr_first_tx_nonzero_cnt = 0
    tr_same_ts_diff_prior = 0
    tr_key_seen = set()

    # Check exact ordering & customer first tx & simultaneous timestamp consistency
    seen_cards = set()
    prev_group_check = {}
    train_min_ts = None
    train_max_ts = None
    val_min_ts = None
    val_max_ts = None

    for ch in pd.read_csv(train_path, usecols=usecols, chunksize=100000, dtype={"cc_num": "string", "merchant": "string", "trans_num": "string"}):
        ts = pd.to_datetime(ch[time_col])
        if not ts.is_monotonic_increasing:
            tr_order_viol += int((ts.diff().dropna() < pd.Timedelta(0)).sum())
        if prev_ts_tr is not None and ts.iloc[0] < prev_ts_tr:
            tr_order_viol += 1
        prev_ts_tr = ts.iloc[-1]

        tr_neg_cust_hrs += int((ch["customer_hours_since_last_activity"] < 0).sum())
        tr_neg_merch_hrs += int((ch["merchant_hours_since_last_activity"] < 0).sum())

        # Verify duplicates
        tn = ch["trans_num"]
        train_dup_trans += int(tn.duplicated().sum())
        for t in tn:
            if t in train_trans_nums:
                train_dup_trans += 1
            else:
                train_trans_nums.add(t)

        # Near-dup (same card, timestamp, merchant, amt)
        keys = list(zip(ch["cc_num"], ch[time_col], ch["merchant"], ch["amt"].round(2)))
        for k in keys:
            if k in tr_key_seen:
                train_dup_key += 1
            else:
                tr_key_seen.add(k)

        # First-transaction-per-customer leakage check (must have prior_count=0 and prior_avg=NaN)
        for card, pcnt, pavg, p5cnt in zip(ch["cc_num"], ch["customer_prior_transaction_count"], ch["customer_prior_avg_amount"], ch["customer_prev5_count"]):
            if card not in seen_cards:
                seen_cards.add(card)
                if pcnt != 0:
                    tr_first_tx_nonzero_cnt += 1
                if pd.notna(pavg):
                    tr_first_tx_non_null_avg += 1
                if p5cnt != 0:
                    tr_self_leak_hits += 1

        # Same (cc_num, timestamp) group must share identical prior_avg_amount and prior_transaction_count
        dup_ct = ch.duplicated(subset=["cc_num", time_col], keep=False)
        if dup_ct.any():
            grp = ch.loc[dup_ct].groupby(["cc_num", time_col])["customer_prior_transaction_count"].nunique(dropna=False)
            tr_same_ts_diff_prior += int((grp > 1).sum())

        is_tr = ts < split_ts
        if is_tr.any():
            mn, mx = ts[is_tr].min(), ts[is_tr].max()
            train_min_ts = mn if train_min_ts is None else min(train_min_ts, mn)
            train_max_ts = mx if train_max_ts is None else max(train_max_ts, mx)
            train_cards.update(ch.loc[is_tr, "cc_num"].unique())
            train_merchs.update(ch.loc[is_tr, "merchant"].unique())
        if (~is_tr).any():
            mn, mx = ts[~is_tr].min(), ts[~is_tr].max()
            val_min_ts = mn if val_min_ts is None else min(val_min_ts, mn)
            val_max_ts = mx if val_max_ts is None else max(val_max_ts, mx)
            val_cards.update(ch.loc[~is_tr, "cc_num"].unique())
            val_merchs.update(ch.loc[~is_tr, "merchant"].unique())

    del tr_key_seen
    gc.collect()

    # Check exact single-row arithmetic verification on 1 customer (first 8 tx) from rolling_train
    ch = pd.read_csv(
        train_path,
        usecols=["trans_date_trans_time", "cc_num", "amt", "customer_prior_transaction_count", "customer_prior_total_value", "customer_prior_avg_amount", "customer_prev5_count", "customer_prev5_amt_mean"],
        nrows=50000,
        dtype={"cc_num": "string"},
    )
    first_card = ch["cc_num"].iloc[0]
    sub = ch[ch["cc_num"] == first_card].head(8).copy()
    running_sum = 0.0
    running_cnt = 0
    max_total_err = 0.0
    for _, r in sub.iterrows():
        max_total_err = max(max_total_err, abs(float(r["customer_prior_total_value"]) - running_sum))
        if r["customer_prior_transaction_count"] != running_cnt:
            tr_self_leak_hits += 1
        running_sum += float(r["amt"])
        running_cnt += 1
    sample_hist = sub.to_dict(orient="records")

    # Test file checks
    test_min_ts = None
    test_max_ts = None
    te_order_viol = 0
    prev_ts_te = None
    te_neg_cust_hrs = 0
    te_neg_merch_hrs = 0
    te_key_seen = set()
    for ch in pd.read_csv(test_path, usecols=usecols, chunksize=100000, dtype={"cc_num": "string", "merchant": "string", "trans_num": "string"}):
        ts = pd.to_datetime(ch[time_col])
        if not ts.is_monotonic_increasing:
            te_order_viol += int((ts.diff().dropna() < pd.Timedelta(0)).sum())
        if prev_ts_te is not None and ts.iloc[0] < prev_ts_te:
            te_order_viol += 1
        prev_ts_te = ts.iloc[-1]
        te_neg_cust_hrs += int((ch["customer_hours_since_last_activity"] < 0).sum())
        te_neg_merch_hrs += int((ch["merchant_hours_since_last_activity"] < 0).sum())
        for t in ch["trans_num"]:
            if t in test_trans_nums:
                test_dup_trans += 1
            else:
                test_trans_nums.add(t)
        for k in zip(ch["cc_num"], ch[time_col], ch["merchant"], ch["amt"].round(2)):
            if k in te_key_seen:
                test_dup_key += 1
            else:
                te_key_seen.add(k)
        mn, mx = ts.min(), ts.max()
        test_min_ts = mn if test_min_ts is None else min(test_min_ts, mn)
        test_max_ts = mx if test_max_ts is None else max(test_max_ts, mx)
        test_cards.update(ch["cc_num"].unique())
        test_merchs.update(ch["merchant"].unique())

    cross_split_dup_trans_num = len(train_trans_nums & test_trans_nums)
    del train_trans_nums, test_trans_nums, te_key_seen
    gc.collect()

    # Check exact final preprocessed feature list for any ID / target / index columns
    pm = json.loads(resolve_path(cfg["paths"]["preprocessing_manifest"]).read_text())
    final_features = pm["continuous_features"] + pm["binary_features"]
    forbidden = {"is_fraud", "trans_num", "cc_num", "merchant", "first", "last", "street", "city", "state", "zip", "lat", "long", "merch_lat", "merch_long", "unix_time", "trans_date_trans_time", "dob", "job", "gender", "Unnamed: 0"}
    forbidden_present = sorted(set(final_features) & forbidden)

    report = {
        "forbidden_features_in_model_matrix": forbidden_present,
        "train_period": [str(train_min_ts), str(train_max_ts)],
        "val_period": [str(val_min_ts), str(val_max_ts)],
        "holdout_period": [str(test_min_ts), str(test_max_ts)],
        "strict_temporal_order_train_lt_val_lt_holdout": bool(train_max_ts < val_min_ts and val_max_ts < test_min_ts),
        "train_val_ordering_violations": tr_order_viol,
        "holdout_ordering_violations": te_order_viol,
        "train_negative_customer_hours": tr_neg_cust_hrs,
        "train_negative_merchant_hours": tr_neg_merch_hrs,
        "holdout_negative_customer_hours": te_neg_cust_hrs,
        "holdout_negative_merchant_hours": te_neg_merch_hrs,
        "first_tx_nonzero_prior_count": tr_first_tx_nonzero_cnt,
        "first_tx_non_null_prior_avg": tr_first_tx_non_null_avg,
        "self_or_prev5_leak_violations": tr_self_leak_hits,
        "same_timestamp_diff_prior_count_groups": tr_same_ts_diff_prior,
        "duplicate_trans_num_train_file": train_dup_trans,
        "duplicate_trans_num_holdout_file": test_dup_trans,
        "duplicate_trans_num_cross_train_holdout": cross_split_dup_trans_num,
        "near_dup_card_ts_merch_amt_train_file": train_dup_key,
        "near_dup_card_ts_merch_amt_holdout_file": test_dup_key,
        "unique_cards": {
            "train": len(train_cards),
            "val": len(val_cards),
            "holdout": len(test_cards),
            "val_in_train_pct": round(len(val_cards & train_cards) / max(len(val_cards), 1) * 100, 2),
            "holdout_in_train_pct": round(len(test_cards & train_cards) / max(len(test_cards), 1) * 100, 2),
            "holdout_only_cards": len(test_cards - train_cards - val_cards),
        },
        "unique_merchants": {
            "train": len(train_merchs),
            "val": len(val_merchs),
            "holdout": len(test_merchs),
            "val_in_train_pct": round(len(val_merchs & train_merchs) / max(len(val_merchs), 1) * 100, 2),
            "holdout_in_train_pct": round(len(test_merchs & train_merchs) / max(len(test_merchs), 1) * 100, 2),
        },
        "single_customer_audit_max_total_err": round(max_total_err, 6),
        "single_customer_audit_card_count_rows": len(sample_hist),
    }
    with open(out_dir / "leakage_audit.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return report


def section5_temporal_and_category(cfg: dict, saved_probs: dict[str, np.ndarray], threshold: float, out_dir: Path, fig_dir: Path) -> None:
    print("\n=== [Section 5] Temporal (Monthly) & Category Generalisation Audit ===")
    time_col = cfg["project"]["time_col"]
    target_col = cfg["project"]["target_col"]
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        split_ts = pd.to_datetime(json.load(fh)["split_timestamp"])

    # Read timestamps & category for train+val and holdout (aligned 1-to-1 with preprocessed row order!)
    tr_meta = pd.read_csv(resolve_path(cfg["paths"]["rolling_train"]), usecols=[time_col, "category", target_col])
    te_meta = pd.read_csv(resolve_path(cfg["paths"]["rolling_test"]), usecols=[time_col, "category", target_col])
    tr_ts = pd.to_datetime(tr_meta[time_col])
    is_tr = (tr_ts < split_ts).to_numpy()
    is_val = ~is_tr

    assert len(saved_probs["train_y"]) == int(is_tr.sum())
    assert len(saved_probs["validation_y"]) == int(is_val.sum())
    assert len(saved_probs["holdout_y"]) == len(te_meta)

    part_frames = [
        pd.DataFrame({"partition": "train", "ym": tr_ts[is_tr].dt.strftime("%Y-%m").to_numpy(), "category": tr_meta.loc[is_tr, "category"].to_numpy(), "y": saved_probs["train_y"], "p": saved_probs["train_p"]}),
        pd.DataFrame({"partition": "validation", "ym": tr_ts[is_val].dt.strftime("%Y-%m").to_numpy(), "category": tr_meta.loc[is_val, "category"].to_numpy(), "y": saved_probs["validation_y"], "p": saved_probs["validation_p"]}),
        pd.DataFrame({"partition": "holdout", "ym": pd.to_datetime(te_meta[time_col]).dt.strftime("%Y-%m").to_numpy(), "category": te_meta["category"].to_numpy(), "y": saved_probs["holdout_y"], "p": saved_probs["holdout_p"]}),
    ]
    del tr_meta, te_meta, tr_ts
    gc.collect()

    all_df = pd.concat(part_frames, ignore_index=True)
    del part_frames

    # Monthly metrics at t = 0.93
    monthly_rows = []
    for (part, ym), g in all_df.groupby(["partition", "ym"], sort=True):
        y = g["y"].to_numpy()
        p = g["p"].to_numpy()
        pred = (p >= threshold).astype(np.int8)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        pr_auc = float(average_precision_score(y, p)) if (y.sum() > 0 and y.sum() < len(y)) else float("nan")
        monthly_rows.append({
            "partition": part,
            "year_month": ym,
            "transactions": len(y),
            "fraud_count": int(y.sum()),
            "fraud_rate_pct": round(float(y.mean() * 100), 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
            "pr_auc": round(pr_auc, 4),
            "fp": fp,
            "fn": fn,
        })
    mdf = pd.DataFrame(monthly_rows).sort_values(["year_month", "partition"]).reset_index(drop=True)
    mdf.to_csv(out_dir / "monthly_performance_t093.csv", index=False)
    print("\nMonthly Performance (t = 0.93):")
    print(mdf.to_string(index=False))

    # Plot monthly F1 / Precision / Recall on val & holdout
    vh = mdf[mdf["partition"].isin(["validation", "holdout"])].copy()
    plt.figure(figsize=(10.5, 4.8))
    plt.plot(vh["year_month"] + " (" + vh["partition"].str[0].str.upper() + ")", vh["pr_auc"], marker="o", label="PR-AUC", lw=2)
    plt.plot(vh["year_month"] + " (" + vh["partition"].str[0].str.upper() + ")", vh["precision"], marker="s", label="Precision (t=0.93)", lw=1.8)
    plt.plot(vh["year_month"] + " (" + vh["partition"].str[0].str.upper() + ")", vh["recall"], marker="^", label="Recall (t=0.93)", lw=1.8)
    plt.plot(vh["year_month"] + " (" + vh["partition"].str[0].str.upper() + ")", vh["f1"], marker="D", label="F1 (t=0.93)", lw=2, ls="--")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.ylim(0.70, 1.02)
    plt.ylabel("Score")
    plt.title("Monthly Temporal Generalisation — Validation & Holdout (hist_gb_balanced, t=0.93)")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "audit_monthly_generalisation.png", dpi=150)
    plt.close()

    # Category metrics on validation and holdout
    cat_rows = []
    for part in ("validation", "holdout"):
        sub = all_df[all_df["partition"] == part]
        for cat, g in sub.groupby("category"):
            y = g["y"].to_numpy()
            p = g["p"].to_numpy()
            pred = (p >= threshold).astype(np.int8)
            tp = int(((pred == 1) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            pr_auc = float(average_precision_score(y, p)) if (y.sum() > 0 and y.sum() < len(y)) else float("nan")
            cat_rows.append({
                "partition": part,
                "category": cat,
                "transactions": len(y),
                "fraud_count": int(y.sum()),
                "fraud_rate_pct": round(float(y.mean() * 100), 4),
                "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
                "pr_auc": round(pr_auc, 4),
                "fp": fp,
                "fn": fn,
            })
    cdf = pd.DataFrame(cat_rows).sort_values(["partition", "fraud_count"], ascending=[True, False]).reset_index(drop=True)
    cdf.to_csv(out_dir / "category_performance_t093.csv", index=False)
    print("\nCategory Performance on Holdout (t = 0.93):")
    print(cdf[cdf["partition"] == "holdout"].to_string(index=False))

    del all_df
    gc.collect()


def section6_separability(cfg: dict, out_dir: Path, fig_dir: Path) -> None:
    print("\n=== [Section 6] Synthetic Dataset Separability Investigation ===")
    cols = [
        "is_fraud", "amt", "category", "transaction_hour", "customer_to_merchant_distance_km",
        "customer_amount_deviation", "customer_amount_ratio",
        "merchant_amount_deviation", "merchant_amount_ratio",
        "customer_prev5_amt_mean", "merchant_prev5_amt_mean",
        "customer_hours_since_last_activity", "merchant_hours_since_last_activity",
    ]
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        split_ts = pd.to_datetime(json.load(fh)["split_timestamp"])

    # Read a clean slice of training rows (keep ALL frauds + 100k legit for fast, exact stats)
    rng = np.random.default_rng(42)
    parts = []
    for ch in pd.read_csv(resolve_path(cfg["paths"]["rolling_train"]), usecols=[cfg["project"]["time_col"], *cols], chunksize=100000):
        ts = pd.to_datetime(ch[cfg["project"]["time_col"]])
        ch = ch.loc[ts < split_ts, cols]
        if ch.empty:
            continue
        f = ch[ch["is_fraud"] == 1]
        l = ch[ch["is_fraud"] == 0]
        if len(l) > 10000:
            l = l.sample(n=10000, random_state=42)
        parts.append(pd.concat([f, l], ignore_index=True))
    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()

    num_cols = [c for c in cols if c not in ("is_fraud", "category")]
    stats_rows = []
    for c in num_cols:
        l = df.loc[df["is_fraud"] == 0, c].dropna()
        f = df.loc[df["is_fraud"] == 1, c].dropna()
        stats_rows.append({
            "feature": c,
            "legit_median": round(float(l.median()), 3),
            "legit_p90": round(float(l.quantile(0.90)), 3),
            "legit_p99": round(float(l.quantile(0.99)), 3),
            "fraud_p10": round(float(f.quantile(0.10)), 3),
            "fraud_median": round(float(f.median()), 3),
            "fraud_p90": round(float(f.quantile(0.90)), 3),
            "median_ratio_fraud_to_legit": round(float(f.median() / l.median()), 3) if l.median() not in (0, np.nan) else float("nan"),
        })
    sdf = pd.DataFrame(stats_rows)
    sdf.to_csv(out_dir / "separability_feature_stats.csv", index=False)
    print(sdf.to_string(index=False))

    # Hour-of-day fraud concentration
    hr_df = df.groupby("transaction_hour").agg(
        sample_n=("is_fraud", "size"),
        fraud_n=("is_fraud", "sum"),
    ).reset_index()
    hr_df["fraud_share_pct"] = (hr_df["fraud_n"] / hr_df["fraud_n"].sum() * 100).round(2)
    hr_df.to_csv(out_dir / "separability_hour_distribution.csv", index=False)
    night_hours = hr_df[hr_df["transaction_hour"].isin([22, 23, 0, 1, 2, 3])]
    print(f"\nFraud share during late-night hours (22:00-03:59): {night_hours['fraud_share_pct'].sum():.2f}%")

    # Fraud amount concentration by category
    cat_amt = df[df["is_fraud"] == 1].groupby("category")["amt"].agg(["count", "min", "median", "max", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)]).reset_index()
    cat_amt.columns = ["category", "fraud_count", "amt_min", "amt_median", "amt_max", "amt_p10", "amt_p90"]
    cat_amt = cat_amt.sort_values("fraud_count", ascending=False)
    cat_amt.to_csv(out_dir / "separability_fraud_amount_by_category.csv", index=False)
    print("\nFraud Amount Ranges by Category (Sparkov signature check):")
    print(cat_amt.round(2).to_string(index=False))

    # Plot separability: Amount histogram + Hour distribution + Amount by Category boxplot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    # 1. Log amount density
    l_amt = np.log1p(df.loc[df["is_fraud"] == 0, "amt"])
    f_amt = np.log1p(df.loc[df["is_fraud"] == 1, "amt"])
    axes[0].hist(l_amt, bins=50, density=True, alpha=0.55, label="Legitimate", color="#3182ce")
    axes[0].hist(f_amt, bins=50, density=True, alpha=0.55, label="Fraudulent", color="#e53e3e")
    axes[0].set_title("Log(1 + Amount) Distribution")
    axes[0].set_xlabel("log1p(amt)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # 2. Hour of day share
    l_hr = df.loc[df["is_fraud"] == 0, "transaction_hour"].value_counts(normalize=True).sort_index() * 100
    f_hr = df.loc[df["is_fraud"] == 1, "transaction_hour"].value_counts(normalize=True).sort_index() * 100
    axes[1].plot(l_hr.index, l_hr.values, marker="o", label="Legitimate %", color="#3182ce", lw=2)
    axes[1].plot(f_hr.index, f_hr.values, marker="s", label="Fraudulent %", color="#e53e3e", lw=2)
    axes[1].set_title("Transaction Hour Distribution (%)")
    axes[1].set_xlabel("Hour of Day (0-23)")
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    # 3. Fraud amount median & IQR by top categories
    top_cats = cat_amt.head(8)["category"].tolist()
    y_pos = np.arange(len(top_cats))
    sub_c = cat_amt[cat_amt["category"].isin(top_cats)].set_index("category").loc[top_cats]
    axes[2].barh(y_pos, sub_c["amt_median"], color="#dd6b20", alpha=0.85, label="Fraud Median ($)")
    axes[2].errorbar(
        sub_c["amt_median"], y_pos,
        xerr=[sub_c["amt_median"] - sub_c["amt_p10"], sub_c["amt_p90"] - sub_c["amt_median"]],
        fmt="none", ecolor="black", capsize=3, lw=1.2, label="P10–P90"
    )
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(top_cats, fontsize=8.5)
    axes[2].invert_yaxis()
    axes[2].set_title("Fraud Amount Ranges (Top 8 Categories)")
    axes[2].set_xlabel("Amount ($)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="x", alpha=0.25)

    plt.suptitle("Synthetic Dataset Separability Analysis (Training Partition Sample)", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "audit_synthetic_separability.png", dpi=150)
    plt.close()


def section8_calibration(cfg: dict, saved_probs: dict[str, np.ndarray], out_dir: Path, fig_dir: Path) -> None:
    print("\n=== [Section 8] Probability Calibration Investigation ===")
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    val_y = saved_probs["validation_y"]
    p_bal = saved_probs["validation_p"]
    p_unw = np.load(models_dir / "val_probs" / "hist_gb_unweighted_val_probs.npy")

    # Compute Brier & ECE on validation
    brier_bal = float(brier_score_loss(val_y, p_bal))
    brier_unw = float(brier_score_loss(val_y, p_unw))
    ece_bal, bins_bal = expected_calibration_error(val_y, p_bal, n_bins=10)
    ece_unw, bins_unw = expected_calibration_error(val_y, p_unw, n_bins=10)

    # Also test post-hoc calibration (Platt & Isotonic) using first 50% of validation to fit, second 50% to evaluate
    # NEVER touch holdout labels!
    mid = len(val_y) // 2
    y_cal_fit, y_cal_eval = val_y[:mid], val_y[mid:]
    p_bal_fit, p_bal_eval = p_bal[:mid], p_bal[mid:]

    # Platt scaling on logit(p)
    eps = 1e-6
    logit_fit = np.log(np.clip(p_bal_fit, eps, 1 - eps) / (1 - np.clip(p_bal_fit, eps, 1 - eps))).reshape(-1, 1)
    logit_eval = np.log(np.clip(p_bal_eval, eps, 1 - eps) / (1 - np.clip(p_bal_eval, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression(solver="lbfgs").fit(logit_fit, y_cal_fit)
    p_platt_eval = platt.predict_proba(logit_eval)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_bal_fit, y_cal_fit)
    p_iso_eval = iso.predict(p_bal_eval)

    brier_bal_eval = float(brier_score_loss(y_cal_eval, p_bal_eval))
    ece_bal_eval, _ = expected_calibration_error(y_cal_eval, p_bal_eval, n_bins=10)
    brier_platt = float(brier_score_loss(y_cal_eval, p_platt_eval))
    ece_platt, _ = expected_calibration_error(y_cal_eval, p_platt_eval, n_bins=10)
    brier_iso = float(brier_score_loss(y_cal_eval, p_iso_eval))
    ece_iso, _ = expected_calibration_error(y_cal_eval, p_iso_eval, n_bins=10)

    # Check actual fraud rate in [0.90, 0.95) and [0.93, 1.00]
    m_90_95 = (p_bal >= 0.90) & (p_bal < 0.95)
    m_93_plus = p_bal >= 0.93
    m_50_90 = (p_bal >= 0.50) & (p_bal < 0.90)

    cal_summary = {
        "full_validation": {
            "hist_gb_balanced": {"brier": round(brier_bal, 6), "ece_10bin": round(ece_bal, 6)},
            "hist_gb_unweighted": {"brier": round(brier_unw, 6), "ece_10bin": round(ece_unw, 6)},
        },
        "temporal_cal_split_eval_half_val": {
            "hist_gb_balanced_raw": {"brier": round(brier_bal_eval, 6), "ece_10bin": round(ece_bal_eval, 6)},
            "hist_gb_balanced_platt": {"brier": round(brier_platt, 6), "ece_10bin": round(ece_platt, 6), "pr_auc": round(float(average_precision_score(y_cal_eval, p_platt_eval)), 6)},
            "hist_gb_balanced_isotonic": {"brier": round(brier_iso, 6), "ece_10bin": round(ece_iso, 6), "pr_auc": round(float(average_precision_score(y_cal_eval, p_iso_eval)), 6)},
        },
        "hist_gb_balanced_score_range_reality": {
            "[0.50, 0.90)": {"count": int(m_50_90.sum()), "actual_fraud_rate": round(float(val_y[m_50_90].mean()), 4) if m_50_90.any() else None},
            "[0.90, 0.95)": {"count": int(m_90_95.sum()), "actual_fraud_rate": round(float(val_y[m_90_95].mean()), 4) if m_90_95.any() else None},
            "[0.93, 1.00]": {"count": int(m_93_plus.sum()), "actual_fraud_rate": round(float(val_y[m_93_plus].mean()), 4) if m_93_plus.any() else None},
        },
    }
    with open(out_dir / "calibration_summary.json", "w", encoding="utf-8") as fh:
        json.dump(cal_summary, fh, indent=2)
    bins_bal.to_csv(out_dir / "calibration_bins_balanced.csv", index=False)
    bins_unw.to_csv(out_dir / "calibration_bins_unweighted.csv", index=False)
    print(json.dumps(cal_summary, indent=2))
    print("\nBalanced 10-bin calibration table:")
    print(bins_bal.to_string(index=False))

    # Plot reliability diagrams
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for label, probs, color in [
        ("hist_gb_balanced (raw)", p_bal, "#e53e3e"),
        ("hist_gb_unweighted (raw)", p_unw, "#3182ce"),
    ]:
        frac_pos, mean_pred = calibration_curve(val_y, probs, n_bins=10, strategy="uniform")
        axes[0].plot(mean_pred, frac_pos, marker="o", lw=2, label=label, color=color)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Actual Fraud Fraction")
    axes[0].set_title("Reliability Diagram — Raw Models (Validation)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    # Post-hoc calibration on 2nd half of validation
    for label, probs, color in [
        ("Raw balanced", p_bal_eval, "#e53e3e"),
        ("Platt calibrated", p_platt_eval, "#38a169"),
        ("Isotonic calibrated", p_iso_eval, "#805ad5"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_cal_eval, probs, n_bins=10, strategy="uniform")
        axes[1].plot(mean_pred, frac_pos, marker="o", lw=2, label=label, color=color)
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Actual Fraud Fraction")
    axes[1].set_title("Post-Hoc Calibration (Fit 1st Half Val → Eval 2nd Half Val)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "audit_calibration_reliability.png", dpi=150)
    plt.close()


def main() -> None:
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "audit"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    bundle = joblib.load(models_dir / "final_model.joblib")
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    threshold = float(meta["decision_threshold"])

    _, saved_probs = section3_partition_comparison(cfg, model, feature_names, threshold, out_dir)
    section4_leakage_checks(cfg, out_dir)
    section5_temporal_and_category(cfg, saved_probs, threshold, out_dir, fig_dir)
    section6_separability(cfg, out_dir, fig_dir)
    section8_calibration(cfg, saved_probs, out_dir, fig_dir)
    print("\n=== ALL CORE AUDIT SECTIONS COMPLETED ===")


if __name__ == "__main__":
    main()
