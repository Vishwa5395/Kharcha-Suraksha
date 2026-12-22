"""Phase C: Strictly isolated unseen-customer, unseen-merchant, and both-disjoint evaluations."""

from __future__ import annotations

import gc
import json
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

from src.config import load_config, resolve_path


def _add_isolated_entity_history(df: pd.DataFrame, entity_col: str, prefix: str) -> pd.DataFrame:
    """Strictly chronological, simultaneous-timestamp-safe prior entity history inside `df` ONLY."""
    ts_col = "trans_date_trans_time"
    hist = (
        df.groupby([entity_col, ts_col], as_index=False, sort=True)
        .agg(
            cur_cnt=("amt", "size"),
            cur_sum=("amt", "sum"),
            cur_sq=("amt", lambda s: float(np.square(s.to_numpy(dtype=np.float64)).sum())),
        )
        .sort_values([entity_col, ts_col], kind="mergesort")
        .reset_index(drop=True)
    )
    g = hist.groupby(entity_col, sort=False)
    prior_cnt = (g["cur_cnt"].cumsum() - hist["cur_cnt"]).to_numpy(dtype=np.float64)
    prior_sum = (g["cur_sum"].cumsum() - hist["cur_sum"]).to_numpy(dtype=np.float64)
    prior_sq = (g["cur_sq"].cumsum() - hist["cur_sq"]).to_numpy(dtype=np.float64)

    prior_avg = np.divide(prior_sum, prior_cnt, out=np.full(len(hist), np.nan), where=prior_cnt > 0)
    var_num = prior_sq - np.divide(prior_sum ** 2, prior_cnt, out=np.zeros(len(hist)), where=prior_cnt > 0)
    prior_var = np.divide(var_num, prior_cnt - 1, out=np.full(len(hist), np.nan), where=prior_cnt > 1)
    prior_std = np.sqrt(np.maximum(prior_var, 0.0))

    prev_ts = g[ts_col].shift(1)
    hrs_since = (hist[ts_col] - prev_ts).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0

    hist[f"{prefix}_prior_transaction_count"] = prior_cnt.astype(np.float32)
    hist[f"{prefix}_prior_total_value"] = prior_sum.astype(np.float32)
    hist[f"{prefix}_prior_avg_amount"] = prior_avg.astype(np.float32)
    hist[f"{prefix}_prior_std_amount"] = prior_std.astype(np.float32)
    hist[f"{prefix}_hours_since_last_activity"] = hrs_since.astype(np.float32)

    cols = [
        entity_col, ts_col,
        f"{prefix}_prior_transaction_count", f"{prefix}_prior_total_value",
        f"{prefix}_prior_avg_amount", f"{prefix}_prior_std_amount",
        f"{prefix}_hours_since_last_activity",
    ]
    out = df.merge(hist[cols], on=[entity_col, ts_col], how="left", sort=False)
    out[f"{prefix}_amount_deviation"] = (out["amt"] - out[f"{prefix}_prior_avg_amount"]).astype(np.float32)
    out[f"{prefix}_amount_ratio"] = np.divide(
        out["amt"].to_numpy(dtype=np.float64),
        out[f"{prefix}_prior_avg_amount"].to_numpy(dtype=np.float64),
        out=np.full(len(out), np.nan),
        where=out[f"{prefix}_prior_avg_amount"].to_numpy(dtype=np.float64) > 0,
    ).astype(np.float32)
    return out


def _add_isolated_prev5(df: pd.DataFrame, entity_col: str, prefix: str) -> pd.DataFrame:
    """Strictly chronological, simultaneous-timestamp-safe rolling prev-5 inside `df` ONLY."""
    n = len(df)
    amounts = df["amt"].to_numpy(dtype=np.float64)
    prev_cnt = np.zeros(n, dtype=np.float32)
    prev_mean = np.full(n, np.nan, dtype=np.float32)
    prev_std = np.full(n, np.nan, dtype=np.float32)
    prev_max = np.full(n, np.nan, dtype=np.float32)
    prev_min = np.full(n, np.nan, dtype=np.float32)
    amt_ratio = np.full(n, np.nan, dtype=np.float32)
    amt_diff = np.full(n, np.nan, dtype=np.float32)

    grouped = df.groupby([entity_col, "trans_date_trans_time"], sort=False).indices
    history_map: dict[str, deque] = {}
    for (entity, _), pos in grouped.items():
        h = history_map.get(entity)
        if h is None:
            h = deque(maxlen=5)
            history_map[entity] = h
        cnt = len(h)
        prev_cnt[pos] = cnt
        if cnt > 0:
            vals = list(h)
            mean_v = float(np.mean(vals))
            prev_mean[pos] = mean_v
            prev_max[pos] = max(vals)
            prev_min[pos] = min(vals)
            if cnt >= 2:
                prev_std[pos] = float(np.std(vals, ddof=1))
            cur = amounts[pos]
            amt_diff[pos] = cur - mean_v
            if mean_v > 0:
                amt_ratio[pos] = cur / mean_v
        for a in amounts[pos]:
            if np.isfinite(a):
                h.append(float(a))

    df[f"{prefix}_prev5_count"] = prev_cnt
    df[f"{prefix}_prev5_amt_mean"] = prev_mean
    df[f"{prefix}_prev5_amt_std"] = prev_std
    df[f"{prefix}_prev5_amt_max"] = prev_max
    df[f"{prefix}_prev5_amt_min"] = prev_min
    df[f"{prefix}_amt_vs_prev5_mean_ratio"] = amt_ratio
    df[f"{prefix}_amt_minus_prev5_mean"] = amt_diff
    return df


def _add_isolated_geo(df: pd.DataFrame) -> pd.DataFrame:
    """Simplified isolated successive-merchant distance & velocity inside `df` ONLY."""
    ts_col = "trans_date_trans_time"
    ct = (
        df.groupby(["cc_num", ts_col], as_index=False, sort=True)
        .agg(cur_size=("amt", "size"), cur_lat=("merch_lat", "last"), cur_lon=("merch_long", "last"))
        .sort_values(["cc_num", ts_col], kind="mergesort")
        .reset_index(drop=True)
    )
    g = ct.groupby("cc_num", sort=False)
    prev_ts = g[ts_col].shift(1)
    prev_lat = g["cur_lat"].shift(1)
    prev_lon = g["cur_lon"].shift(1)
    prev_size = g["cur_size"].shift(1)
    elapsed_hrs = (ct[ts_col] - prev_ts).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    ambig = ((ct["cur_size"] > 1) | (prev_size > 1)).to_numpy(dtype=np.float32)

    valid = (ct["cur_size"].to_numpy() == 1) & (prev_size.to_numpy() == 1) & (elapsed_hrs > 0) & np.isfinite(prev_lat.to_numpy(dtype=np.float64))
    dist = np.full(len(ct), np.nan, dtype=np.float32)
    vel = np.full(len(ct), np.nan, dtype=np.float32)
    if valid.any():
        lat1 = np.radians(prev_lat.to_numpy(dtype=np.float64)[valid])
        lon1 = np.radians(prev_lon.to_numpy(dtype=np.float64)[valid])
        lat2 = np.radians(ct["cur_lat"].to_numpy(dtype=np.float64)[valid])
        lon2 = np.radians(ct["cur_lon"].to_numpy(dtype=np.float64)[valid])
        a = np.clip(np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2, 0, 1)
        d = 6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        dist[valid] = d.astype(np.float32)
        vel[valid] = (d / elapsed_hrs[valid]).astype(np.float32)

    ct["distance_between_transactions_km"] = dist
    ct["geo_velocity_kmh"] = vel
    ct["geo_velocity_ambiguous"] = ambig
    return df.merge(
        ct[["cc_num", ts_col, "distance_between_transactions_km", "geo_velocity_kmh", "geo_velocity_ambiguous"]],
        on=["cc_num", ts_col],
        how="left",
        sort=False,
    )


def build_isolated_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly self-contained behavioural features for a partition (zero leakage from other partitions)."""
    df = df_raw.sort_values("trans_date_trans_time", kind="mergesort").reset_index(drop=True)
    df = _add_isolated_entity_history(df, "cc_num", "customer")
    df = _add_isolated_entity_history(df, "merchant", "merchant")
    df = _add_isolated_geo(df)
    df = _add_isolated_prev5(df, "cc_num", "customer")
    df = _add_isolated_prev5(df, "merchant", "merchant")
    return df


def run_disjoint_experiment(
    name: str,
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: list[str],
    cat_vals: list[str],
    hcfg: dict,
    seed: int,
    recompute_customer: bool,
    recompute_merchant: bool,
) -> dict:
    """Fit imputer+scaler+HistGB strictly on tr_df, evaluate on ev_df with isolated entity history."""
    t0 = time.perf_counter()
    # Recompute completely isolated entity histories!
    tr_f = build_isolated_features(tr_df.copy())
    ev_f = build_isolated_features(ev_df.copy())

    # Assemble float32 matrices with training-only category mapping, imputer, scaler
    def make_matrix(frame: pd.DataFrame, imp: SimpleImputer | None = None, scl: RobustScaler | None = None):
        X_num = frame[num_cols].to_numpy(dtype=np.float32)
        if imp is None:
            imp = SimpleImputer(strategy="median")
            X_num = imp.fit_transform(X_num)
            scl = RobustScaler()
            X_num = scl.fit_transform(X_num)
        else:
            X_num = scl.transform(imp.transform(X_num))
        cats = frame["category"].astype("string")
        oh = np.column_stack([cats.eq(v).fillna(False).to_numpy(dtype=np.float32) for v in cat_vals])
        miss_flags = np.isnan(frame[num_cols].to_numpy(dtype=np.float32)).astype(np.float32)
        # Keep only flags for columns that had missing values in training
        return np.hstack([X_num.astype(np.float32), oh, miss_flags]), imp, scl

    X_tr, imp, scl = make_matrix(tr_f)
    y_tr = tr_f["is_fraud"].to_numpy(dtype=np.int8)
    X_ev, _, _ = make_matrix(ev_f, imp=imp, scl=scl)
    y_ev = ev_f["is_fraud"].to_numpy(dtype=np.int8)

    tr_cards = set(tr_f["cc_num"].unique())
    ev_cards = set(ev_f["cc_num"].unique())
    tr_merchs = set(tr_f["merchant"].unique())
    ev_merchs = set(ev_f["merchant"].unique())
    cust_overlap_pct = round(len(ev_cards & tr_cards) / max(len(ev_cards), 1) * 100, 2)
    merch_overlap_pct = round(len(ev_merchs & tr_merchs) / max(len(ev_merchs), 1) * 100, 2)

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
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_ev)[:, 1]
    pr_auc = float(average_precision_score(y_ev, probs))
    roc_auc = float(roc_auc_score(y_ev, probs))
    pred_93 = (probs >= 0.93).astype(np.int8)
    pred_50 = (probs >= 0.50).astype(np.int8)

    # Also measure first-observed fraud inside ev_f
    ev_sorted = ev_f.loc[ev_f["is_fraud"] == 1].sort_values(["cc_num", "trans_date_trans_time"])
    first_idx = ev_sorted.groupby("cc_num").head(1).index
    first_mask = np.zeros(len(ev_f), dtype=bool)
    first_mask[ev_f.index.get_indexer(first_idx)] = True
    first_recall_93 = float((probs[first_mask] >= 0.93).mean()) if first_mask.any() else float("nan")
    subseq_mask = (y_ev == 1) & (~first_mask)
    subseq_recall_93 = float((probs[subseq_mask] >= 0.93).mean()) if subseq_mask.any() else float("nan")

    dt = time.perf_counter() - t0
    del tr_f, ev_f, X_tr, X_ev, clf
    gc.collect()

    return {
        "protocol": name,
        "train_rows": int(len(y_tr)),
        "eval_rows": int(len(y_ev)),
        "eval_fraud": int(y_ev.sum()),
        "eval_fraud_pct": round(float(y_ev.mean() * 100), 4),
        "customer_overlap_pct": cust_overlap_pct,
        "merchant_overlap_pct": merch_overlap_pct,
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision_t093": round(float(precision_score(y_ev, pred_93, zero_division=0)), 4),
        "recall_t093": round(float(recall_score(y_ev, pred_93, zero_division=0)), 4),
        "f1_t093": round(float(f1_score(y_ev, pred_93, zero_division=0)), 4),
        "f1_t050": round(float(f1_score(y_ev, pred_50, zero_division=0)), 4),
        "first_fraud_recall_t093": round(first_recall_93, 4),
        "subseq_fraud_recall_t093": round(subseq_recall_93, 4),
        "runtime_seconds": round(dt, 1),
    }


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    hcfg = cfg["models"]["hist_gradient_boosting"]
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "generalisation"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    base_path = resolve_path("data/processed/fraudTrain_features_base_sorted.csv")
    usecols = [
        "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "amt_log1p",
        "city_pop", "is_fraud", "merch_lat", "merch_long",
        "transaction_hour", "transaction_day", "transaction_month",
        "transaction_day_of_week", "is_weekend",
        "transaction_hour_sin", "transaction_hour_cos",
        "day_of_week_sin", "day_of_week_cos",
        "customer_to_merchant_distance_km",
    ]
    print("Loading fraudTrain_features_base_sorted.csv for isolated entity-disjoint experiments...")
    df = pd.read_csv(base_path, usecols=usecols, dtype={"cc_num": "string", "merchant": "string", "category": "string"})
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["amt"] = df["amt"].astype(np.float32)

    num_cols = [
        "amt", "city_pop", "amt_log1p", "transaction_hour", "transaction_day",
        "transaction_month", "transaction_day_of_week", "is_weekend",
        "transaction_hour_sin", "transaction_hour_cos",
        "day_of_week_sin", "day_of_week_cos", "customer_to_merchant_distance_km",
        "customer_prior_transaction_count", "customer_prior_total_value",
        "customer_prior_avg_amount", "customer_prior_std_amount",
        "customer_hours_since_last_activity",
        "merchant_prior_transaction_count", "merchant_prior_total_value",
        "merchant_prior_avg_amount", "merchant_prior_std_amount",
        "merchant_hours_since_last_activity",
        "distance_between_transactions_km", "geo_velocity_kmh", "geo_velocity_ambiguous",
        "customer_amount_deviation", "customer_amount_ratio",
        "merchant_amount_deviation", "merchant_amount_ratio",
        "customer_prev5_count", "customer_prev5_amt_mean", "customer_prev5_amt_std",
        "customer_prev5_amt_max", "customer_prev5_amt_min",
        "customer_amt_vs_prev5_mean_ratio", "customer_amt_minus_prev5_mean",
        "merchant_prev5_count", "merchant_prev5_amt_mean", "merchant_prev5_amt_std",
        "merchant_prev5_amt_max", "merchant_prev5_amt_min",
        "merchant_amt_vs_prev5_mean_ratio", "merchant_amt_minus_prev5_mean",
    ]
    cat_vals = sorted(df["category"].dropna().unique().tolist())

    rng = np.random.default_rng(seed)
    all_cards = sorted(df["cc_num"].unique())
    all_merchs = sorted(df["merchant"].unique())
    held_cards = set(rng.choice(all_cards, size=int(len(all_cards) * 0.20), replace=False))
    held_merchs = set(rng.choice(all_merchs, size=int(len(all_merchs) * 0.20), replace=False))

    results = []
    # Reference existing chronological validation result from Phase A/B
    results.append({
        "protocol": "existing_chronological_val",
        "train_rows": 1037340,
        "eval_rows": 259335,
        "eval_fraud": 1538,
        "eval_fraud_pct": 0.5931,
        "customer_overlap_pct": 97.95,
        "merchant_overlap_pct": 100.0,
        "pr_auc": 0.9817,
        "roc_auc": 0.9996,
        "precision_t093": 0.9391,
        "recall_t093": 0.9421,
        "f1_t093": 0.9406,
        "f1_t050": 0.8317,
        "first_fraud_recall_t093": 0.8239,
        "subseq_fraud_recall_t093": 0.9558,
        "runtime_seconds": 0.0,
    })

    # C1: Customer-disjoint (0% card overlap, ~100% merchant overlap)
    print("\n--- C1: Customer-Disjoint (20% unseen cards, isolated history) ---")
    c_mask = df["cc_num"].isin(held_cards)
    res_c = run_disjoint_experiment(
        "customer_disjoint", df.loc[~c_mask], df.loc[c_mask],
        num_cols, cat_vals, hcfg, seed, recompute_customer=True, recompute_merchant=False,
    )
    print(json.dumps(res_c, indent=2))
    results.append(res_c)

    # C2: Merchant-disjoint (~100% card overlap, 0% merchant overlap)
    print("\n--- C2: Merchant-Disjoint (20% unseen merchants, isolated history) ---")
    m_mask = df["merchant"].isin(held_merchs)
    res_m = run_disjoint_experiment(
        "merchant_disjoint", df.loc[~m_mask], df.loc[m_mask],
        num_cols, cat_vals, hcfg, seed, recompute_customer=False, recompute_merchant=True,
    )
    print(json.dumps(res_m, indent=2))
    results.append(res_m)

    # C3: Both-disjoint (0% card overlap AND 0% merchant overlap)
    print("\n--- C3: Both-Disjoint (0% card overlap, 0% merchant overlap, isolated history) ---")
    tr_both = df.loc[(~c_mask) & (~m_mask)]
    ev_both = df.loc[c_mask & m_mask]
    res_b = run_disjoint_experiment(
        "both_disjoint", tr_both, ev_both,
        num_cols, cat_vals, hcfg, seed, recompute_customer=True, recompute_merchant=True,
    )
    print(json.dumps(res_b, indent=2))
    results.append(res_b)

    res_df = pd.DataFrame(results)
    res_df.to_csv(out_dir / "phase_c_entity_disjoint_comparison.csv", index=False)

    # Plot protocol comparison
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    x = np.arange(len(res_df))
    w = 0.25
    ax.bar(x - w, res_df["pr_auc"], w, label="PR-AUC", color="#2b6cb0")
    ax.bar(x, res_df["f1_t093"], w, label="F1 (t=0.93)", color="#dd6b20")
    ax.bar(x + w, res_df["first_fraud_recall_t093"], w, label="1st-Fraud Recall (t=0.93)", color="#e53e3e")
    ax.set_xticks(x)
    ax.set_xticklabels(["Chronological\nVal (Known)", "Customer-\nDisjoint (0%)", "Merchant-\nDisjoint (0%)", "Both-\nDisjoint (0%/0%)"], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Generalisation Across Entity-Disjoint Evaluation Protocols (hist_gb_balanced)")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "gen_phase_c_entity_disjoint.png", dpi=150)
    plt.close()

    print("\n=== PHASE C PROTOCOL COMPARISON ===")
    print(res_df[["protocol", "customer_overlap_pct", "merchant_overlap_pct", "pr_auc", "precision_t093", "recall_t093", "f1_t093", "first_fraud_recall_t093"]].to_string(index=False))


if __name__ == "__main__":
    main()
