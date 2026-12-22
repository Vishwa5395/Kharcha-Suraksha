"""Phase B: First observed fraud vs subsequent (burst) fraud vs cold-start detection analysis."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.config import load_config, resolve_path


def evaluate_cohort(
    name: str,
    y_pos: np.ndarray,
    p_pos: np.ndarray,
    y_legit: np.ndarray,
    p_legit: np.ndarray,
    n_customers: int,
    thresholds: tuple[float, ...],
) -> list[dict]:
    """Evaluate a positive fraud cohort against the FULL legitimate population (fair precision/PR-AUC)."""
    rows = []
    y_all = np.concatenate([y_pos, y_legit])
    p_all = np.concatenate([p_pos, p_legit])
    pr_auc = float(average_precision_score(y_all, p_all)) if len(y_pos) > 0 else float("nan")
    for t in thresholds:
        pred_pos = p_pos >= t
        pred_leg = p_legit >= t
        tp = int(pred_pos.sum())
        fn = int(len(y_pos) - tp)
        fp = int(pred_leg.sum())
        rec = float(tp / len(y_pos)) if len(y_pos) > 0 else float("nan")
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "cohort": name,
                "fraud_tx": int(len(y_pos)),
                "unique_customers": int(n_customers),
                "threshold": float(t),
                "tp": tp,
                "fn": fn,
                "fp_vs_all_legit": fp,
                "recall": round(rec, 4),
                "precision_vs_all_legit": round(prec, 4),
                "f1_vs_all_legit": round(f1, 4),
                "pr_auc_vs_all_legit": round(pr_auc, 4),
                "score_p10": round(float(np.quantile(p_pos, 0.10)), 4) if len(p_pos) else float("nan"),
                "score_median": round(float(np.median(p_pos)), 4) if len(p_pos) else float("nan"),
                "score_p90": round(float(np.quantile(p_pos, 0.90)), 4) if len(p_pos) else float("nan"),
                "score_mean": round(float(np.mean(p_pos)), 4) if len(p_pos) else float("nan"),
            }
        )
    return rows


def main() -> None:
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "generalisation"
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    time_col = cfg["project"]["time_col"]
    target_col = cfg["project"]["target_col"]
    with open(resolve_path(cfg["paths"]["feature_schema"]), "r", encoding="utf-8") as fh:
        split_ts = pd.to_datetime(json.load(fh)["split_timestamp"])

    # Load lightweight metadata columns from rolling_train (train+val)
    meta = pd.read_csv(
        resolve_path(cfg["paths"]["rolling_train"]),
        usecols=[time_col, "cc_num", target_col, "customer_prior_transaction_count", "customer_prev5_count", "amt", "category"],
        dtype={"cc_num": "string"},
    )
    meta["ts"] = pd.to_datetime(meta[time_col])

    # Identify empirically the inter-fraud gap distribution on TRAINING ONLY (never peek at val/holdout to choose gap)
    tr_fraud = meta[(meta["ts"] < split_ts) & (meta[target_col] == 1)].sort_values(["cc_num", "ts"])
    tr_gaps_hrs = tr_fraud.groupby("cc_num")["ts"].diff().dt.total_seconds().dropna() / 3600.0
    gap_summary = {
        "n_consecutive_fraud_pairs_train": int(len(tr_gaps_hrs)),
        "p50_hours": round(float(tr_gaps_hrs.quantile(0.50)), 2),
        "p75_hours": round(float(tr_gaps_hrs.quantile(0.75)), 2),
        "p90_hours": round(float(tr_gaps_hrs.quantile(0.90)), 2),
        "p95_hours": round(float(tr_gaps_hrs.quantile(0.95)), 2),
        "p99_hours": round(float(tr_gaps_hrs.quantile(0.99)), 2),
        "pct_within_24h": round(float((tr_gaps_hrs <= 24).mean() * 100), 2),
        "pct_within_48h": round(float((tr_gaps_hrs <= 48).mean() * 100), 2),
        "pct_within_72h": round(float((tr_gaps_hrs <= 72).mean() * 100), 2),
        "pct_gt_7days": round(float((tr_gaps_hrs > 168).mean() * 100), 2),
    }
    print("=== Empirical Inter-Fraud Time Gap Distribution (Training Only) ===")
    print(json.dumps(gap_summary, indent=2))

    # Empirical episode gap: 7 days (168 hours) cleanly separates same-card fraud bursts
    # (check pct_within_48h/72h printed above!)
    EPISODE_GAP_HOURS = 168.0
    train_fraud_cards = set(tr_fraud["cc_num"].unique())

    # Build chronological fraud-order tags per customer across train+val (strictly past-only for evaluation tagging!)
    val_mask = (meta["ts"] >= split_ts).to_numpy()
    val_meta = meta.loc[val_mask].reset_index(drop=True)

    # Track per-customer prior fraud count strictly before each row (FOR EVALUATION COHORT TAGGING ONLY)
    all_fraud = meta[meta[target_col] == 1].sort_values(["cc_num", "ts"]).copy()
    all_fraud["fraud_rank_global"] = all_fraud.groupby("cc_num").cumcount() + 1
    all_fraud["gap_from_prev_fraud_hrs"] = all_fraud.groupby("cc_num")["ts"].diff().dt.total_seconds() / 3600.0
    all_fraud["is_new_episode"] = all_fraud["gap_from_prev_fraud_hrs"].isna() | (all_fraud["gap_from_prev_fraud_hrs"] > EPISODE_GAP_HOURS)
    all_fraud["prev_fraud_in_burst"] = (~all_fraud["is_new_episode"]).astype(np.int8)

    # Map back onto validation fraud rows using original index
    val_indices = meta.index[val_mask]
    val_meta["orig_idx"] = val_indices
    fraud_tag_df = all_fraud[["fraud_rank_global", "gap_from_prev_fraud_hrs", "is_new_episode"]].copy()
    val_meta = val_meta.merge(fraud_tag_df, left_on="orig_idx", right_index=True, how="left")

    # Within validation only: rank fraud per customer (preserve original index alignment!)
    val_meta["val_fraud_rank"] = np.nan
    vf_sorted = val_meta.loc[val_meta[target_col] == 1].sort_values(["cc_num", "ts"])
    val_meta.loc[vf_sorted.index, "val_fraud_rank"] = (
        vf_sorted.groupby("cc_num").cumcount().to_numpy() + 1
    )

    # Load saved validation predictions (exact row alignment with val_meta!)
    y_val = np.load(models_dir / "val_probs" / "y_val.npy")
    p_bal = np.load(models_dir / "val_probs" / "hist_gb_balanced_val_probs.npy")
    p_unw = np.load(models_dir / "val_probs" / "hist_gb_unweighted_val_probs.npy")
    assert len(y_val) == len(val_meta)
    assert np.array_equal(y_val, val_meta[target_col].to_numpy(dtype=np.int8))

    # Define non-overlapping evaluation cohorts on validation
    is_legit = y_val == 0
    is_fraud = y_val == 1
    is_first_in_val = is_fraud & (val_meta["val_fraud_rank"].to_numpy() == 1)
    is_subseq_in_val = is_fraud & (val_meta["val_fraud_rank"].to_numpy() > 1)
    is_first_ever = is_fraud & (val_meta["fraud_rank_global"].to_numpy() == 1)
    is_first_in_episode = is_fraud & (val_meta["is_new_episode"].fillna(False).astype(bool).to_numpy())
    is_subseq_in_episode = is_fraud & (~val_meta["is_new_episode"].fillna(True).astype(bool).to_numpy())
    is_cold_start = (val_meta["customer_prior_transaction_count"].to_numpy() < 5)
    is_cold_fraud = is_fraud & is_cold_start
    is_estab_fraud = is_fraud & (~is_cold_start)

    cohort_sizes = {
        "val_total": int(len(val_meta)),
        "legitimate": int(is_legit.sum()),
        "fraud_total": int(is_fraud.sum()),
        "fraud_unique_customers": int(val_meta.loc[is_fraud, "cc_num"].nunique()),
        "first_observed_fraud_in_val": int(is_first_in_val.sum()),
        "subsequent_fraud_in_val": int(is_subseq_in_val.sum()),
        "first_ever_fraud_global_train_plus_val": int(is_first_ever.sum()),
        "first_in_episode_gap_7d": int(is_first_in_episode.sum()),
        "subsequent_in_episode_gap_7d": int(is_subseq_in_episode.sum()),
        "cold_start_tx_prior_lt_5": int(is_cold_start.sum()),
        "cold_start_fraud_prior_lt_5": int(is_cold_fraud.sum()),
        "established_fraud_prior_ge_5": int(is_estab_fraud.sum()),
        "val_fraud_cards_seen_fraud_in_train": int(len(set(val_meta.loc[is_fraud, "cc_num"]) & train_fraud_cards)),
    }
    print("\n=== Validation Cohort Sizes ===")
    print(json.dumps(cohort_sizes, indent=2))

    # Evaluate both models across cohorts
    all_rows = []
    for model_name, probs, thrs in [
        ("hist_gb_balanced", p_bal, (0.50, 0.77, 0.90, 0.93)),
        ("hist_gb_unweighted", p_unw, (0.30, 0.50, 0.70)),
    ]:
        for cname, mask in [
            ("all_fraud", is_fraud),
            ("first_observed_in_val", is_first_in_val),
            ("subsequent_in_val", is_subseq_in_val),
            ("first_ever_global", is_first_ever),
            ("first_in_episode_7d", is_first_in_episode),
            ("subsequent_in_episode_7d", is_subseq_in_episode),
            ("cold_start_prior_lt_5", is_cold_fraud),
            ("established_prior_ge_5", is_estab_fraud),
        ]:
            if mask.sum() == 0:
                continue
            rows = evaluate_cohort(
                cname,
                y_val[mask], probs[mask],
                y_val[is_legit], probs[is_legit],
                n_customers=int(val_meta.loc[mask, "cc_num"].nunique()),
                thresholds=thrs,
            )
            for r in rows:
                r["model"] = model_name
            all_rows.extend(rows)

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(out_dir / "phase_b_first_vs_subsequent_fraud.csv", index=False)

    print("\n=== hist_gb_balanced — First vs Subsequent Fraud (t=0.93) ===")
    b93 = res_df[(res_df["model"] == "hist_gb_balanced") & (res_df["threshold"] == 0.93)]
    print(b93[["cohort", "fraud_tx", "unique_customers", "tp", "fn", "recall", "precision_vs_all_legit", "f1_vs_all_legit", "pr_auc_vs_all_legit", "score_p10", "score_median", "score_p90"]].to_string(index=False))

    print("\n=== hist_gb_unweighted — First vs Subsequent Fraud (t=0.50) ===")
    u50 = res_df[(res_df["model"] == "hist_gb_unweighted") & (res_df["threshold"] == 0.50)]
    print(u50[["cohort", "fraud_tx", "unique_customers", "tp", "fn", "recall", "precision_vs_all_legit", "f1_vs_all_legit", "pr_auc_vs_all_legit", "score_p10", "score_median", "score_p90"]].to_string(index=False))

    # Plot: Recall comparison + Score distribution (First-in-episode vs Subsequent-in-episode)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    cohorts_plot = ["first_ever_global", "first_in_episode_7d", "first_observed_in_val", "subsequent_in_episode_7d", "all_fraud"]
    sub_b = b93.set_index("cohort").reindex(cohorts_plot)
    sub_u = u50.set_index("cohort").reindex(cohorts_plot)
    x = np.arange(len(cohorts_plot))
    w = 0.36
    axes[0].bar(x - w / 2, sub_b["recall"], w, label="hist_gb_balanced (t=0.93)", color="#2b6cb0")
    axes[0].bar(x + w / 2, sub_u["recall"], w, label="hist_gb_unweighted (t=0.50)", color="#dd6b20")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["First Ever\n(Global)", "First in\nEpisode (7d)", "First Obs.\nin Val", "Subsequent\nin Episode", "All\nFraud"], fontsize=8.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall")
    axes[0].set_title("Fraud Recall: First-in-Burst vs Subsequent (Validation)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Score distribution for balanced model
    axes[1].hist(p_bal[is_first_in_episode], bins=40, density=True, alpha=0.6, label=f"First-in-episode (n={int(is_first_in_episode.sum())})", color="#e53e3e")
    axes[1].hist(p_bal[is_subseq_in_episode], bins=40, density=True, alpha=0.55, label=f"Subsequent burst (n={int(is_subseq_in_episode.sum())})", color="#3182ce")
    axes[1].axvline(0.93, color="black", ls="--", lw=1.4, label="t=0.93")
    axes[1].set_title("Predicted Raw Score Distribution (hist_gb_balanced)")
    axes[1].set_xlabel("Raw Score")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "gen_phase_b_first_vs_subsequent.png", dpi=150)
    plt.close()

    with open(out_dir / "phase_b_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"inter_fraud_gap_train": gap_summary, "episode_gap_hours": EPISODE_GAP_HOURS, "cohort_sizes": cohort_sizes}, fh, indent=2)


if __name__ == "__main__":
    main()
