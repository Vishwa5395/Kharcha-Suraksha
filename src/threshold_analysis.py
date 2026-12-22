"""Step 2.18: Validation decision-threshold optimization and risk-tier classification."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, fbeta_score, precision_score, recall_score

from src.config import load_config, resolve_path
from src.evaluate import plot_confusion_matrix


def sweep_thresholds(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": round(float(t), 4),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "alerts_total": int(tp + fp),
                "alert_rate_pct": float((tp + fp) / len(y_true) * 100),
                "fpr_pct": float(fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    val_probs_dir = models_dir / "val_probs"

    metadata_path = models_dir / "model_metadata.json"
    with open(metadata_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    winner = metadata["selected_model"]
    runner_up = metadata["runner_up_model"]

    y_val = np.load(val_probs_dir / "y_val.npy")
    probs_winner = np.load(val_probs_dir / f"{winner}_val_probs.npy")
    probs_runner = np.load(val_probs_dir / f"{runner_up}_val_probs.npy")

    thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 99),
                np.array([0.005, 0.02, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]),
            ]
        )
    )

    df_win = sweep_thresholds(y_val, probs_winner, thresholds)
    df_win.to_csv(reports_dir / "step_2_18_threshold_analysis.csv", index=False)

    df_run = sweep_thresholds(y_val, probs_runner, thresholds)
    df_run.to_csv(reports_dir / "step_2_18_threshold_analysis_runner_up.csv", index=False)

    # Identify key operating points (no invented business cost matrix!)
    best_f1_row = df_win.loc[df_win["f1"].idxmax()]
    best_f2_row = df_win.loc[df_win["f2"].idxmax()]
    high_prec_candidates = df_win[df_win["precision"] >= 0.85]
    high_prec_row = high_prec_candidates.loc[high_prec_candidates["recall"].idxmax()] if not high_prec_candidates.empty else best_f1_row
    high_rec_candidates = df_win[df_win["recall"] >= 0.90]
    high_rec_row = high_rec_candidates.loc[high_rec_candidates["precision"].idxmax()] if not high_rec_candidates.empty else best_f2_row

    operating_points = pd.DataFrame(
        [
            {"operating_point": "High Recall (Recall >= 0.90)", **high_rec_row.to_dict()},
            {"operating_point": "Best F2 (Recall-weighted)", **best_f2_row.to_dict()},
            {"operating_point": "Best F1 (Balanced — Selected)", **best_f1_row.to_dict()},
            {"operating_point": "High Precision (Precision >= 0.85)", **high_prec_row.to_dict()},
            {"operating_point": "Default (t = 0.50)", **df_win.loc[(df_win["threshold"] - 0.50).abs().idxmin()].to_dict()},
        ]
    )
    operating_points.to_csv(reports_dir / "step_2_18_operating_points.csv", index=False)

    selected_threshold = float(best_f1_row["threshold"])

    # Define risk tiers relative to calibrated model output probability
    # Low: < min(0.30, selected_threshold * 0.5), Medium: between Low and High, High: >= selected_threshold
    low_max = round(float(max(0.05, min(0.30, selected_threshold * 0.5))), 2)
    medium_max = round(selected_threshold, 2)
    if medium_max <= low_max:
        low_max = round(max(0.02, medium_max * 0.5), 2)

    risk_tiers = {
        "low": {"range": f"[0.00, {low_max:.2f})", "max_exclusive": low_max, "action": "Auto-approve / standard logging"},
        "medium": {"range": f"[{low_max:.2f}, {medium_max:.2f})", "min_inclusive": low_max, "max_exclusive": medium_max, "action": "Secondary verification / analyst watchlist"},
        "high": {"range": f"[{medium_max:.2f}, 1.00]", "min_inclusive": medium_max, "action": "Flag for fraud analyst review / step-up check"},
    }

    # Plot threshold trade-off
    plt.figure(figsize=(9, 5.5))
    plt.plot(df_win["threshold"], df_win["precision"], label="Precision", lw=2)
    plt.plot(df_win["threshold"], df_win["recall"], label="Recall", lw=2)
    plt.plot(df_win["threshold"], df_win["f1"], label="F1-score", lw=2.2)
    plt.plot(df_win["threshold"], df_win["f2"], label="F2-score", lw=1.8, ls="--")
    plt.axvline(selected_threshold, color="red", ls=":", lw=1.8, label=f"Selected (Best F1) = {selected_threshold:.2f}")
    plt.axvline(0.5, color="gray", ls="--", lw=1.2, label="Default = 0.50")
    plt.title(f"Threshold Optimization Trade-offs — {winner} (Validation Partition)")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "val_threshold_tradeoffs.png", dpi=150)
    plt.close()

    # Plot confusion matrix at selected threshold
    plot_confusion_matrix(
        y_val,
        (probs_winner >= selected_threshold).astype(np.int8),
        figures_dir / "val_cm_winner_optimal.png",
        title=f"Confusion Matrix: {winner} (Validation, t={selected_threshold:.2f})",
    )

    # Update model_metadata.json
    metadata["decision_threshold"] = selected_threshold
    metadata["threshold_selection_criterion"] = "Maximizes validation F1-score (balanced precision/recall without invented cost matrix)"
    metadata["validation_metrics_at_optimal_threshold"] = best_f1_row.to_dict()
    metadata["risk_tiers_detailed"] = risk_tiers
    metadata["risk_tiers"] = {"low_max": low_max, "medium_max": medium_max}
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"=== OPERATING POINTS FOR {winner} (Validation) ===")
    cols = ["operating_point", "threshold", "precision", "recall", "f1", "f2", "tp", "fp", "fn", "alert_rate_pct"]
    print(operating_points[cols].to_string(index=False))
    print(f"\nSelected threshold: {selected_threshold:.4f}")
    print("Risk tiers:", json.dumps(risk_tiers, indent=2))


if __name__ == "__main__":
    main()
