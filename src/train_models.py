"""Step 2.16 & 2.17: Train baseline & boosting fraud detection models and compare on validation."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import check_resources, load_config, resolve_path
from src.data_loader import load_preprocessed_arrays
from src.evaluate import (
    compute_binary_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_pr_curves,
    plot_roc_curves,
)


def _predict_proba_safe(model: Any, X: np.ndarray, clip_abs: float | None = None) -> np.ndarray:
    """Predict positive-class probabilities in memory-safe batches."""
    if clip_abs is not None:
        X = np.clip(X, -clip_abs, clip_abs)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -50, 50)))
    else:
        probs = model.predict(X).astype(np.float64)
    return probs.astype(np.float64)


def _build_undersampled_indices(y: np.ndarray, neg_per_pos: int = 10, seed: int = 42) -> np.ndarray:
    """Create balanced/controlled undersampled index array from TRAINING labels only."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_neg = min(len(neg_idx), len(pos_idx) * neg_per_pos)
    sampled_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    combined = np.concatenate([pos_idx, sampled_neg])
    rng.shuffle(combined)
    return combined


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    target_col = cfg["project"]["target_col"]
    mcfg = cfg["models"]

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    val_probs_dir = models_dir / "val_probs"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    val_probs_dir.mkdir(parents=True, exist_ok=True)

    check_resources("before loading train", cfg["resources"]["disk_safety_reserve_gb"])

    print("Loading training partition into pre-allocated float32 array...")
    t0 = time.perf_counter()
    X_train, y_train, feature_names = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["train_preprocessed"]),
        target_col=target_col,
        chunksize=50000,
    )
    print(f"Loaded X_train={X_train.shape} ({X_train.nbytes/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s")

    print("Loading validation partition into pre-allocated float32 array...")
    t0 = time.perf_counter()
    X_val, y_val, _ = load_preprocessed_arrays(
        resolve_path(cfg["paths"]["val_preprocessed"]),
        target_col=target_col,
        chunksize=50000,
        feature_columns=feature_names,
    )
    print(f"Loaded X_val={X_val.shape} ({X_val.nbytes/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s")
    check_resources("after loading train+val", cfg["resources"]["disk_safety_reserve_gb"])

    # Precompute clipped view only when linear models need it (release afterward)
    clip_abs = float(mcfg["logistic_regression"]["clip_abs"])

    candidates: list[dict[str, Any]] = [
        {
            "name": "dummy_most_frequent",
            "model": DummyClassifier(strategy=mcfg["dummy"]["strategy"]),
            "use_clip": False,
            "undersample_ratio": None,
            "params": {"strategy": mcfg["dummy"]["strategy"]},
            "notes": "Baseline demonstrating why accuracy is misleading under 0.58% fraud rate.",
        },
        {
            "name": "logistic_regression_balanced",
            "model": LogisticRegression(
                C=mcfg["logistic_regression"]["C"],
                max_iter=mcfg["logistic_regression"]["max_iter"],
                solver=mcfg["logistic_regression"]["solver"],
                class_weight=mcfg["logistic_regression"]["class_weight"],
                random_state=seed,
            ),
            "use_clip": True,
            "undersample_ratio": None,
            "params": dict(mcfg["logistic_regression"]),
            "notes": f"Interpretable linear baseline; inputs clipped to [-{clip_abs}, {clip_abs}] to stabilize RobustScaler outliers.",
        },
        {
            "name": "logistic_regression_undersampled_1to10",
            "model": LogisticRegression(
                C=mcfg["logistic_regression"]["C"],
                max_iter=mcfg["logistic_regression"]["max_iter"],
                solver=mcfg["logistic_regression"]["solver"],
                class_weight=None,
                random_state=seed,
            ),
            "use_clip": True,
            "undersample_ratio": 10,
            "params": {**mcfg["logistic_regression"], "class_weight": None, "undersample_neg_per_pos": 10},
            "notes": "Imbalance strategy comparison: 1:10 fraud:legit undersampling on TRAINING data only.",
        },
        {
            "name": "sgd_logistic_balanced",
            "model": SGDClassifier(
                loss="log_loss",
                alpha=mcfg["sgd_logistic"]["alpha"],
                max_iter=mcfg["sgd_logistic"]["max_iter"],
                class_weight=mcfg["sgd_logistic"]["class_weight"],
                random_state=seed,
            ),
            "use_clip": True,
            "undersample_ratio": None,
            "params": dict(mcfg["sgd_logistic"]),
            "notes": "Resource-light linear SGD classifier with log-loss.",
        },
        {
            "name": "decision_tree_balanced",
            "model": DecisionTreeClassifier(
                max_depth=mcfg["decision_tree"]["max_depth"],
                min_samples_leaf=mcfg["decision_tree"]["min_samples_leaf"],
                class_weight=mcfg["decision_tree"]["class_weight"],
                random_state=seed,
            ),
            "use_clip": False,
            "undersample_ratio": None,
            "params": dict(mcfg["decision_tree"]),
            "notes": "Interpretable single tree with controlled depth and leaf size.",
        },
        {
            "name": "random_forest_balanced",
            "model": RandomForestClassifier(
                n_estimators=mcfg["random_forest"]["n_estimators"],
                max_depth=mcfg["random_forest"]["max_depth"],
                min_samples_leaf=mcfg["random_forest"]["min_samples_leaf"],
                max_samples=mcfg["random_forest"]["max_samples"],
                max_features=mcfg["random_forest"]["max_features"],
                class_weight=mcfg["random_forest"]["class_weight"],
                n_jobs=mcfg["random_forest"]["n_jobs"],
                random_state=seed,
            ),
            "use_clip": False,
            "undersample_ratio": None,
            "params": dict(mcfg["random_forest"]),
            "notes": "Memory-controlled Random Forest (max_samples=0.4, max_depth=14, n_jobs=2).",
        },
        {
            "name": "hist_gb_balanced",
            "model": HistGradientBoostingClassifier(
                max_iter=mcfg["hist_gradient_boosting"]["max_iter"],
                learning_rate=mcfg["hist_gradient_boosting"]["learning_rate"],
                max_leaf_nodes=mcfg["hist_gradient_boosting"]["max_leaf_nodes"],
                max_depth=mcfg["hist_gradient_boosting"]["max_depth"],
                min_samples_leaf=mcfg["hist_gradient_boosting"]["min_samples_leaf"],
                l2_regularization=mcfg["hist_gradient_boosting"]["l2_regularization"],
                class_weight=mcfg["hist_gradient_boosting"]["class_weight"],
                early_stopping=mcfg["hist_gradient_boosting"]["early_stopping"],
                validation_fraction=mcfg["hist_gradient_boosting"]["validation_fraction"],
                n_iter_no_change=mcfg["hist_gradient_boosting"]["n_iter_no_change"],
                random_state=seed,
            ),
            "use_clip": False,
            "undersample_ratio": None,
            "params": dict(mcfg["hist_gradient_boosting"]),
            "notes": "Histogram-based gradient boosting (built-in sklearn, native float32, CPU-optimized) with balanced class weights.",
        },
        {
            "name": "hist_gb_unweighted",
            "model": HistGradientBoostingClassifier(
                max_iter=mcfg["hist_gradient_boosting_unweighted"]["max_iter"],
                learning_rate=mcfg["hist_gradient_boosting_unweighted"]["learning_rate"],
                max_leaf_nodes=mcfg["hist_gradient_boosting_unweighted"]["max_leaf_nodes"],
                max_depth=mcfg["hist_gradient_boosting_unweighted"]["max_depth"],
                min_samples_leaf=mcfg["hist_gradient_boosting_unweighted"]["min_samples_leaf"],
                l2_regularization=mcfg["hist_gradient_boosting_unweighted"]["l2_regularization"],
                class_weight=None,
                early_stopping=mcfg["hist_gradient_boosting_unweighted"]["early_stopping"],
                validation_fraction=mcfg["hist_gradient_boosting_unweighted"]["validation_fraction"],
                n_iter_no_change=mcfg["hist_gradient_boosting_unweighted"]["n_iter_no_change"],
                random_state=seed,
            ),
            "use_clip": False,
            "undersample_ratio": None,
            "params": dict(mcfg["hist_gradient_boosting_unweighted"]),
            "notes": "Unweighted HistGradientBoosting (better calibrated probabilities; pair with threshold optimization).",
        },
    ]

    results: list[dict[str, Any]] = []
    val_probs_map: dict[str, np.ndarray] = {}
    experiment_records: list[dict[str, Any]] = []

    for cand in candidates:
        name = cand["name"]
        model = cand["model"]
        use_clip = cand["use_clip"]
        us_ratio = cand["undersample_ratio"]

        print(f"\n--- Training: {name} ---")
        ram_before = psutil.virtual_memory().available / 1e9
        t_fit_start = time.perf_counter()

        if us_ratio is not None:
            idx = _build_undersampled_indices(y_train, neg_per_pos=us_ratio, seed=seed)
            X_fit = np.clip(X_train[idx], -clip_abs, clip_abs) if use_clip else X_train[idx]
            y_fit = y_train[idx]
            train_n = len(idx)
        else:
            X_fit = np.clip(X_train, -clip_abs, clip_abs) if use_clip else X_train
            y_fit = y_train
            train_n = len(y_train)

        model.fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - t_fit_start
        ram_after = psutil.virtual_memory().available / 1e9

        if us_ratio is not None or use_clip:
            del X_fit
            gc.collect()

        t_pred_start = time.perf_counter()
        probs = _predict_proba_safe(model, X_val, clip_abs=clip_abs if use_clip else None)
        pred_seconds = time.perf_counter() - t_pred_start

        metrics = compute_binary_metrics(y_val, probs, threshold=0.5, model_name=name)
        metrics["fit_seconds"] = round(fit_seconds, 2)
        metrics["pred_seconds"] = round(pred_seconds, 2)
        metrics["train_rows_used"] = int(train_n)
        metrics["ram_avail_before_gb"] = round(ram_before, 2)
        metrics["ram_avail_after_gb"] = round(ram_after, 2)
        metrics["n_iter_actual"] = int(getattr(model, "n_iter_", -1)) if np.isscalar(getattr(model, "n_iter_", -1)) else int(np.max(getattr(model, "n_iter_")))

        results.append(metrics)
        val_probs_map[name] = probs
        np.save(val_probs_dir / f"{name}_val_probs.npy", probs.astype(np.float32))

        model_path = models_dir / f"{name}.joblib"
        joblib.dump(
            {
                "model": model,
                "name": name,
                "clip_abs": clip_abs if use_clip else None,
                "feature_names": feature_names,
                "params": cand["params"],
                "random_seed": seed,
            },
            model_path,
            compress=3,
        )
        size_mb = model_path.stat().st_size / (1024 * 1024)

        print(
            f"PR-AUC={metrics['pr_auc']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} | "
            f"F1={metrics['f1']:.4f} | P={metrics['precision']:.4f} | R={metrics['recall']:.4f} | "
            f"MCC={metrics['mcc']:.4f} | Acc={metrics['accuracy']:.4f} | "
            f"fit={fit_seconds:.1f}s | pred={pred_seconds:.2f}s | saved={size_mb:.2f} MB"
        )

        experiment_records.append(
            {
                **metrics,
                "clip_abs": clip_abs if use_clip else None,
                "undersample_neg_per_pos": us_ratio,
                "params": cand["params"],
                "notes": cand["notes"],
                "model_file": model_path.name,
                "model_size_mb": round(size_mb, 3),
            }
        )
        gc.collect()

    # Save comparison CSV & JSON
    comp_df = pd.DataFrame(results).sort_values(["pr_auc", "f1", "roc_auc"], ascending=False).reset_index(drop=True)
    comp_csv = reports_dir / "step_2_16_model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    with open(reports_dir / "step_2_16_experiment_records.json", "w", encoding="utf-8") as fh:
        json.dump(experiment_records, fh, indent=2)

    # Save plots
    plot_pr_curves(y_val, val_probs_map, figures_dir / "val_pr_curves.png")
    plot_roc_curves(y_val, val_probs_map, figures_dir / "val_roc_curves.png")
    plot_model_comparison(comp_df, figures_dir / "val_model_comparison.png")

    # Save confusion matrix for Dummy + top 2 real models
    plot_confusion_matrix(
        y_val,
        (val_probs_map["dummy_most_frequent"] >= 0.5).astype(np.int8),
        figures_dir / "val_cm_dummy.png",
        title="Confusion Matrix: DummyClassifier (Validation)",
    )
    winner_name = str(comp_df.iloc[0]["model"])
    runner_up_name = str(comp_df.iloc[1]["model"])
    for rank_name, fname in [(winner_name, "val_cm_winner_t05.png"), (runner_up_name, "val_cm_runner_up_t05.png")]:
        plot_confusion_matrix(
            y_val,
            (val_probs_map[rank_name] >= 0.5).astype(np.int8),
            figures_dir / fname,
            title=f"Confusion Matrix: {rank_name} (Validation, t=0.50)",
        )

    # Copy winner to final_model.joblib (threshold will be added by threshold_analysis.py)
    winner_bundle = joblib.load(models_dir / f"{winner_name}.joblib")
    joblib.dump(winner_bundle, models_dir / "final_model.joblib", compress=3)

    metadata = {
        "selected_model": winner_name,
        "selection_criterion": "Highest validation PR-AUC (tie-broken by F1, ROC-AUC)",
        "validation_metrics_at_050": comp_df.iloc[0].to_dict(),
        "runner_up_model": runner_up_name,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "clip_abs": winner_bundle["clip_abs"],
        "random_seed": seed,
        "train_rows": int(len(y_train)),
        "train_fraud": int(y_train.sum()),
        "val_rows": int(len(y_val)),
        "val_fraud": int(y_val.sum()),
        "decision_threshold": None,
        "risk_tiers": dict(cfg["risk_tiers"]),
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    # Save y_val once for fast downstream threshold/explainability scripts
    np.save(val_probs_dir / "y_val.npy", y_val)

    print("\n=== MODEL COMPARISON (sorted by PR-AUC) ===")
    cols_show = ["model", "pr_auc", "roc_auc", "f1", "f2", "precision", "recall", "mcc", "accuracy", "fit_seconds"]
    print(comp_df[cols_show].to_string(index=False))
    print(f"\nSelected model: {winner_name} (saved to models/final_model.joblib)")


if __name__ == "__main__":
    main()
