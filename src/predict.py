"""Reusable transaction fraud-risk prediction workflow (calibrated, cold-start aware)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.explainability import map_feature_to_business_label
from src.preprocessing import FraudPreprocessor


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


@dataclass
class PredictionResult:
    calibrated_probability: float
    raw_uncalibrated_score: float
    predicted_label: int
    predicted_class: str
    risk_category: str
    recommended_action: str
    decision_threshold: float
    model_route: str
    is_cold_start: bool
    history_availability: str
    missing_history_fields: list[str]
    top_contributing_signals: list[dict[str, Any]]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FraudRiskScorer:
    """Loads saved calibrated blend + preprocessing artifacts for standalone inference."""

    def __init__(self, config_path: Path | str | None = None):
        self.cfg = load_config(config_path)
        models_dir = resolve_path(self.cfg["paths"]["models_dir"])
        reports_dir = resolve_path(self.cfg["paths"]["reports_dir"])

        imp_bundle_path = models_dir / "improved_calibrated_bundle.joblib"
        imp_meta_path = models_dir / "improved_model_metadata.json"

        self.use_improved = imp_bundle_path.exists() and imp_meta_path.exists()
        if self.use_improved:
            self.metadata: dict[str, Any] = json.loads(imp_meta_path.read_text(encoding="utf-8"))
            self.bundle: dict[str, Any] = joblib.load(imp_bundle_path)
            self.model_name = f"improved_{self.bundle['strategy']}"
            self.threshold = float(self.bundle["decision_threshold"])
            self.risk_tiers = dict(self.bundle["risk_tiers"])
        else:
            self.metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
            self.bundle = joblib.load(models_dir / "final_model.joblib")
            self.model_name = self.bundle["name"]
            self.threshold = float(self.metadata["decision_threshold"] or 0.5)
            self.risk_tiers = self.metadata.get("risk_tiers", {"low_max": 0.3, "medium_max": 0.7})

        schema_path = resolve_path(self.cfg["paths"]["feature_schema"])
        artifacts_path = resolve_path(self.cfg["paths"]["preprocessing_artifacts"])
        deploy_dir = models_dir / "deployment"
        if not schema_path.exists() and (deploy_dir / "model_feature_schema.json").exists():
            schema_path = deploy_dir / "model_feature_schema.json"
        if not artifacts_path.exists() and (deploy_dir / "preprocessing_artifacts.joblib").exists():
            artifacts_path = deploy_dir / "preprocessing_artifacts.joblib"

        self.preprocessor = FraudPreprocessor(
            schema_path=schema_path,
            artifacts_path=artifacts_path,
        )
        self.feature_names = self.preprocessor.get_feature_names()
        self.category_mapping = self.preprocessor.category_mapping

        perm_path = reports_dir / "step_2_19_permutation_importance.csv"
        if perm_path.exists():
            perm_df = pd.read_csv(perm_path)
            self.importance_weights = dict(zip(perm_df["feature"], np.maximum(perm_df["importance_mean"], 0.0)))
        else:
            self.importance_weights = {f: 1.0 for f in self.feature_names}

    def _classify_risk(self, prob: float) -> tuple[str, str]:
        low_max = float(self.risk_tiers["low_max"])
        med_max = float(self.risk_tiers["medium_max"])
        if prob < low_max:
            return "Low Risk", "Auto-approve / standard logging"
        if prob < med_max:
            return "Medium Risk", "Secondary verification / analyst watchlist"
        return "High Risk", "Flag for fraud analyst review / step-up check"

    def build_features_from_transaction(
        self,
        tx: dict[str, Any],
        customer_history: dict[str, Any] | None = None,
        merchant_history: dict[str, Any] | None = None,
    ) -> tuple[pd.DataFrame, list[str], bool, str]:
        """Derive model-ready raw features strictly from prior-only history (never fabricates history)."""
        if "is_fraud" in tx:
            tx = {k: v for k, v in tx.items() if k != "is_fraud"}

        missing_history: list[str] = []
        row: dict[str, Any] = {}

        amt = float(tx["amt"])
        ts = pd.to_datetime(tx["trans_date_trans_time"])
        row["amt"] = amt
        row["amt_log1p"] = math.log1p(max(amt, 0.0))
        row["city_pop"] = float(tx.get("city_pop", np.nan))
        row["category"] = tx.get("category", None)

        hour = ts.hour
        dow = ts.day_of_week
        row["transaction_hour"] = float(hour)
        row["transaction_day"] = float(ts.day)
        row["transaction_month"] = float(ts.month)
        row["transaction_day_of_week"] = float(dow)
        row["is_weekend"] = 1.0 if dow >= 5 else 0.0
        row["transaction_hour_sin"] = math.sin(2 * math.pi * hour / 24.0)
        row["transaction_hour_cos"] = math.cos(2 * math.pi * hour / 24.0)
        row["day_of_week_sin"] = math.sin(2 * math.pi * dow / 7.0)
        row["day_of_week_cos"] = math.cos(2 * math.pi * dow / 7.0)

        if all(k in tx and tx[k] is not None for k in ("lat", "long", "merch_lat", "merch_long")):
            row["customer_to_merchant_distance_km"] = _haversine_km(
                float(tx["lat"]), float(tx["long"]), float(tx["merch_lat"]), float(tx["merch_long"])
            )
        else:
            row["customer_to_merchant_distance_km"] = np.nan
            missing_history.append("customer_to_merchant_distance_km")

        c_cnt = 0
        if customer_history:
            c_cnt = int(customer_history.get("prior_count", 0))
            c_avg = customer_history.get("prior_avg_amount", np.nan)
            row["customer_prior_transaction_count"] = c_cnt
            row["customer_prior_total_value"] = customer_history.get("prior_total_value", np.nan)
            row["customer_prior_avg_amount"] = c_avg
            row["customer_prior_std_amount"] = customer_history.get("prior_std_amount", np.nan)
            row["customer_hours_since_last_activity"] = customer_history.get("hours_since_last_activity", np.nan)
            row["customer_amount_deviation"] = (amt - c_avg) if pd.notna(c_avg) else np.nan
            row["customer_amount_ratio"] = (amt / c_avg) if (pd.notna(c_avg) and c_avg > 0) else np.nan

            p5 = customer_history.get("prev5_amounts", [])
            row["customer_prev5_count"] = len(p5)
            if p5:
                p5_mean = float(np.mean(p5))
                row["customer_prev5_amt_mean"] = p5_mean
                row["customer_prev5_amt_std"] = float(np.std(p5, ddof=1)) if len(p5) >= 2 else np.nan
                row["customer_prev5_amt_max"] = float(np.max(p5))
                row["customer_prev5_amt_min"] = float(np.min(p5))
                row["customer_amt_minus_prev5_mean"] = amt - p5_mean
                row["customer_amt_vs_prev5_mean_ratio"] = (amt / p5_mean) if p5_mean > 0 else np.nan
            else:
                missing_history.append("customer_prev5_history")

            if (
                customer_history.get("last_merch_lat") is not None
                and customer_history.get("last_merch_long") is not None
                and customer_history.get("hours_since_last_activity")
                and tx.get("merch_lat") is not None
                and tx.get("merch_long") is not None
            ):
                dist = _haversine_km(
                    float(customer_history["last_merch_lat"]),
                    float(customer_history["last_merch_long"]),
                    float(tx["merch_lat"]),
                    float(tx["merch_long"]),
                )
                hrs = float(customer_history["hours_since_last_activity"])
                row["distance_between_transactions_km"] = dist
                row["geo_velocity_kmh"] = dist / hrs if hrs > 0 else np.nan
                row["geo_velocity_ambiguous"] = 0.0
            else:
                row["geo_velocity_ambiguous"] = 0.0
                missing_history.append("geo_velocity_history")
        else:
            row["customer_prior_transaction_count"] = 0
            row["customer_prior_total_value"] = 0.0
            row["customer_prev5_count"] = 0
            row["geo_velocity_ambiguous"] = 0.0
            missing_history.extend(["customer_prior_history", "customer_prev5_history", "geo_velocity_history"])

        if merchant_history:
            m_avg = merchant_history.get("prior_avg_amount", np.nan)
            row["merchant_prior_transaction_count"] = int(merchant_history.get("prior_count", 0))
            row["merchant_prior_total_value"] = merchant_history.get("prior_total_value", np.nan)
            row["merchant_prior_avg_amount"] = m_avg
            row["merchant_prior_std_amount"] = merchant_history.get("prior_std_amount", np.nan)
            row["merchant_hours_since_last_activity"] = merchant_history.get("hours_since_last_activity", np.nan)
            row["merchant_amount_deviation"] = (amt - m_avg) if pd.notna(m_avg) else np.nan
            row["merchant_amount_ratio"] = (amt / m_avg) if (pd.notna(m_avg) and m_avg > 0) else np.nan

            mp5 = merchant_history.get("prev5_amounts", [])
            row["merchant_prev5_count"] = len(mp5)
            if mp5:
                mp5_mean = float(np.mean(mp5))
                row["merchant_prev5_amt_mean"] = mp5_mean
                row["merchant_prev5_amt_std"] = float(np.std(mp5, ddof=1)) if len(mp5) >= 2 else np.nan
                row["merchant_prev5_amt_max"] = float(np.max(mp5))
                row["merchant_prev5_amt_min"] = float(np.min(mp5))
                row["merchant_amt_minus_prev5_mean"] = amt - mp5_mean
                row["merchant_amt_vs_prev5_mean_ratio"] = (amt / mp5_mean) if mp5_mean > 0 else np.nan
            else:
                missing_history.append("merchant_prev5_history")
        else:
            row["merchant_prior_transaction_count"] = 0
            row["merchant_prior_total_value"] = 0.0
            row["merchant_prev5_count"] = 0
            missing_history.extend(["merchant_prior_history", "merchant_prev5_history"])

        is_cold_start = c_cnt < 5
        if customer_history and merchant_history and not missing_history:
            hist_status = "full"
        elif customer_history or merchant_history:
            hist_status = "partial"
        else:
            hist_status = "none"

        return pd.DataFrame([row]), sorted(set(missing_history)), is_cold_start, hist_status

    def _explain_vector(self, x_scaled: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        signals = []
        for idx, fname in enumerate(self.feature_names):
            w = float(self.importance_weights.get(fname, 0.0))
            if w <= 0:
                continue
            z = float(x_scaled[idx])
            if fname.startswith("category__") and z == 0.0:
                continue
            signals.append(
                {
                    "feature": fname,
                    "business_label": map_feature_to_business_label(fname, self.category_mapping),
                    "scaled_value": round(z, 3),
                    "importance_weight": round(w, 4),
                    "impact_proxy": round(abs(z) * w, 4),
                }
            )
        signals.sort(key=lambda s: s["impact_proxy"], reverse=True)
        return signals[:top_k]

    def predict_transaction(
        self,
        tx: dict[str, Any],
        customer_history: dict[str, Any] | None = None,
        merchant_history: dict[str, Any] | None = None,
    ) -> PredictionResult:
        raw_df, missing_history, is_cold_start, hist_status = self.build_features_from_transaction(
            tx, customer_history, merchant_history
        )
        X = self.preprocessor.transform_raw_features(raw_df)

        if self.use_improved:
            p_bal_raw = self.bundle["model_balanced"].predict_proba(X)[:, 1]
            p_bal_platt = self.bundle["platt_bal"].predict_proba(_safe_logit(p_bal_raw))[:, 1]
            p_unw = self.bundle["model_unweighted"].predict_proba(X)[:, 1]
            p_early = self.bundle["model_early"].predict_proba(X[:, self.bundle["early_feature_indices"]])[:, 1]

            raw_score = float(p_bal_raw[0])
            if is_cold_start:
                # Route cold-start customers to the early-detection model (excludes raw volume counts
                # and rolling prev-5 to avoid Sparkov's prior_count<5 generator artifact!)
                cal_prob = float(p_early[0])
                route = "early_detection_no_prev5 (cold-start route)"
            else:
                cal_prob = float(0.40 * p_bal_platt[0] + 0.40 * p_unw[0] + 0.20 * p_early[0])
                route = "blend_with_early_detection (history-aware route)"
        else:
            raw_score = float(self.bundle["model"].predict_proba(X)[0, 1])
            cal_prob = raw_score
            route = self.model_name

        pred_label = int(cal_prob >= self.threshold)
        risk_cat, action = self._classify_risk(cal_prob)
        signals = self._explain_vector(X[0], top_k=5)

        top_desc = "; ".join(
            f"{s['business_label']} (scaled {s['scaled_value']:+.2f})" for s in signals[:3]
        ) or "No dominant deviation signals identified"
        missing_note = (
            f" Missing history imputed with training medians: {', '.join(missing_history)}."
            if missing_history
            else ""
        )
        explanation = (
            f"Assigned {risk_cat} — calibrated fraud probability {cal_prob*100:.2f}% "
            f"(raw uncalibrated balanced score {raw_score*100:.2f}%; threshold {self.threshold*100:.1f}%; route: {route}). "
            f"Key drivers: {top_desc}.{missing_note}"
        )

        return PredictionResult(
            calibrated_probability=round(cal_prob, 6),
            raw_uncalibrated_score=round(raw_score, 6),
            predicted_label=pred_label,
            predicted_class="Fraudulent" if pred_label == 1 else "Legitimate",
            risk_category=risk_cat,
            recommended_action=action,
            decision_threshold=round(self.threshold, 4),
            model_route=route,
            is_cold_start=is_cold_start,
            history_availability=hist_status,
            missing_history_fields=missing_history,
            top_contributing_signals=signals,
            explanation=explanation,
        )


def run_smoke_test() -> None:
    scorer = FraudRiskScorer()
    print(f"Loaded FraudRiskScorer | model={scorer.model_name} | threshold={scorer.threshold:.4f}")

    samples = [
        (
            "Sample 1 - Routine Grocery Tx (Established)",
            {
                "amt": 42.50, "trans_date_trans_time": "2020-07-15 14:20:00",
                "category": "grocery_pos", "city_pop": 12000,
                "lat": 36.07, "long": -81.17, "merch_lat": 36.12, "merch_long": -81.10,
            },
            {
                "prior_count": 45, "prior_total_value": 2400.0, "prior_avg_amount": 53.33,
                "prior_std_amount": 32.10, "hours_since_last_activity": 18.5,
                "prev5_amounts": [48.0, 61.2, 35.5, 50.0, 44.8],
                "last_merch_lat": 36.09, "last_merch_long": -81.15,
            },
            {
                "prior_count": 120, "prior_total_value": 7800.0, "prior_avg_amount": 65.0,
                "prior_std_amount": 40.0, "hours_since_last_activity": 2.1,
                "prev5_amounts": [55.0, 72.3, 61.0, 49.5, 80.2],
            },
        ),
        (
            "Sample 2 - Late-Night Online Spike (Established)",
            {
                "amt": 985.00, "trans_date_trans_time": "2020-07-15 23:45:00",
                "category": "shopping_net", "city_pop": 3500,
                "lat": 36.07, "long": -81.17, "merch_lat": 36.95, "merch_long": -80.20,
            },
            {
                "prior_count": 45, "prior_total_value": 2400.0, "prior_avg_amount": 53.33,
                "prior_std_amount": 32.10, "hours_since_last_activity": 0.15,
                "prev5_amounts": [22.0, 38.0, 19.5, 45.0, 29.0],
                "last_merch_lat": 36.08, "last_merch_long": -81.16,
            },
            {
                "prior_count": 80, "prior_total_value": 12000.0, "prior_avg_amount": 150.0,
                "prior_std_amount": 110.0, "hours_since_last_activity": 0.4,
                "prev5_amounts": [85.0, 120.0, 99.0, 140.0, 115.0],
            },
        ),
        (
            "Sample 3 - Cold-Start (No Prior History -> Early Detection Route)",
            {"amt": 125.00, "trans_date_trans_time": "2020-07-16 10:15:00", "category": "gas_transport", "city_pop": 8000},
            None,
            None,
        ),
    ]
    for title, tx, ch, mh in samples:
        print(f"\n[{title}]")
        print(json.dumps(scorer.predict_transaction(tx, ch, mh).to_dict(), indent=2))


if __name__ == "__main__":
    run_smoke_test()
