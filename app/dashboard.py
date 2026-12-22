"""Lightweight Streamlit analyst dashboard for Kharcha-Suraksha (calibrated & raw scores distinguished)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.predict import FraudRiskScorer

st.set_page_config(page_title="Kharcha-Suraksha | Fraud Analytics", layout="wide")


@st.cache_resource
def get_scorer() -> FraudRiskScorer:
    return FraudRiskScorer()


@st.cache_data
def load_reports() -> dict:
    cfg = load_config()
    rdir = resolve_path(cfg["paths"]["reports_dir"])
    gdir = rdir / "generalisation"
    mdir = resolve_path(cfg["paths"]["models_dir"])
    data = {}
    for key, p in [
        ("imp_meta", mdir / "improved_model_metadata.json"),
        ("base_meta", mdir / "baseline_model_metadata.json"),
        ("holdout", rdir / "step_2_20_holdout_evaluation.json"),
    ]:
        if p.exists():
            data[key] = json.loads(p.read_text(encoding="utf-8"))
    for key, p in [
        ("partitions", rdir / "step_2_14_partition_summary.csv"),
        ("comparison", rdir / "step_2_16_model_comparison.csv"),
        ("perm_imp", rdir / "step_2_19_permutation_importance.csv"),
        ("first_vs_sub", gdir / "phase_b_first_vs_subsequent_fraud.csv"),
        ("disjoint", gdir / "phase_c_entity_disjoint_comparison.csv"),
        ("ablation14", gdir / "phase_d_14_ablation_results.csv"),
        ("base_vs_imp", gdir / "phase_h_baseline_vs_improved_holdout.csv"),
        ("monthly_imp", gdir / "phase_g_holdout_monthly_comparison.csv"),
        ("cat_imp", gdir / "phase_g_holdout_category_comparison.csv"),
    ]:
        if p.exists():
            data[key] = pd.read_csv(p)
    return data


def main() -> None:
    st.title("Kharcha-Suraksha — Fraud-Risk Analytics & Reliability Dashboard")
    st.warning("Synthetic Sparkov-style dataset benchmark. Metrics do NOT represent real-world banking fraud rates.")

    reports = load_reports()
    cfg = load_config()
    fdir = resolve_path(cfg["paths"]["figures_dir"])
    imp_meta = reports.get("imp_meta", {})

    tabs = st.tabs([
        "Overview & Before/After",
        "Transaction Risk Scorer",
        "Early Fraud & Entity-Disjoint",
        "Ablations & Calibration",
        "Temporal & Category Holdout",
        "Analyst Downloads",
    ])

    with tabs[0]:
        st.subheader("Improved Calibrated Strategy vs Original Baseline (Untouched Holdout)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Active Strategy", imp_meta.get("strategy", "N/A"))
        c2.metric("Calibrated Threshold", f"{imp_meta.get('decision_threshold', 0):.2f}")
        hm = imp_meta.get("holdout_improved_metrics", {})
        c3.metric("Holdout PR-AUC", f"{hm.get('pr_auc', 0):.4f}")
        c4.metric("10-Bin ECE", f"{hm.get('ece_10bin', 0):.5f}")

        if "base_vs_imp" in reports:
            st.dataframe(reports["base_vs_imp"], use_container_width=True, hide_index=True)
        if (fdir / "gen_phase_h_before_vs_after.png").exists():
            st.image(str(fdir / "gen_phase_h_before_vs_after.png"), caption="Holdout Reliability & Metric Comparison")

    with tabs[1]:
        st.subheader("Interactive Transaction Risk Scorer (Calibrated Probabilities vs Raw Score)")
        scorer = get_scorer()
        categories = sorted(scorer.category_mapping.keys())
        with st.form("tx_form"):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                amt = st.number_input("Amount ($)", min_value=0.01, max_value=50000.0, value=250.0, step=10.0)
                category = st.selectbox("Category", categories, index=categories.index("shopping_net") if "shopping_net" in categories else 0)
                tx_date = st.date_input("Date", pd.to_datetime("2020-07-15").date())
                tx_time = st.time_input("Time", pd.to_datetime("23:30:00").time())
            with col_b:
                city_pop = st.number_input("City Population", min_value=1, value=12000)
                lat = st.number_input("Cardholder Lat", value=36.07, format="%.4f")
                lon = st.number_input("Cardholder Long", value=-81.17, format="%.4f")
                merch_lat = st.number_input("Merchant Lat", value=36.55, format="%.4f")
                merch_long = st.number_input("Merchant Long", value=-80.70, format="%.4f")
            with col_c:
                use_hist = st.checkbox("Provide prior history (uncheck for cold-start route)", value=True)
                c_cnt = st.number_input("Customer Prior Tx Count", min_value=0, value=30)
                c_avg = st.number_input("Customer Prior Avg ($)", min_value=0.01, value=55.0)
                m_avg = st.number_input("Merchant Prior Avg ($)", min_value=0.01, value=80.0)
                c_hrs = st.number_input("Hours Since Last Customer Tx", min_value=0.01, value=0.5)
            submitted = st.form_submit_button("Score Transaction", type="primary")

        if submitted:
            tx = {
                "amt": amt, "trans_date_trans_time": f"{tx_date} {tx_time}",
                "category": category, "city_pop": city_pop,
                "lat": lat, "long": lon, "merch_lat": merch_lat, "merch_long": merch_long,
            }
            ch = (
                {
                    "prior_count": c_cnt, "prior_total_value": c_avg * max(c_cnt, 1),
                    "prior_avg_amount": c_avg, "prior_std_amount": c_avg * 0.6,
                    "hours_since_last_activity": c_hrs,
                    "prev5_amounts": [c_avg * 0.9, c_avg, c_avg * 1.1, c_avg * 0.85, c_avg * 1.05],
                    "last_merch_lat": lat, "last_merch_long": lon,
                }
                if use_hist else None
            )
            mh = (
                {
                    "prior_count": 60, "prior_total_value": m_avg * 60,
                    "prior_avg_amount": m_avg, "prior_std_amount": m_avg * 0.5,
                    "hours_since_last_activity": 1.2,
                    "prev5_amounts": [m_avg * 0.95, m_avg, m_avg * 1.05, m_avg * 0.9, m_avg * 1.1],
                }
                if use_hist else None
            )
            res = scorer.predict_transaction(tx, ch, mh)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Calibrated Fraud Prob.", f"{res.calibrated_probability*100:.2f}%")
            r2.metric("Raw Balanced Score (Uncalibrated)", f"{res.raw_uncalibrated_score*100:.2f}%")
            r3.metric("Risk Category", res.risk_category)
            r4.metric("Cold-Start Route?", "Yes" if res.is_cold_start else "No")
            st.info(f"**Route:** `{res.model_route}` | **History:** `{res.history_availability}` | **Action:** {res.recommended_action}\n\n{res.explanation}")
            if res.top_contributing_signals:
                st.dataframe(pd.DataFrame(res.top_contributing_signals), use_container_width=True, hide_index=True)

    with tabs[2]:
        st.subheader("First-Ever Fraud vs Burst Fraud & Entity-Disjoint Generalisation")
        if "first_vs_sub" in reports:
            st.dataframe(reports["first_vs_sub"], use_container_width=True, hide_index=True)
        if (fdir / "gen_phase_b_first_vs_subsequent.png").exists():
            st.image(str(fdir / "gen_phase_b_first_vs_subsequent.png"))
        if "disjoint" in reports:
            st.markdown("#### Isolated Entity-Disjoint Protocols")
            st.dataframe(reports["disjoint"], use_container_width=True, hide_index=True)
        if (fdir / "gen_phase_c_entity_disjoint.png").exists():
            st.image(str(fdir / "gen_phase_c_entity_disjoint.png"))

    with tabs[3]:
        st.subheader("14-Configuration Ablation & Calibration Reliability")
        if "ablation14" in reports:
            st.dataframe(reports["ablation14"], use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        if (fdir / "gen_phase_d_14_ablation.png").exists():
            c1.image(str(fdir / "gen_phase_d_14_ablation.png"))
        if (fdir / "audit_calibration_reliability.png").exists():
            c2.image(str(fdir / "audit_calibration_reliability.png"))

    with tabs[4]:
        st.subheader("Holdout Monthly & Category Comparison (Baseline vs Improved)")
        if "monthly_imp" in reports:
            st.markdown("#### By Month")
            st.dataframe(reports["monthly_imp"], use_container_width=True, hide_index=True)
        if "cat_imp" in reports:
            st.markdown("#### By Category")
            st.dataframe(reports["cat_imp"], use_container_width=True, hide_index=True)

    with tabs[5]:
        st.subheader("Downloadable Analyst Reports")
        for label, key, fname in [
            ("Baseline vs Improved Holdout CSV", "base_vs_imp", "phase_h_baseline_vs_improved_holdout.csv"),
            ("First vs Subsequent Fraud CSV", "first_vs_sub", "phase_b_first_vs_subsequent_fraud.csv"),
            ("Entity-Disjoint Protocols CSV", "disjoint", "phase_c_entity_disjoint_comparison.csv"),
            ("14-Config Ablation CSV", "ablation14", "phase_d_14_ablation_results.csv"),
            ("Holdout Monthly CSV", "monthly_imp", "phase_g_holdout_monthly_comparison.csv"),
            ("Holdout Category CSV", "cat_imp", "phase_g_holdout_category_comparison.csv"),
        ]:
            if key in reports:
                st.download_button(label, reports[key].to_csv(index=False).encode("utf-8"), fname, "text/csv")


if __name__ == "__main__":
    main()
