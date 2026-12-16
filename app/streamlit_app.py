# ============================================================
# STREAMLIT APP: Churn Prediction & Retention Intelligence
# Run in terminal (with venv activated):
#   streamlit run D:\projects\churn-intelligence-project\app\streamlit_app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt

# ---- Paths ----
BASE_DIR    = r"D:\projects\churn-intelligence-project"
SCORED_PATH = os.path.join(BASE_DIR, "data", "scored_customers.parquet")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# ---- Page Config ----
st.set_page_config(
    page_title="Churn Intelligence System",
    page_icon="📉",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_parquet(SCORED_PATH)

@st.cache_resource
def load_artifacts():
    pipeline     = joblib.load(os.path.join(MODEL_DIR, "champion_pipeline.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
    scaler       = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    clf          = joblib.load(os.path.join(MODEL_DIR, "lr_classifier.joblib"))
    background   = joblib.load(os.path.join(MODEL_DIR, "shap_background.joblib"))
    return pipeline, feature_cols, scaler, clf, background

df = load_data()
pipeline, feature_cols, scaler, clf, shap_background = load_artifacts()

# ---- Sidebar ----
st.sidebar.title("📉 Churn Intelligence")
st.sidebar.markdown("**Model:** Logistic Regression + SMOTE\n\n**PR-AUC:** 0.663 | **ROC-AUC:** 0.845")
page = st.sidebar.radio(
    "Navigate",
    ["Executive Summary", "Customer Explorer", "Model Performance & Insights"]
)

# ============================================================
# PAGE 1: EXECUTIVE SUMMARY
# ============================================================
if page == "Executive Summary":
    st.title("📊 Executive Summary — Customer Churn & Retention")
    st.markdown("##### End-to-end churn prediction system: Bronze → Silver → Gold → Model → SHAP → ROI")

    total_customers = len(df)
    overall_churn   = df["Churn"].mean() * 100
    high_risk       = (df["Risk_Tier"] == "High").sum()
    revenue_at_risk = df.loc[df["Risk_Tier"].isin(["High", "Medium"]), "Expected_Revenue_At_Risk"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Historical Churn Rate", f"{overall_churn:.2f}%")
    c3.metric("High-Risk Customers", f"{high_risk:,}")
    c4.metric("Expected Revenue at Risk", f"${revenue_at_risk:,.0f}")

    st.divider()

    st.subheader("Risk Tier Breakdown")
    tier = df.groupby("Risk_Tier").agg(
        Customers=("Churn_Probability", "size"),
        Avg_Churn_Prob=("Churn_Probability", "mean"),
        Actual_Churn_Rate=("Churn", "mean"),
        Expected_Rev_At_Risk=("Expected_Revenue_At_Risk", "sum")
    ).reindex(["Low", "Medium", "High"])

    tier["Avg_Churn_Prob"]       = (tier["Avg_Churn_Prob"] * 100).round(1).astype(str) + "%"
    tier["Actual_Churn_Rate"]    = (tier["Actual_Churn_Rate"] * 100).round(1).astype(str) + "%"
    tier["Expected_Rev_At_Risk"] = tier["Expected_Rev_At_Risk"].round(0).apply(lambda x: f"${x:,.0f}")
    st.dataframe(tier, use_container_width=True)

    st.subheader("💵 Retention Campaign Business Case (threshold >= 0.35)")
    target = df[df["Churn_Probability"] >= 0.35]
    offer_cost, success_rate, ltv_months = 20, 0.30, 24
    total_offer    = len(target) * offer_cost
    expected_saved = (target["Churn_Probability"] * success_rate * target["MonthlyCharges"] * ltv_months).sum()
    net            = expected_saved - total_offer
    arr_protected  = (target["MonthlyCharges"] * 12).sum()

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Customers Targeted", f"{len(target):,}")
    b2.metric("Offer Cost", f"${total_offer:,.0f}")
    b3.metric("Expected LTV Saved", f"${expected_saved:,.0f}")
    b4.metric("Net Benefit", f"${net:,.0f}", f"ROI {net/total_offer*100:.0f}%")
    b5.metric("ARR Protected", f"${arr_protected:,.0f}")

    rt_chart = os.path.join(REPORTS_DIR, "chart_12_risk_tiers.png")
    if os.path.exists(rt_chart):
        st.image(rt_chart, caption="Customers & Expected Revenue at Risk by Tier", use_container_width=True)

# ============================================================
# PAGE 2: CUSTOMER EXPLORER
# ============================================================
elif page == "Customer Explorer":
    st.title("🔎 Customer Explorer — Individual Risk & SHAP Explanation")
    st.markdown("Filter customers by risk tier, inspect highest-risk accounts, and view per-customer SHAP drivers.")

    tier_filter = st.selectbox("Filter by Risk Tier", ["All", "High", "Medium", "Low"])
    view = df.copy()
    if tier_filter != "All":
        view = view[view["Risk_Tier"] == tier_filter]
    view = view.sort_values("Churn_Probability", ascending=False).reset_index(drop=True)

    st.markdown(f"**{len(view):,} customers** match the filter. Showing top 50.")
    display_cols = [
        "tenure", "MonthlyCharges", "internet_addon_count",
        "Contract_Month-to-month", "InternetService_Fiber optic",
        "PaymentMethod_Electronic check", "Churn_Probability", "Risk_Tier", "Churn"
    ]
    display_cols = [c for c in display_cols if c in view.columns]
    st.dataframe(view[display_cols].head(50), use_container_width=True)

    st.divider()
    st.subheader("Single Customer SHAP Explanation")

    idx = st.number_input(
        "Row index in filtered list (0 = highest risk)",
        min_value=0,
        max_value=max(len(view) - 1, 0),
        value=0,
        step=1
    )
    row = view.iloc[int(idx)]

    colA, colB = st.columns([1, 2])
    with colA:
        st.metric("Predicted Churn Probability", f"{row['Churn_Probability']*100:.1f}%")
        st.metric("Risk Tier", row["Risk_Tier"])
        st.metric("Actual Outcome", "Churned" if int(row["Churn"]) == 1 else "Retained")
        st.markdown("**Key Attributes:**")
        for c in ["tenure", "MonthlyCharges", "TotalCharges",
                  "Contract_Month-to-month", "InternetService_Fiber optic",
                  "PaymentMethod_Electronic check", "internet_addon_count"]:
            if c in row.index:
                st.write(f"- `{c}`: **{row[c]}**")

    with colB:
        X_one = view[feature_cols].iloc[[int(idx)]]
        X_one_scaled = scaler.transform(X_one)

        explainer = shap.LinearExplainer(clf, shap_background)
        sv = explainer.shap_values(X_one_scaled)

        if isinstance(sv, list):
            vals = sv[1][0] if len(sv) > 1 else sv[0][0]
        else:
            sv_arr = np.array(sv)
            if sv_arr.ndim == 3:
                vals = sv_arr[0, :, 1]
            elif sv_arr.ndim == 2:
                vals = sv_arr[0]
            else:
                vals = sv_arr

        contrib = pd.DataFrame({"feature": feature_cols, "shap": vals})
        contrib["abs"] = contrib["shap"].abs()
        top = contrib.sort_values("abs", ascending=False).head(10).sort_values("shap")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = ["#C44E52" if v > 0 else "#4C72B0" for v in top["shap"]]
        ax.barh(top["feature"], top["shap"], color=colors, edgecolor="black")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Top 10 SHAP Drivers for This Customer")
        ax.set_xlabel("SHAP contribution (+ increases churn risk | - reduces)")
        plt.tight_layout()
        st.pyplot(fig)

        st.caption("Red = pushes churn risk up. Blue = pushes churn risk down. Values on log-odds scale.")

# ============================================================
# PAGE 3: MODEL PERFORMANCE & INSIGHTS
# ============================================================
elif page == "Model Performance & Insights":
    st.title("🤖 Model Performance & Explainability")
    st.markdown("##### Champion: Logistic Regression (StandardScaler → SMOTE → LR)")

    st.subheader("Model Comparison — Held-Out Test Set (n = 1,409)")
    perf = pd.DataFrame({
        "Model": ["Logistic Regression 🏆", "XGBoost", "LightGBM", "Random Forest"],
        "ROC-AUC":   [0.8446, 0.8408, 0.8330, 0.8282],
        "PR-AUC":    [0.6625, 0.6525, 0.6294, 0.6155],
        "Recall":    [0.7834, 0.6310, 0.5775, 0.5882],
        "Precision": [0.5087, 0.5842, 0.5934, 0.5641],
        "F1":        [0.6168, 0.6067, 0.5854, 0.5759],
    })
    st.dataframe(perf, use_container_width=True, hide_index=True)

    st.subheader("5-Fold Stratified Cross-Validation (SMOTE inside each fold)")
    cv = pd.DataFrame({
        "Metric":    ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"],
        "Mean":      [0.8471, 0.6680, 0.7919, 0.5261, 0.6321],
        "Std":       [0.0098, 0.0148, 0.0136, 0.0106, 0.0096],
    })
    st.dataframe(cv, use_container_width=True, hide_index=True)

    st.subheader("Key Business Insights from EDA & SHAP")
    st.markdown("""
    - **Contract term is the #1 lever:** month-to-month churn = **42.71%** vs two-year = **2.83%** (15x difference)
    - **Fiber optic** is the premium product yet churns at **41.89%**
    - **Electronic check** payment correlates with **45.29%** churn vs **15.24%** credit-card auto-pay
    - **First 12 months** carry **47.44%** churn — onboarding is the critical retention window
    - **Internet add-ons staircase:** churn drops from **52.24%** (0 add-ons) to **5.28%** (6 add-ons)
    - **Simpson's paradox resolved:** naive `addon_count=0` (21.4%) blended phone-only (7.4%) with internet-no-addon (52.2%)
    """)

    charts = [
        ("chart_01_contract_churn.png", "Churn by Contract Type"),
        ("chart_02_payment_churn.png", "Churn by Payment Method"),
        ("chart_03_internet_churn.png", "Churn by Internet Service"),
        ("chart_04_tenure_churn.png", "Churn by Tenure Bucket"),
        ("chart_05_addon_confounder.png", "Simpson's Paradox — Add-on Count"),
        ("chart_06_roc_pr_curves.png", "ROC & PR Curves"),
        ("chart_09_shap_beeswarm.png", "SHAP Beeswarm — Top Drivers"),
    ]
    existing = [(os.path.join(REPORTS_DIR, f), cap) for f, cap in charts
                if os.path.exists(os.path.join(REPORTS_DIR, f))]
    if existing:
        st.subheader("Saved Analysis Charts")
        for path, cap in existing:
            st.image(path, caption=cap, use_container_width=True)
