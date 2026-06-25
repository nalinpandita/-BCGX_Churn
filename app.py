"""
app.py
------
Streamlit frontend for BCG PowerCo Churn Prediction.
Serves two views:
  1. Predict — single customer churn prediction form
  2. Dashboard — model performance + business impact charts

Run:
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PowerCo Churn Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        border-right: 1px solid #334155;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        font-size: 0.95rem;
        padding: 6px 0;
    }

    /* Main background */
    .main { background-color: #f8fafc; }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .metric-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 4px;
    }

    /* Prediction result */
    .churn-high {
        background: linear-gradient(135deg, #fef2f2, #fee2e2);
        border: 2px solid #fca5a5;
        border-radius: 16px;
        padding: 28px 32px;
        text-align: center;
    }
    .churn-low {
        background: linear-gradient(135deg, #f0fdf4, #dcfce7);
        border: 2px solid #86efac;
        border-radius: 16px;
        padding: 28px 32px;
        text-align: center;
    }
    .churn-medium {
        background: linear-gradient(135deg, #fffbeb, #fef3c7);
        border: 2px solid #fcd34d;
        border-radius: 16px;
        padding: 28px 32px;
        text-align: center;
    }
    .result-prob {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        line-height: 1;
    }
    .result-label {
        font-size: 1.1rem;
        font-weight: 500;
        margin-top: 8px;
    }

    /* Section headers */
    .section-header {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.25rem;
        font-weight: 600;
        color: #0f172a;
        padding-bottom: 8px;
        border-bottom: 2px solid #3b82f6;
        margin-bottom: 20px;
    }

    /* Hero */
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
        border-radius: 16px;
        padding: 36px 40px;
        margin-bottom: 28px;
        color: white;
    }
    .hero h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero p {
        color: #94a3b8;
        margin: 8px 0 0 0;
        font-size: 1rem;
    }
    .hero-accent {
        color: #38bdf8;
    }

    /* Divider */
    hr { border-color: #e2e8f0; }

    /* Input labels */
    .stNumberInput label, .stSelectbox label, .stSlider label {
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        color: #374151 !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 28px;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1d4ed8, #1e40af);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37,99,235,0.3);
    }

    /* Info box */
    .info-box {
        background: #eff6ff;
        border-left: 4px solid #3b82f6;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        font-size: 0.9rem;
        color: #1e40af;
        margin: 12px 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load model + data
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join("models", "random_forest_churn.pkl")
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

@st.cache_data
def load_features():
    path = os.path.join("data", "processed", "churn_data_features.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

@st.cache_data
def load_predictions():
    path = os.path.join("models", "artifacts", "predicted_data.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

model     = load_model()
feat_df   = load_features()
pred_df   = load_predictions()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ PowerCo")
    st.markdown("**Churn Intelligence Platform**")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["  Predict Churn", "  Model Dashboard"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem; color:#64748b;'>"
        "Model: Random Forest<br>"
        "Task: Customer Churn<br>"
        "Client: BCG × PowerCo"
        "</div>",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# Revenue delta helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_rev_delta(pred, cutoff=0.5, discount=0.2):
    pred = pred.copy()
    pred["discount_revenue"] = pred["basecase_revenue_after_churn"]
    pred.loc[pred["churn_probability"] >= cutoff, "discount_revenue"] = (
        pred["basecase_revenue"] * (1 - discount)
    )
    pred["revenue_delta"] = pred["discount_revenue"] - pred["basecase_revenue_after_churn"]
    return pred["revenue_delta"].sum()


# ─────────────────────────────────────────────────────────────────────────────
# ── PAGE 1: PREDICT
# ─────────────────────────────────────────────────────────────────────────────
if page == "  Predict Churn":

    st.markdown("""
    <div class="hero">
        <h1>⚡ Customer <span class="hero-accent">Churn Prediction</span></h1>
        <p>Enter customer attributes below to predict churn probability and recommended action.</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("Model not found. Please run `python src/train.py` first.")
        st.stop()

    if feat_df is None:
        st.error("Feature data not found. Please run `python src/features/feature_engg.py` first.")
        st.stop()

    feature_cols = [c for c in feat_df.columns if c not in ["id", "churn"]]

    # ── Input form ───────────────────────────────────────────────────────────
    with st.form("predict_form"):

        st.markdown('<div class="section-header"> Contract & Consumption</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            cons_12m         = st.number_input("Consumption 12m (log)", value=3.5, step=0.1, format="%.3f")
            cons_gas_12m     = st.number_input("Gas Consumption 12m (log)", value=0.0, step=0.1, format="%.3f")
            cons_last_month  = st.number_input("Last Month Consumption (log)", value=2.5, step=0.1, format="%.3f")
        with c2:
            forecast_cons_12m   = st.number_input("Forecast Consumption 12m (log)", value=3.5, step=0.1, format="%.3f")
            forecast_meter_rent = st.number_input("Forecast Meter Rent 12m (log)", value=1.2, step=0.1, format="%.3f")
            imp_cons            = st.number_input("Imp Consumption (log)", value=2.0, step=0.1, format="%.3f")
        with c3:
            has_gas  = st.selectbox("Has Gas Contract", [0, 1], format_func=lambda x: "Yes" if x else "No")
            nb_prod  = st.number_input("Number of Products", value=1, min_value=1, max_value=10, step=1)
            nb_years = st.number_input("Num Years Antig", value=3, min_value=0, max_value=20, step=1)

        st.markdown('<div class="section-header" style="margin-top:16px;">💰 Pricing Features</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        with p1:
            price_off_peak_var  = st.number_input("Price Off-Peak Var", value=0.10, step=0.01, format="%.4f")
            price_peak_var      = st.number_input("Price Peak Var", value=0.15, step=0.01, format="%.4f")
            price_mid_peak_var  = st.number_input("Price Mid-Peak Var", value=0.12, step=0.01, format="%.4f")
        with p2:
            price_off_peak_fix  = st.number_input("Price Off-Peak Fix", value=40.0, step=1.0, format="%.2f")
            price_peak_fix      = st.number_input("Price Peak Fix", value=45.0, step=1.0, format="%.2f")
            price_mid_peak_fix  = st.number_input("Price Mid-Peak Fix", value=42.0, step=1.0, format="%.2f")
        with p3:
            offpeak_diff_energy = st.number_input("Off-Peak Diff Dec-Jan Energy", value=0.01, step=0.001, format="%.4f")
            offpeak_diff_power  = st.number_input("Off-Peak Diff Dec-Jan Power", value=1.0, step=0.1, format="%.3f")
            margin_net_pow_ele  = st.number_input("Net Margin Power Elec", value=20.0, step=1.0)

        st.markdown('<div class="section-header" style="margin-top:16px;"> Time & Tenure Features</div>', unsafe_allow_html=True)
        t1, t2, t3, t4 = st.columns(4)
        with t1: tenure         = st.number_input("Tenure (years)", value=3, min_value=0, max_value=20)
        with t2: months_activ   = st.number_input("Months Active", value=36, min_value=0)
        with t3: months_to_end  = st.number_input("Months to End", value=6, min_value=0)
        with t4: months_renewal = st.number_input("Months Since Renewal", value=12, min_value=0)
        months_modif = st.number_input("Months Since Product Modification", value=24, min_value=0)

        st.markdown('<div class="section-header" style="margin-top:16px;"> Channel & Origin</div>', unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)
        with ch1:
            channel = st.selectbox("Sales Channel", [
                "channel_foosdf", "channel_lmkeka", "channel_usilxil", "channel_ewxeel"
            ])
        with ch2:
            origin = st.selectbox("Origin Up", [
                "origin_lxid", "origin_kamm", "origin_ldkf"
            ])

        submitted = st.form_submit_button("⚡ Predict Churn Probability")

    # ── Predict ───────────────────────────────────────────────────────────────
    if submitted:
        # Build input row matching training features
        row = {c: 0.0 for c in feature_cols}

        row.update({
            "cons_12m":                       cons_12m,
            "cons_gas_12m":                   cons_gas_12m,
            "cons_last_month":                cons_last_month,
            "forecast_cons_12m":              forecast_cons_12m,
            "forecast_meter_rent_12m":        forecast_meter_rent,
            "imp_cons":                       imp_cons,
            "has_gas":                        has_gas,
            "nb_prod_act":                    nb_prod,
            "forecast_price_energy_off_peak": price_off_peak_var,
            "forecast_price_energy_peak":     price_peak_var,
            "forecast_price_pow_off_peak":    price_off_peak_fix,
            "offpeak_diff_dec_jan_energy":    offpeak_diff_energy,
            "offpeak_diff_dec_jan_power":     offpeak_diff_power,
            "margin_net_pow_ele":             margin_net_pow_ele,
            "tenure":                         tenure,
            "months_activ":                   months_activ,
            "months_to_end":                  months_to_end,
            "months_renewal":                 months_renewal,
            "months_modif_prod":              months_modif,
            "off_peak_peak_var_mean_diff":    price_off_peak_var - price_peak_var,
            "off_peak_mid_peak_var_mean_diff":price_off_peak_var - price_mid_peak_var,
            "peak_mid_peak_mean_var_diff":    price_peak_var - price_mid_peak_var,
            "off_peak_peak_fix_mean_diff":    price_off_peak_fix - price_peak_fix,
            "off_peak_mid_peak_fix_mean_diff":price_off_peak_fix - price_mid_peak_fix,
            "peak_mid_peak_mean_fix_diff":    price_peak_fix - price_mid_peak_fix,
        })

        # Channel dummies
        for col in feature_cols:
            if col.startswith("channel_") and col == channel:
                row[col] = 1
            if col.startswith("origin_") and col == origin:
                row[col] = 1

        X_input = pd.DataFrame([row])[feature_cols]
        prob    = model.predict_proba(X_input)[0][1]
        pred    = int(prob >= 0.5)

        # ── Result card ───────────────────────────────────────────────────────
        st.markdown("---")
        r1, r2, r3 = st.columns([1, 1.2, 1])

        with r2:
            if prob >= 0.6:
                css_class = "churn-high"
                emoji     = "🔴"
                label     = "HIGH CHURN RISK"
                action    = "Recommend 20% discount immediately"
            elif prob >= 0.35:
                css_class = "churn-medium"
                emoji     = "🟡"
                label     = "MEDIUM CHURN RISK"
                action    = "Monitor closely — consider outreach"
            else:
                css_class = "churn-low"
                emoji     = "🟢"
                label     = "LOW CHURN RISK"
                action    = "No intervention needed"

            st.markdown(f"""
            <div class="{css_class}">
                <div class="result-prob">{emoji} {prob*100:.1f}%</div>
                <div class="result-label">{label}</div>
                <div style="margin-top:12px; font-size:0.9rem; color:#374151;">{action}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Revenue impact ────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header"> Estimated Revenue Impact</div>', unsafe_allow_html=True)

        base_rev = (np.power(10, forecast_cons_12m) + 1) * price_off_peak_var + \
                   (np.power(10, forecast_meter_rent) + 1)
        rev_if_churns   = base_rev * 0.081
        rev_if_retained = base_rev
        rev_with_disc   = base_rev * 0.80

        m1, m2, m3 = st.columns(3)
        m1.metric("Annual Revenue (this customer)", f"${base_rev:,.0f}")
        m2.metric("Revenue if Churned", f"${rev_if_churns:,.0f}", delta=f"-${base_rev - rev_if_churns:,.0f}", delta_color="inverse")
        m3.metric("Revenue with 20% Discount", f"${rev_with_disc:,.0f}", delta=f"-${base_rev - rev_with_disc:,.0f}", delta_color="inverse")

        st.markdown(f"""
        <div class="info-box">
             <strong>Recommendation:</strong> At {prob*100:.1f}% churn probability,
            offering a 20% discount retains <strong>${rev_with_disc:,.0f}</strong> vs losing
            <strong>${base_rev - rev_if_churns:,.0f}</strong> to churn.
            Net benefit of discount: <strong>${rev_with_disc - rev_if_churns:,.0f}</strong>.
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ── PAGE 2: DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "  Model Dashboard":

    st.markdown("""
    <div class="hero">
        <h1> Model <span class="hero-accent">Performance Dashboard</span></h1>
        <p>Random Forest model evaluation, feature drivers, and business impact of the discount strategy.</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None or feat_df is None:
        st.error("Model or data not found. Run the training pipeline first.")
        st.stop()

    # ── KPI row ───────────────────────────────────────────────────────────────
    from imblearn.over_sampling import SMOTE
    from sklearn.model_selection import train_test_split

    @st.cache_data
    def get_eval_data():
        X = feat_df.drop(columns=["id", "churn"])
        y = feat_df["churn"]
        sm = SMOTE(random_state=24)
        X_b, y_b = sm.fit_resample(X, y)
        X_tr, X_te, y_tr, y_te = train_test_split(X_b, y_b, test_size=0.25, random_state=24)
        return X_te, y_te, X.columns.tolist()

    X_test, y_test, feat_names = get_eval_data()
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)

    report = classification_report(y_test, y_pred, output_dict=True)
    prec   = report["1"]["precision"]
    rec    = report["1"]["recall"]
    f1     = report["1"]["f1-score"]

    st.markdown('<div class="section-header"> Model Performance Metrics</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="metric-card"><div class="metric-value">{auc:.3f}</div><div class="metric-label">ROC-AUC Score</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="metric-card"><div class="metric-value">{prec:.3f}</div><div class="metric-label">Precision (Churn)</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="metric-card"><div class="metric-value">{rec:.3f}</div><div class="metric-label">Recall (Churn)</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="metric-card"><div class="metric-value">{f1:.3f}</div><div class="metric-label">F1 Score (Churn)</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── ROC + Confusion Matrix ────────────────────────────────────────────────
    st.markdown('<div class="section-header"> ROC Curve & Confusion Matrix</div>', unsafe_allow_html=True)
    col_roc, col_cm = st.columns(2)

    with col_roc:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, color="#2563eb", linewidth=2.5, label=f"RF (AUC = {auc:.3f})")
        ax.plot([0,1],[0,1],"k--", linewidth=1.2, alpha=0.5, label="Random Baseline")
        ax.fill_between(fpr, tpr, alpha=0.08, color="#2563eb")
        ax.set_xlabel("False Positive Rate", fontsize=11)
        ax.set_ylabel("True Positive Rate", fontsize=11)
        ax.set_title("ROC Curve — Random Forest", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(alpha=0.2)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8fafc")
        st.pyplot(fig)
        plt.close()

    with col_cm:
        import seaborn as sns
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not Churn", "Churn"],
            yticklabels=["Not Churn", "Churn"],
            ax=ax, linewidths=0.5, annot_kws={"size": 14}
        )
        ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
        ax.set_ylabel("Actual", fontsize=11)
        ax.set_xlabel("Predicted", fontsize=11)
        fig.patch.set_facecolor("white")
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # ── Feature Importance ────────────────────────────────────────────────────
    st.markdown('<div class="section-header"> Feature Importance — Top 20 Drivers</div>', unsafe_allow_html=True)

    fi = pd.DataFrame({
        "feature": feat_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#2563eb" if i < 3 else "#93c5fd" for i in range(len(fi))]
    bars = ax.barh(range(len(fi)), fi["importance"].values[::-1], color=colors[::-1], edgecolor="none", height=0.7)
    ax.set_yticks(range(len(fi)))
    ax.set_yticklabels(fi["feature"].values[::-1], fontsize=10)
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title("Top 20 Feature Importances", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Churn probability distribution ───────────────────────────────────────
    st.markdown('<div class="section-header"> Predicted Churn Probability Distribution</div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)

    with d1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(y_prob[y_test == 0], bins=40, alpha=0.65, color="#22c55e", label="Not Churned", edgecolor="none")
        ax.hist(y_prob[y_test == 1], bins=40, alpha=0.65, color="#ef4444", label="Churned",     edgecolor="none")
        ax.axvline(0.5, color="#374151", linestyle="--", linewidth=1.5, label="Threshold 0.5")
        ax.set_xlabel("Predicted Probability", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title("Probability Distribution by Outcome", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8fafc")
        st.pyplot(fig)
        plt.close()

    with d2:
        churn_rate = y_test.mean()
        detected   = (y_pred[y_test == 1] == 1).mean()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars_data = [churn_rate * 100, detected * 100, auc * 100]
        bar_labels = ["Actual\nChurn Rate", "Churners\nDetected", "AUC\nScore"]
        bar_colors = ["#f59e0b", "#2563eb", "#8b5cf6"]
        ax.bar(bar_labels, bars_data, color=bar_colors, width=0.5, edgecolor="none")
        for i, v in enumerate(bars_data):
            ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold", color="#0f172a")
        ax.set_ylim(0, 110)
        ax.set_ylabel("Percentage (%)", fontsize=11)
        ax.set_title("Key Performance Summary", fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8fafc")
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # ── Business revenue impact ───────────────────────────────────────────────
    st.markdown('<div class="section-header"> Business Impact — Discount Strategy Optimisation</div>', unsafe_allow_html=True)

    test_biz = pd.DataFrame({
        "forecast_cons_12m":              X_test["forecast_cons_12m"].values,
        "forecast_price_energy_off_peak": X_test["forecast_price_energy_off_peak"].values,
        "forecast_meter_rent_12m":        X_test["forecast_meter_rent_12m"].values,
        "churn":                          y_pred,
        "churn_probability":              y_prob,
    })
    test_biz["basecase_revenue"] = (
        (np.power(10, test_biz["forecast_cons_12m"]) + 1) * test_biz["forecast_price_energy_off_peak"] +
        (np.power(10, test_biz["forecast_meter_rent_12m"]) + 1)
    )
    test_biz["basecase_revenue_after_churn"] = (
        test_biz["basecase_revenue"] * (1 - 0.919 * test_biz["churn"])
    )

    cutoffs     = np.arange(0, 1, 0.01)
    rev_deltas  = pd.Series({c: get_rev_delta(test_biz, cutoff=c) for c in cutoffs})
    optimal     = rev_deltas.idxmax()
    max_delta   = rev_deltas.loc[optimal]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(cutoffs, rev_deltas.values, color="#2563eb", linewidth=2.5)
    ax.fill_between(cutoffs, rev_deltas.values, where=(rev_deltas.values > 0),
                    alpha=0.1, color="#22c55e", label="Positive delta zone")
    ax.fill_between(cutoffs, rev_deltas.values, where=(rev_deltas.values <= 0),
                    alpha=0.1, color="#ef4444", label="Negative delta zone")
    ax.scatter(optimal, max_delta, s=180, c="#f59e0b", zorder=6,
               label=f"Optimal cut-off: {optimal:.2f}  (Δ${max_delta:,.0f})")
    ax.axhline(0, color="#374151", linestyle="--", linewidth=1.2, alpha=0.6)
    ax.set_xlabel("Churn Probability Cut-off Threshold", fontsize=11)
    ax.set_ylabel("Revenue Delta ($)", fontsize=11)
    ax.set_title("Revenue Impact of 20% Discount Strategy vs Probability Cut-off", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    b1, b2, b3 = st.columns(3)
    b1.markdown(f'<div class="metric-card"><div class="metric-value">{optimal:.2f}</div><div class="metric-label">Optimal Cut-off Threshold</div></div>', unsafe_allow_html=True)
    b2.markdown(f'<div class="metric-card"><div class="metric-value">${max_delta:,.0f}</div><div class="metric-label">Max Revenue Delta</div></div>', unsafe_allow_html=True)
    n_targeted = (test_biz["churn_probability"] >= optimal).sum()
    b3.markdown(f'<div class="metric-card"><div class="metric-value">{n_targeted}</div><div class="metric-label">Customers to Target</div></div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-box" style="margin-top:16px;">
         <strong>Business Recommendation:</strong> Target customers with churn probability ≥ <strong>{optimal:.0%}</strong>
        with a 20% discount. This strategy maximises revenue delta at <strong>${max_delta:,.0f}</strong>
        by retaining high-risk customers while minimising unnecessary discount spend.
    </div>
    """, unsafe_allow_html=True)
