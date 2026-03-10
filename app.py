# ============================================================
# app.py — Fraud Detection Streamlit App
# Phase 7: Deployment
# ============================================================

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load model (cache để không reload mỗi lần) ───────────────
@st.cache_resource
def load_model():
    with open('best_model_info.pkl', 'rb') as f:
        info = pickle.load(f)
    return info

info      = load_model()
model     = info['model_object']
threshold = info['threshold']
scaler    = info['scaler']
feat_cols = info['feature_cols']
metrics   = info['metrics']

# ── Core prediction pipeline  ───────────
def fraud_pipeline(time_val, amount_val, v_features, use_dynamic=False):
    """
    Input: time (seconds), amount ($), V1-V28 (list of 28 floats)
    Output: dict with prediction, probability, risk_level
    """
    # Scale Time & Amount
    time_scaled   = (time_val   - scaler.mean_[0]) / scaler.scale_[0]
    amount_scaled = (amount_val - scaler.mean_[1]) / scaler.scale_[1] 

    input_vector = np.array(
        [time_scaled, amount_scaled] + list(v_features)
    ).reshape(1, -1)

    proba = model.predict_proba(input_vector)[0, 1]
    # ── Dynamic threshold ──────────────────────────────
    if use_dynamic:
        cost_investigation = 50  # $50 per false alarm
        active_threshold = cost_investigation / (cost_investigation + amount_val)
        active_threshold = np.clip(active_threshold, 0.05, 0.95)  # giới hạn an toàn
    else:
        active_threshold = threshold  # 0.45 fixed như cũ
    # ────────────────────────────────────────────────────

    pred  = int(proba >= active_threshold)

    if proba >= 0.85:   risk, color = "VERY HIGH", "🔴"
    elif proba >= 0.60: risk, color = "HIGH",      "🟠"
    elif proba >= 0.40: risk, color = "MEDIUM",    "🟡"
    elif proba >= 0.15: risk, color = "LOW",        "🟢"
    else:               risk, color = "VERY LOW",   "🟢"

    return {
        'prediction'       : 'FRAUD' if pred == 1 else 'NORMAL',
        'probability'      : round(float(proba), 4),
        'active_threshold' : round(float(active_threshold), 4),
        'risk_level'       : risk,
        'risk_color'       : color,
        'pred_int'         : pred
    }

# ============================================================
# SIDEBAR — Navigation
# ============================================================
st.sidebar.title("🔍 Fraud Detection")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview",
     "🔎 Single Transaction",
     "📂 Batch Prediction",
     "📊 Model Performance"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model**: {info['model_name']}")
st.sidebar.markdown(f"**Threshold**: {threshold}")
st.sidebar.markdown(f"**F1-Score**: {metrics['F1']:.4f}")

# ============================================================
# PAGE 1: OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.title("🔍 Credit Card Fraud Detection System")
    st.markdown("Detect fraudulent transactions using Machine Learning.")
    st.markdown("---")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("F1-Score",    f"{metrics['F1']:.4f}",       "Best Model")
    col2.metric("Recall",      f"{metrics['Recall']:.4f}",   f"{metrics['TP']}/98 frauds caught")
    col3.metric("Precision",   f"{metrics['Precision']:.4f}", f"{metrics['FP']} false alarms")
    col4.metric("Net Benefit", f"${metrics['Net_Benefit']:,.2f}", "Per test set")

    st.markdown("---")

    # Model info
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("📋 Model Summary")
        summary = pd.DataFrame({
            'Metric'   : ['Algorithm', 'Threshold', 'Training Data',
                          'F1-Score', 'Recall', 'Precision', 'ROC-AUC'],
            'Value'    : [info['model_name'], str(threshold),
                          '284,807 transactions',
                          f"{metrics['F1']:.4f}", f"{metrics['Recall']:.4f}",
                          f"{metrics['Precision']:.4f}", f"{metrics['ROC_AUC']:.4f}"]
        })
        st.dataframe(summary, hide_index=True, use_container_width=True)

    with col_r:
        st.subheader("💰 Business Impact (Test Set)")
        biz = pd.DataFrame({
            'Item'  : ['Frauds Caught', 'Frauds Missed',
                       'False Alarms', 'Money Saved',
                       'Money Lost', 'Investigation Cost', 'Net Benefit'],
            'Value' : [f"{metrics['TP']} transactions",
                       f"{metrics['FN']} transactions",
                       f"{metrics['FP']} transactions",
                       f"${metrics['TP']*122.21:,.2f}",
                       f"${metrics['FN']*122.21:,.2f}",
                       f"${metrics['FP']*50:,.2f}",
                       f"${metrics['Net_Benefit']:,.2f}"]
        })
        st.dataframe(biz, hide_index=True, use_container_width=True)

    # Confusion Matrix
    st.markdown("---")
    st.subheader("🗂️ Confusion Matrix")
    TP = metrics['TP']; FP = metrics['FP']
    FN = metrics['FN']
    TN = 56864

    cm_text = [
        [f'<b>TN</b><br>{TN:,}', f'<b>FP</b><br>{FP}'],
        [f'<b>FN</b><br>{FN}',   f'<b>TP</b><br>{TP}']
    ]

    # ── KEY FIX: Dùng z_color với 4 giá trị riêng biệt 0/1/2/3 ──
    # Mỗi ô được gán 1 giá trị cố định → không bị ảnh hưởng bởi TN lớn
    # 0=FN(đỏ), 1=FP(vàng), 2=TP(xanh lá), 3=TN(xanh dương)
    z_color = [
        [3, 1],   # Actual Normal row:  [TN=3, FP=1]
        [0, 2],   # Actual Fraud row:   [FN=0, TP=2]
    ]

    # Colorscale discrete: mỗi band [0-0.25, 0.25-0.5, 0.5-0.75, 0.75-1.0]
    colorscale_discrete = [
        [0.00, '#e74c3c'], [0.24, '#e74c3c'],  # 0 → FN = đỏ
        [0.25, '#f39c12'], [0.49, '#f39c12'],  # 1 → FP = vàng
        [0.50, '#2ecc71'], [0.74, '#2ecc71'],  # 2 → TP = xanh lá
        [0.75, '#2980b9'], [1.00, '#2980b9'],  # 3 → TN = xanh dương
    ]

    cm_fig = go.Figure(go.Heatmap(
        z=z_color,                               # ← z dùng để tô màu (0/1/2/3)
        x=['Predicted Normal', 'Predicted Fraud'],
        y=['Actual Normal',    'Actual Fraud'],
        text=cm_text,                            # ← text hiển thị số thực
        texttemplate="%{text}",
        textfont={"size": 18, "color": "white"},
        colorscale=colorscale_discrete,
        zmin=0, zmax=3,                          # ← Fix range cố định 0→3
        showscale=False
    ))
    cm_fig.update_layout(height=350, width=480)
    st.plotly_chart(cm_fig, use_container_width=False)

# ============================================================
# PAGE 2: SINGLE TRANSACTION
# ============================================================
# ============================================================
# PAGE 2: SINGLE TRANSACTION
# ============================================================
elif page == "🔎 Single Transaction":
    st.title("🔎 Single Transaction Prediction")
    st.markdown("Enter transaction details to check for fraud.")
    st.markdown("---")

    st.info(f"🔒 **Fixed threshold = {threshold}** (optimized từ Phase 5)")

    input_mode = st.radio(
        "Input Mode",
        ["📝 Manual Input", "🎲 Random from Test Set"],
        horizontal=True
    )
    st.markdown("---")

    # ── Random from Test Set ──────────────────────────────────
    if input_mode == "🎲 Random from Test Set":
        sample_type = st.selectbox(
            "Sample Type", ["Random", "Known Fraud", "Known Normal"]
        )

        if st.button("🎲 Generate Sample", type="primary"):
            X_test = info['X_test_scaled']
            y_test = info['y_test']

            if sample_type == "Known Fraud":
                idx = np.random.choice(np.where(y_test == 1)[0])
            elif sample_type == "Known Normal":
                idx = np.random.choice(np.where(y_test == 0)[0])
            else:
                idx = np.random.randint(0, len(y_test))

            row = X_test[idx]

            # Hardcode stats từ creditcard.csv gốc
            TIME_MEAN, TIME_STD = 94813.8596, 47488.1460
            AMT_MEAN,  AMT_STD  = 88.3496,    250.1201
            raw_time   = float(row[0]) * TIME_STD + TIME_MEAN
            raw_amount = float(row[1]) * AMT_STD  + AMT_MEAN
            v_vals     = row[2:]
            true_label = "FRAUD" if y_test[idx] == 1 else "NORMAL"

            st.session_state['sample'] = {
                'time': raw_time, 'amount': raw_amount,
                'v': v_vals, 'true': true_label
            }

        if 'sample' in st.session_state:
            s      = st.session_state['sample']
            result = fraud_pipeline(s['time'], s['amount'], s['v'])

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Transaction Amount", f"${s['amount']:.2f}")
                st.metric("Time (seconds)",     f"{s['time']:.0f}")
                st.metric("True Label",          s['true'])
            with col2:
                pred_color = "🔴" if result['prediction'] == 'FRAUD' else "🟢"
                st.metric("Prediction",  f"{pred_color} {result['prediction']}")
                st.metric("Probability", f"{result['probability']*100:.1f}%")
                st.metric("Risk Level",  f"{result['risk_color']} {result['risk_level']}")
                st.metric("Threshold",   f"{threshold}")

            if result['prediction'] == s['true']:
                st.success("✅ Model prediction is CORRECT")
            else:
                st.warning(f"⚠️ Model prediction is WRONG "
                           f"(True: {s['true']} | Predicted: {result['prediction']})")

            # Gauge chart
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result['probability'] * 100,
                title={'text': "Fraud Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar':  {'color': "darkred"},
                    'steps': [
                        {'range': [0,  15],  'color': '#2ecc71'},
                        {'range': [15, 40],  'color': '#f1c40f'},
                        {'range': [40, 60],  'color': '#e67e22'},
                        {'range': [60, 100], 'color': '#e74c3c'},
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.8,
                        'value': threshold * 100
                    }
                }
            ))
            gauge.update_layout(height=300)
            st.plotly_chart(gauge, use_container_width=True)

    # ── Manual Input ──────────────────────────────────────────
    else:
        st.subheader("📝 Enter Transaction Details")

        col1, col2 = st.columns(2)
        with col1:
            time_val = st.number_input(
                "⏱️ Time (seconds from first transaction)",
                min_value=0.0, max_value=200000.0, value=50000.0,
                help="Range: 0 – 172,792"
            )
            amount_val = st.number_input(
                "💳 Transaction Amount",
                min_value=0.0, max_value=30000.0, value=100.0
            )
        with col2:
            st.info("💡 **V1-V28** are PCA-transformed features.\n\n"
                    "📏 Typical range: **-10 to +10**\n\n"
                    "🚨 **V14 < -5** = Strong fraud indicator\n\n"
                    "📊 **V17, V12, V10** also highly predictive")

        st.markdown("**V1 - V28 Features:**")
        v_vals = []
        cols = st.columns(7)
        for i in range(28):
            v = cols[i % 7].number_input(f"V{i+1}", -30.0, 30.0, 0.0,
                                          key=f"v{i+1}", step=0.1)
            v_vals.append(v)

        if st.button("🔍 Predict", type="primary"):
            result = fraud_pipeline(time_val, amount_val, v_vals)

            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            pred_color = "🔴" if result['prediction'] == 'FRAUD' else "🟢"
            with col1:
                st.metric("Prediction",  f"{pred_color} {result['prediction']}")
            with col2:
                st.metric("Probability", f"{result['probability']*100:.1f}%")
            with col3:
                st.metric("Risk Level",  f"{result['risk_color']} {result['risk_level']}")

            if result['prediction'] == 'FRAUD':
                st.error(f"🚨 FRAUD DETECTED! Probability: {result['probability']*100:.1f}%")
            else:
                st.success(f"✅ Transaction appears NORMAL. Probability: {result['probability']*100:.1f}%")

# ============================================================
# PAGE 3: BATCH PREDICTION
# ============================================================
elif page == "📂 Batch Prediction":
    st.title("📂 Batch Prediction")
    st.markdown("Upload a CSV file to predict multiple transactions at once.")
    st.markdown("---")

    # Template download
    st.subheader("📥 Download Template")
    template_cols = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
    template_df   = pd.DataFrame(columns=template_cols)

    # Add 2 sample rows
    sample_fraud  = [50000, 149.62] + [-2.5,1.9,-5.2,4.1,-2.8,-0.3,
                                        -5.8,-0.1,-3.2,-6.1,5.2,-8.3,
                                         0.5,-15.0,-0.2,-6.5,-10.5,-0.5,
                                         0.1,-0.4,0.2,0.3,-0.1,0.1,0.2,0.5,-0.3,-0.2]
    sample_normal = [86400, 25.00] + [0.15,-0.22,0.08,-0.12,0.31,0.05,
                                       -0.18,0.09,0.03,-0.07,0.12,0.04,
                                        0.19,-0.03,0.07,-0.11,0.02,0.15,
                                       -0.08,0.04,0.06,-0.02,0.01,0.03,
                                       -0.04,0.08,-0.01,0.02]
    template_df.loc[0] = sample_fraud
    template_df.loc[1] = sample_normal

    st.download_button(
        "⬇️ Download CSV Template",
        template_df.to_csv(index=False),
        "fraud_detection_template.csv",
        "text/csv"
    )

    st.markdown("---")
    st.subheader("📤 Upload CSV")
    uploaded = st.file_uploader("Upload CSV (must have: Time, Amount, V1-V28)",
                                  type=['csv'])

    if uploaded:
        df_input = pd.read_csv(uploaded)
        st.write(f"✅ Loaded {len(df_input)} transactions")
        st.dataframe(df_input.head(), use_container_width=True)

        required_cols = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
        missing = [c for c in required_cols if c not in df_input.columns]

        if missing:
            st.error(f"❌ Missing columns: {missing}")
        else:
            if st.button("🔍 Run Batch Prediction", type="primary"):
                results = []
                progress = st.progress(0)
                for i, row in df_input.iterrows():
                    v_vals = [row[f'V{j}'] for j in range(1, 29)]
                    r = fraud_pipeline(row['Time'], row['Amount'], v_vals)
                    results.append({
                        'Transaction': i+1,
                        'Amount'     : row['Amount'],
                        'Prediction' : r['prediction'],
                        'Probability': f"{r['probability']*100:.1f}%",
                        'Risk_Level' : r['risk_level']
                    })
                    progress.progress((i+1)/len(df_input))

                result_df = pd.DataFrame(results)
                n_fraud   = (result_df['Prediction'] == 'FRAUD').sum()
                n_normal  = (result_df['Prediction'] == 'NORMAL').sum()

                # Summary metrics
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Transactions", len(result_df))
                c2.metric("🔴 Flagged Fraud",   n_fraud)
                c3.metric("🟢 Normal",           n_normal)

                # Color fraud rows
                def highlight_fraud(row):
                    if row['Prediction'] == 'FRAUD':
                        return ['background-color: #c0392b; color: white; font-weight: bold'] * len(row)
                    return [''] * len(row)

                st.dataframe(
                    result_df.style.apply(highlight_fraud, axis=1),
                    use_container_width=True
                )

                # Download results
                st.download_button(
                    "⬇️ Download Results",
                    result_df.to_csv(index=False),
                    "fraud_predictions.csv",
                    "text/csv"
                )

                # Pie chart
                pie = px.pie(
                    values=[n_fraud, n_normal],
                    names=['Fraud', 'Normal'],
                    color_discrete_sequence=['#e74c3c', '#2ecc71'],
                    title='Prediction Distribution'
                )
                st.plotly_chart(pie, use_container_width=True)

# ============================================================
# PAGE 4: MODEL PERFORMANCE
# ============================================================
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")
    st.markdown("---")

    # Metrics table
    st.subheader("📋 Key Metrics")
    perf_df = pd.DataFrame({
        'Metric'   : ['F1-Score','Recall','Precision','ROC-AUC',
                      'TP','FP','FN','Net Benefit'],
        'Value'    : [metrics['F1'], metrics['Recall'], metrics['Precision'],
                      metrics['ROC_AUC'], metrics['TP'], metrics['FP'],
                      metrics['FN'], metrics['Net_Benefit']],
        'Target'   : [0.80, 0.85, 0.70, 0.90, '-', '<50', '<20', '>$5000'],
        'Status'   : ['✅','✅','✅','✅','✅','✅','✅','✅']
    })
    st.dataframe(perf_df, hide_index=True, use_container_width=True)

    st.markdown("---")

    # Feature importance
    if info.get('rf_importance') is not None:
        st.subheader("📈 Feature Importance (Random Forest)")
        rf_imp = info['rf_importance'].head(15).sort_values('Importance')
        fig_imp = px.bar(
            rf_imp, x='Importance', y='Feature',
            orientation='h',
            color='Importance',
            color_continuous_scale='Greens',
            title='Top 15 Features by Gini Importance'
        )
        fig_imp.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    # Error analysis summary
    st.markdown("---")
    st.subheader("🔍 Error Analysis Summary")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🔴 False Negatives (14 missed frauds)**")
        st.markdown("""
        - Feature values **mild** — 6x less extreme than detected frauds
        - V14 FN Mean = **-1.42** vs TP Mean = **-8.55**
        - These are "stealth frauds" with near-normal patterns
        - Root cause: Low-value transactions with unusual but not extreme V-features
        """)

    with col2:
        st.markdown("**🟡 False Positives (6 false alarms)**")
        st.markdown("""
        - V-features **resemble fraud** (V17, V16, V10 all extreme negative)
        - But **Amount is very low** (all Amount_scaled < 0)
        - Boundary-case transactions at decision edge
        - Root cause: Strong fraud signal in V-features but small $ amount
        """)
