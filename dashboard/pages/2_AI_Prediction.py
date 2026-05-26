import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import re

# ---------------- PATHS ----------------

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH  = os.path.join(BASE_DIR, "data", "youtube_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "viral_prediction_model.pkl")

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Prediction | SMA Platform",
    page_icon="🤖",
    layout="wide"
)

# ---------------- THEME ----------------

st.markdown("""
<style>
.stApp { background-color: #050816; color: white; }

.page-header {
    font-size: 42px;
    font-weight: 800;
    background: linear-gradient(90deg, #f472b6, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}

.page-sub {
    font-size: 16px;
    color: #64748b;
    margin-bottom: 30px;
}

.metric-card {
    background: linear-gradient(145deg, #0f172a, #1e293b);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 22px 18px;
    text-align: center;
}

.metric-label { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { font-size: 28px; font-weight: 800; color: white; margin: 6px 0 4px; }
.metric-sub   { font-size: 12px; color: #34d399; }

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: white;
    margin: 32px 0 16px;
    padding-left: 12px;
    border-left: 4px solid #f472b6;
}

.prediction-box {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin: 20px 0;
}

.prediction-number {
    font-size: 64px;
    font-weight: 900;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.prediction-label { font-size: 16px; color: #94a3b8; margin-top: 8px; }

.verdict-viral {
    background: linear-gradient(90deg, #065f46, #047857);
    border-radius: 12px; padding: 16px 24px;
    font-size: 20px; font-weight: 700; color: white; text-align: center;
}

.verdict-moderate {
    background: linear-gradient(90deg, #78350f, #92400e);
    border-radius: 12px; padding: 16px 24px;
    font-size: 20px; font-weight: 700; color: white; text-align: center;
}

.verdict-low {
    background: linear-gradient(90deg, #1e1e2e, #2d2d44);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px; padding: 16px 24px;
    font-size: 20px; font-weight: 700; color: #94a3b8; text-align: center;
}

.info-card {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 10px;
    font-size: 14px;
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid rgba(255,255,255,0.06);
}

.stSlider > div > div { background: #1e293b !important; }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    try:
        pkg = joblib.load(MODEL_PATH)
        return pkg
    except FileNotFoundError:
        return None

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        df = pd.read_csv("data/youtube_data.csv")
    return df

pkg = load_model()
df  = load_data()

# ---------------- HEADER ----------------

st.markdown('<div class="page-header">🤖 AI Virality Prediction Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Machine Learning model trained on real YouTube data to predict video performance</div>', unsafe_allow_html=True)

# ---------------- NO MODEL WARNING ----------------

if pkg is None:
    st.error("⚠️ Model not found. Please run `scripts/train_model.py` first in PyCharm, then refresh this page.")
    st.code("# Run this in PyCharm terminal:\npython scripts/train_model.py", language="python")
    st.stop()

model            = pkg["model"]
features         = pkg["features"]
model_name       = pkg["model_name"]
r2               = pkg["r2_score"]
mae              = pkg["mae"]
rmse             = pkg["rmse"]
cv_mean          = pkg["cv_mean"]
cv_std           = pkg["cv_std"]
feat_importance  = pd.DataFrame(pkg["feature_importance"])
y_test           = pkg["y_test"]
y_pred           = pkg["y_pred"]

# ---------------- MODEL METRICS ----------------

st.markdown('<div class="section-title">📊 Model Performance</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)

metrics = [
    (c1, "🧠", "Algorithm",    model_name,          ""),
    (c2, "🎯", "R² Score",     f"{r2:.4f}",          f"{r2*100:.1f}% variance explained"),
    (c3, "📉", "MAE",          f"{mae/1e6:.2f}M",    "mean absolute error"),
    (c4, "📐", "RMSE",         f"{rmse/1e6:.2f}M",   "root mean square error"),
    (c5, "🔁", "CV R²",        f"{cv_mean:.4f}",     f"±{cv_std:.4f} (5-fold)"),
]

for col, icon, label, value, sub in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{icon} {label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub if sub else "&nbsp;"}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------- CHARTS ROW ----------------

col_l, col_r = st.columns(2)

with col_l:
    # Feature importance chart
    fi_sorted = feat_importance.sort_values("importance", ascending=True)

    fig_fi = px.bar(
        fi_sorted,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Purples",
        text=fi_sorted["importance"].apply(lambda v: f"{v:.3f}"),
        title="Feature Importance (what drives views)"
    )
    fig_fi.update_traces(textposition="outside", textfont_size=11)
    fig_fi.update_layout(
        height=380,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        showlegend=False,
        coloraxis_showscale=False,
        margin=dict(l=0, r=60, t=40, b=0),
        yaxis=dict(tickfont=dict(size=11))
    )
    st.plotly_chart(fig_fi, use_container_width=True)

with col_r:
    # Actual vs Predicted scatter
    ap_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})

    fig_ap = px.scatter(
        ap_df,
        x="Actual",
        y="Predicted",
        trendline="ols",
        color_discrete_sequence=["#a78bfa"],
        title="Actual vs Predicted Views (test set)"
    )
    # Perfect prediction line
    max_val = max(max(y_test), max(y_pred))
    fig_ap.add_shape(
        type="line", x0=0, y0=0, x1=max_val, y1=max_val,
        line=dict(color="#f472b6", width=1.5, dash="dash")
    )
    fig_ap.add_annotation(
        x=max_val * 0.7, y=max_val * 0.85,
        text="Perfect prediction line",
        font=dict(size=11, color="#f472b6"),
        showarrow=False
    )
    fig_ap.update_layout(
        height=380,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_ap, use_container_width=True)

# ---------------- PREDICTION FORM ----------------

st.markdown('<div class="section-title">🔮 Predict Your Video\'s Performance</div>', unsafe_allow_html=True)
st.markdown("Fill in the details below. The AI will predict how many views your video is likely to get.", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

col_form, col_result = st.columns([3, 2])

with col_form:
    st.markdown("**📹 Content Metrics**")
    fc1, fc2 = st.columns(2)

    with fc1:
        likes_input    = st.number_input("👍 Expected Likes",    min_value=0, value=50000,  step=1000)
        eng_input      = st.number_input("🔥 Engagement Rate %", min_value=0.0, value=3.5, step=0.1, format="%.2f")
        title_len      = st.slider("📝 Title Length (chars)", min_value=10, max_value=120, value=60)
        has_hashtag    = st.selectbox("# Has Hashtag in Title?", ["No", "Yes"])

    with fc2:
        comments_input = st.number_input("💬 Expected Comments", min_value=0, value=5000,  step=100)
        title_words    = st.slider("🔤 Title Word Count", min_value=2, max_value=20, value=8)
        publish_hour   = st.slider("⏰ Publish Hour (0-23)", min_value=0, max_value=23, value=14)
        has_number     = st.selectbox("🔢 Has Number in Title?", ["No", "Yes"])

    # Derived
    likes_comments_ratio = likes_input / max(comments_input, 1)
    engagement_x_likes   = eng_input * likes_input

    predict_btn = st.button("🚀 Predict Views", use_container_width=True)

with col_result:
    if predict_btn:
        input_data = np.array([[
            likes_input,
            comments_input,
            eng_input,
            title_len,
            title_words,
            1 if has_hashtag == "Yes" else 0,
            1 if has_number  == "Yes" else 0,
            publish_hour,
            likes_comments_ratio,
            engagement_x_likes
        ]])

        raw_pred = model.predict(input_data)[0]
        prediction = max(0, raw_pred)

        # Format
        if prediction >= 1e6:
            pred_str = f"{prediction/1e6:.1f}M"
        elif prediction >= 1e3:
            pred_str = f"{prediction/1e3:.0f}K"
        else:
            pred_str = f"{int(prediction):,}"

        # Percentile rank
        all_views = df["views"].dropna().tolist()
        percentile = int(np.mean([v < prediction for v in all_views]) * 100)

        st.markdown(f"""
        <div class="prediction-box">
            <div style="font-size:13px;color:#94a3b8;text-transform:uppercase;letter-spacing:2px">Predicted Views</div>
            <div class="prediction-number">{pred_str}</div>
            <div class="prediction-label">Top {100 - percentile}% of all videos in dataset</div>
        </div>
        """, unsafe_allow_html=True)

        # Verdict
        if prediction >= 5_000_000:
            st.markdown('<div class="verdict-viral">🔥 VIRAL POTENTIAL — Extremely High</div>', unsafe_allow_html=True)
        elif prediction >= 1_000_000:
            st.markdown('<div class="verdict-viral">🚀 HIGH PERFORMANCE — 1M+ views expected</div>', unsafe_allow_html=True)
        elif prediction >= 100_000:
            st.markdown('<div class="verdict-moderate">⚡ MODERATE GROWTH — Solid performance</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="verdict-low">📊 STANDARD REACH — Consider adjusting strategy</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge chart
        max_gauge = max(df["views"].max(), prediction) * 1.1
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            number={"suffix": "", "valueformat": ",.0f", "font": {"color": "white", "size": 22}},
            gauge={
                "axis": {"range": [0, max_gauge], "tickcolor": "white"},
                "bar":  {"color": "#a78bfa"},
                "bgcolor": "#0f172a",
                "steps": [
                    {"range": [0, max_gauge * 0.2],  "color": "#1e293b"},
                    {"range": [max_gauge * 0.2, max_gauge * 0.6], "color": "#1e3a5f"},
                    {"range": [max_gauge * 0.6, max_gauge],       "color": "#1e1b4b"},
                ],
                "threshold": {
                    "line": {"color": "#f472b6", "width": 3},
                    "thickness": 0.8,
                    "value": df["views"].mean()
                }
            }
        ))
        fig_gauge.update_layout(
            height=220,
            paper_bgcolor="#050816",
            font_color="white",
            margin=dict(l=20, r=20, t=30, b=0)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown(f"""
        <div class="info-card">📍 Pink line = dataset average ({int(df['views'].mean()):,} views)</div>
        <div class="info-card">📊 Your video is in the <b>top {100-percentile}th percentile</b> of the dataset</div>
        <div class="info-card">🤖 Model: {model_name} | R² = {r2:.4f}</div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="background:rgba(99,102,241,0.05);border:1px dashed rgba(99,102,241,0.3);
        border-radius:16px;padding:40px;text-align:center;color:#475569;margin-top:20px">
            <div style="font-size:48px">🔮</div>
            <div style="font-size:16px;margin-top:12px">Fill in the form and click<br><b style="color:#a78bfa">Predict Views</b> to see results</div>
        </div>
        """, unsafe_allow_html=True)

# ---------------- WHAT-IF ANALYSIS ----------------

st.markdown('<div class="section-title">🧪 What-If Analysis — Impact of Likes on Views</div>', unsafe_allow_html=True)
st.markdown("See how predicted views change as likes increase, keeping all other inputs constant.")

likes_range = np.linspace(1000, 2_000_000, 60)

whatif_rows = []
for lk in likes_range:
    row = [
        lk,
        5000,                   # comments
        3.0,                    # engagement_rate
        60,                     # title_length
        8,                      # title_word_count
        1,                      # has_hashtag
        1,                      # has_number
        14,                     # publish_hour
        lk / 5000,              # likes_comments_ratio
        3.0 * lk                # engagement_x_likes
    ]
    whatif_rows.append(row)

X_whatif  = np.array(whatif_rows)
y_whatif  = model.predict(X_whatif)

whatif_df = pd.DataFrame({
    "Likes":            likes_range,
    "Predicted Views":  y_whatif
})

fig_whatif = px.line(
    whatif_df,
    x="Likes",
    y="Predicted Views",
    color_discrete_sequence=["#a78bfa"],
    markers=False
)
fig_whatif.add_hline(
    y=df["views"].mean(),
    line_dash="dash",
    line_color="#f472b6",
    annotation_text=f"Dataset Avg ({int(df['views'].mean()):,})",
    annotation_font_color="#f472b6"
)
fig_whatif.update_layout(
    height=360,
    template="plotly_dark",
    paper_bgcolor="#050816",
    plot_bgcolor="#0f172a",
    font_color="white",
    margin=dict(l=0, r=0, t=20, b=0)
)
st.plotly_chart(fig_whatif, use_container_width=True)

# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#334155;font-size:13px'>"
    "SMA Platform • Data-Driven Social Engagement Initiative • UNLOX Academy"
    "</div>",
    unsafe_allow_html=True
)