"""
5_AB_Testing.py  (Rebuilt)
============================
Module 4 — A/B Testing Framework
Tests REAL content variables from actual YouTube performance data:
  - Short-Form vs Long-Form
  - Question Hook vs Statement Hook
  - Number-Led vs Story Title
  - Weekday vs Weekend
  - With Emoji vs Without
  - Celebrity Name vs No Name
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from scipy import stats

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────

st.set_page_config(
    page_title="A/B Testing | SMA",
    page_icon="🧪",
    layout="wide"
)

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR     = os.path.join(BASE_DIR, "data")
AB_PATH      = os.path.join(DATA_DIR, "ab_testing.csv")
RESULTS_PATH = os.path.join(DATA_DIR, "ab_test_results.csv")

# ─────────────────────────────────────────
# THEME
# ─────────────────────────────────────────

st.markdown("""
<style>
.stApp { background-color: #050816; color: white; }

.page-header {
    font-size: 42px; font-weight: 800;
    background: linear-gradient(90deg, #34d399, #60a5fa, #f59e0b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}
.page-sub { font-size: 16px; color: #64748b; margin-bottom: 30px; }

.metric-card {
    background: linear-gradient(145deg, #0f172a, #1e293b);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 22px; text-align: center;
}
.metric-label { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { font-size: 30px; font-weight: 800; color: white; margin: 6px 0 4px; }
.metric-sub   { font-size: 12px; color: #34d399; }

.section-title {
    font-size: 22px; font-weight: 700; color: white;
    margin: 32px 0 16px; padding-left: 12px;
    border-left: 4px solid #f59e0b;
}

.winner-card {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid rgba(52,211,153,0.3);
    border-radius: 16px; padding: 20px; margin-bottom: 14px;
}
.loser-card {
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 20px; margin-bottom: 14px;
}
.experiment-label { font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }
.experiment-name  { font-size: 20px; font-weight: 700; color: white; margin: 4px 0; }
.experiment-stat  { font-size: 14px; color: #94a3b8; }

section[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid rgba(255,255,255,0.06);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────

@st.cache_data
def load_data():
    try:
        ab_df   = pd.read_csv(AB_PATH)
        res_df  = pd.read_csv(RESULTS_PATH)
        return ab_df, res_df
    except FileNotFoundError:
        return None, None

ab_df, res_df = load_data()

if ab_df is None:
    st.error("A/B data not found. Run `scripts/generate_ab_testing_data.py` first.")
    st.stop()

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────

st.markdown('<div class="page-header">🧪 A/B Testing Framework</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Controlled experiments on real content variables — '
    'every finding is based on actual YouTube performance data from 28,000+ videos.</div>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────

n_experiments  = ab_df["experiment"].nunique() if "experiment" in ab_df.columns else 6
n_videos       = len(ab_df)
n_channels     = ab_df["channel"].nunique() if "channel" in ab_df.columns else 0

c1, c2, c3, c4 = st.columns(4)
kpis = [
    (c1, "🧪", "Experiments Run", str(n_experiments), "real content variables tested"),
    (c2, "📹", "Videos Analysed", f"{n_videos:,}", "per experiment pair"),
    (c3, "📺", "Channels Included", str(n_channels), "across all creators"),
    (c4, "📊", "Variables Tested", "6", "format, hook, title, timing, emoji, celebrity"),
]
for col, icon, label, value, sub in kpis:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{icon} {label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# EXPERIMENT SELECTOR
# ─────────────────────────────────────────

experiments = ab_df["experiment"].unique().tolist() if "experiment" in ab_df.columns else []

selected_exp = st.selectbox(
    "Choose an Experiment to Explore in Depth",
    options=experiments,
    index=0
)

exp_data = ab_df[ab_df["experiment"] == selected_exp]

# ─────────────────────────────────────────
# EXPERIMENT DEEP DIVE
# ─────────────────────────────────────────

st.markdown(f'<div class="section-title">📊 Deep Dive: {selected_exp}</div>', unsafe_allow_html=True)

variant_labels = exp_data["variant_label"].unique().tolist() if "variant_label" in exp_data.columns else ["A","B"]
v_a_label = variant_labels[0] if len(variant_labels) > 0 else "A"
v_b_label = variant_labels[1] if len(variant_labels) > 1 else "B"

col_key = "variant_label" if "variant_label" in exp_data.columns else "variant"
group_a = exp_data[exp_data[col_key] == v_a_label]
group_b = exp_data[exp_data[col_key] == v_b_label]

eng_a   = group_a["engagement_rate"].mean()
eng_b   = group_b["engagement_rate"].mean()
views_a = group_a["views"].mean()
views_b = group_b["views"].mean()
comments_a = group_a["comments"].mean()
comments_b = group_b["comments"].mean()

winner_label  = v_a_label if eng_a >= eng_b else v_b_label
loser_label   = v_b_label if eng_a >= eng_b else v_a_label
winner_eng    = max(eng_a, eng_b)
loser_eng     = min(eng_a, eng_b)
uplift        = abs((winner_eng - loser_eng) / max(loser_eng, 0.001) * 100)

col_w, col_l = st.columns(2)

with col_w:
    st.markdown(f"""
    <div class="winner-card">
        <div class="experiment-label">WINNER</div>
        <div class="experiment-name">✅ {winner_label}</div>
        <div style="font-size:32px;font-weight:800;color:#34d399;margin:8px 0">{winner_eng:.2f}%</div>
        <div class="experiment-stat">Average Engagement Rate</div>
        <div class="experiment-stat" style="margin-top:8px">
            Avg Views: {int(group_a['views'].mean() if eng_a >= eng_b else group_b['views'].mean()):,} &nbsp;|&nbsp;
            Avg Comments: {int(group_a['comments'].mean() if eng_a >= eng_b else group_b['comments'].mean()):,}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_l:
    st.markdown(f"""
    <div class="loser-card">
        <div class="experiment-label">CONTROL</div>
        <div class="experiment-name">⬜ {loser_label}</div>
        <div style="font-size:32px;font-weight:800;color:#94a3b8;margin:8px 0">{loser_eng:.2f}%</div>
        <div class="experiment-stat">Average Engagement Rate</div>
        <div class="experiment-stat" style="margin-top:8px">
            Performance Uplift: <b style="color:#34d399">{uplift:.1f}%</b> in favour of {winner_label}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# DETAILED COMPARISON CHARTS
# ─────────────────────────────────────────

col_bar, col_box = st.columns(2)

with col_bar:
    compare_df = pd.DataFrame([
        {"Variant": v_a_label, "Metric": "Engagement (%)", "Value": eng_a},
        {"Variant": v_b_label, "Metric": "Engagement (%)", "Value": eng_b},
        {"Variant": v_a_label, "Metric": "Views (×1000)", "Value": views_a / 1000},
        {"Variant": v_b_label, "Metric": "Views (×1000)", "Value": views_b / 1000},
        {"Variant": v_a_label, "Metric": "Comments", "Value": comments_a},
        {"Variant": v_b_label, "Metric": "Comments", "Value": comments_b},
    ])
    fig_compare = px.bar(
        compare_df, x="Metric", y="Value", color="Variant",
        barmode="group",
        color_discrete_sequence=["#34d399", "#60a5fa"],
        title=f"Performance Comparison: {v_a_label} vs {v_b_label}"
    )
    fig_compare.update_layout(
        height=360, template="plotly_dark",
        paper_bgcolor="#050816", plot_bgcolor="#0f172a",
        font_color="white", title_font_size=13,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_compare, use_container_width=True)

with col_box:
    fig_box = px.box(
        exp_data,
        x=col_key, y="engagement_rate",
        color=col_key,
        points="outliers",
        color_discrete_sequence=["#34d399", "#60a5fa"],
        labels={col_key: "", "engagement_rate": "Engagement Rate (%)"},
        title="Engagement Rate Distribution (with outliers)"
    )
    fig_box.update_layout(
        height=360, template="plotly_dark",
        paper_bgcolor="#050816", plot_bgcolor="#0f172a",
        font_color="white", title_font_size=13,
        showlegend=False, margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_box, use_container_width=True)

# Statistical significance
if len(group_a) > 10 and len(group_b) > 10:
    t_stat, p_val = stats.ttest_ind(group_a["engagement_rate"], group_b["engagement_rate"])
    sig = p_val < 0.05
    st.markdown(f"""
    <div style="background:rgba({'52,211,153' if sig else '148,163,184'},0.08);
    border:1px solid rgba({'52,211,153' if sig else '148,163,184'},0.25);
    border-radius:12px;padding:14px 20px;font-size:14px;color:#e2e8f0">
        <b>Statistical Significance Test (t-test):</b>
        p-value = {p_val:.4f} →
        <b style="color:{'#34d399' if sig else '#94a3b8'}">
            {'Statistically Significant (p < 0.05) ✅' if sig else 'Not Yet Significant (need more data) ⚠️'}
        </b>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# ALL EXPERIMENTS OVERVIEW
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🏆 All Experiment Results at a Glance</div>', unsafe_allow_html=True)

if res_df is not None and not res_df.empty:
    # Build winner summary
    winner_summary = []
    exp_col = "experiment" if "experiment" in res_df.columns else None

    if exp_col:
        for exp in res_df[exp_col].unique():
            group = res_df[res_df[exp_col] == exp]
            if "winner" in group.columns:
                winners = group[group["winner"] == True]
                if len(winners) > 0:
                    w = winners.iloc[0]
                    losers = group[group["winner"] == False]
                    l_eng = losers.iloc[0]["avg_engagement"] if len(losers) > 0 else 0
                    uplift_pct = abs((w["avg_engagement"] - l_eng) / max(l_eng, 0.001) * 100)
                    winner_summary.append({
                        "Experiment": exp,
                        "Winner": w.get("variant_label", w.get("variant", "")),
                        "Winner Engagement %": round(float(w["avg_engagement"]), 2),
                        "Uplift %": round(uplift_pct, 1),
                        "Winner Avg Views": int(w["avg_views"]),
                    })

    if winner_summary:
        ws_df = pd.DataFrame(winner_summary)

        fig_all = px.bar(
            ws_df.sort_values("Winner Engagement %", ascending=True),
            x="Winner Engagement %", y="Experiment",
            orientation="h",
            color="Uplift %",
            color_continuous_scale="Greens",
            text=ws_df.sort_values("Winner Engagement %", ascending=True)["Winner Engagement %"].apply(lambda v: f"{v:.2f}%"),
            hover_data={"Winner": True, "Uplift %": True, "Winner Avg Views": True},
            title="All Experiments — Winner Engagement Rate"
        )
        fig_all.update_traces(textposition="outside", textfont_size=11)
        fig_all.update_layout(
            height=380, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14,
            margin=dict(l=0, r=80, t=40, b=0)
        )
        st.plotly_chart(fig_all, use_container_width=True)

        st.dataframe(
            ws_df.sort_values("Uplift %", ascending=False),
            use_container_width=True, height=280, hide_index=True
        )

# ─────────────────────────────────────────
# CHANNEL-LEVEL ANALYSIS
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📺 Performance by Channel</div>', unsafe_allow_html=True)

if "channel" in ab_df.columns and "engagement_rate" in ab_df.columns:
    channel_perf = (
        ab_df.groupby("channel")
        .agg(avg_engagement=("engagement_rate", "mean"),
             avg_views=("views", "mean"),
             video_count=("title", "count"))
        .sort_values("avg_engagement", ascending=False)
        .head(10)
        .reset_index()
    )
    channel_perf["channel_short"] = channel_perf["channel"].apply(
        lambda x: x[:20] + "..." if len(x) > 20 else x
    )
    fig_ch = px.bar(
        channel_perf, x="avg_engagement", y="channel_short",
        orientation="h",
        color="avg_views", color_continuous_scale="Blues",
        text=channel_perf["avg_engagement"].apply(lambda v: f"{v:.2f}%"),
        labels={"avg_engagement": "Avg Engagement (%)", "channel_short": ""},
        title="Top 10 Channels by Engagement (all experiments combined)"
    )
    fig_ch.update_traces(textposition="outside", textfont_size=11)
    fig_ch.update_layout(
        height=360, template="plotly_dark",
        paper_bgcolor="#050816", plot_bgcolor="#0f172a",
        font_color="white", title_font_size=14,
        margin=dict(l=0, r=80, t=40, b=0)
    )
    st.plotly_chart(fig_ch, use_container_width=True)

# ─────────────────────────────────────────
# ACTIONABLE RECOMMENDATIONS
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📌 Data-Backed Strategic Recommendations</div>', unsafe_allow_html=True)

# Compute real data-driven recs
short_eng = ab_df[ab_df["experiment"] == "Format: Short vs Long"].groupby(
    "variant_label" if "variant_label" in ab_df.columns else "variant"
)["engagement_rate"].mean() if "Format: Short vs Long" in ab_df["experiment"].values else None

recommendations = []

if winner_summary:
    for item in winner_summary[:6]:
        recommendations.append({
            "insight": f"{item['Experiment']} → Use **{item['Winner']}** for {item['Uplift %']:.1f}% better engagement",
            "color": "#34d399"
        })

for rec in recommendations:
    st.markdown(f"""
    <div style="background:rgba(52,211,153,0.06);border:1px solid rgba(52,211,153,0.2);
    border-radius:10px;padding:14px 18px;margin-bottom:8px;font-size:15px;color:#e2e8f0">
        ✅ {rec['insight']}
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# RAW DATA
# ─────────────────────────────────────────

with st.expander("View Raw A/B Dataset"):
    display_cols = [c for c in ["experiment","variant","variant_label","title","channel",
                                 "views","likes","comments","engagement_rate","viral_score"]
                    if c in ab_df.columns]
    st.dataframe(ab_df[display_cols].sort_values("engagement_rate", ascending=False),
                 use_container_width=True, height=400, hide_index=True)

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#334155;font-size:13px'>"
    "SMA Platform • A/B Testing Framework • UNLOX Academy"
    "</div>",
    unsafe_allow_html=True
)