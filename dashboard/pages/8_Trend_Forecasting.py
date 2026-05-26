"""
8_Trend_Forecasting.py
======================
Module 7 — Trend Forecasting Engine
Shows which content topics are RISING vs DECLINING,
and predicts what will be popular before it goes mainstream.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Trend Forecasting | SMA",
    page_icon="📡",
    layout="wide"
)

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR       = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR       = os.path.join(BASE_DIR, "data")
TREND_PATH     = os.path.join(DATA_DIR, "trend_forecast.csv")
MOMENTUM_PATH  = os.path.join(DATA_DIR, "topic_momentum.csv")
STRUGGLE_PATH  = os.path.join(DATA_DIR, "emerging_struggles.csv")

# ─────────────────────────────────────────
# THEME
# ─────────────────────────────────────────

st.markdown("""
<style>
.stApp { background-color: #050816; color: white; }

.page-header {
    font-size: 42px; font-weight: 800;
    background: linear-gradient(90deg, #fb923c, #f472b6, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}
.page-sub { font-size: 16px; color: #64748b; margin-bottom: 30px; }

.trend-card {
    border-radius: 16px; padding: 18px 22px; margin-bottom: 14px;
}
.trend-rising  { background: rgba(52,211,153,0.08); border: 1px solid rgba(52,211,153,0.25); }
.trend-stable  { background: rgba(96,165,250,0.08); border: 1px solid rgba(96,165,250,0.25); }
.trend-decline { background: rgba(248,113,113,0.08); border: 1px solid rgba(248,113,113,0.25); }
.trend-topic   { font-size: 18px; font-weight: 700; color: white; }
.trend-meta    { font-size: 13px; color: #94a3b8; margin-top: 6px; }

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
    border-left: 4px solid #fb923c;
}

.ahead-box {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 1px solid rgba(129,140,248,0.3);
    border-radius: 16px; padding: 22px; margin-bottom: 14px;
}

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
        trend    = pd.read_csv(TREND_PATH)
        momentum = pd.read_csv(MOMENTUM_PATH)
        struggle = pd.read_csv(STRUGGLE_PATH)
        return trend, momentum, struggle
    except FileNotFoundError:
        return None, None, None

trend_df, momentum_df, struggle_df = load_data()

if trend_df is None:
    st.error("Trend data not found. Run `scripts/trend_forecasting.py` first.")
    st.stop()

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────

st.markdown('<div class="page-header">📡 Trend Forecasting Engine</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Detect which content topics are rising BEFORE they become mainstream. '
    'Stay ahead of your audience\'s evolving interests.</div>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────

rising_count    = (trend_df["trend_velocity"] > 10).sum()
declining_count = (trend_df["trend_velocity"] < -10).sum()
stable_count    = len(trend_df) - rising_count - declining_count
top_topic_row   = trend_df.loc[trend_df["trend_velocity"].idxmax()]
topics_tracked  = len(trend_df)

c1, c2, c3, c4, c5 = st.columns(5)
kpis = [
    (c1, "📡", "Topics Tracked", str(topics_tracked), "across all content"),
    (c2, "🚀", "Rising Topics",  str(int(rising_count)), "gaining momentum"),
    (c3, "➡️",  "Stable Topics",  str(int(stable_count)), "consistent performance"),
    (c4, "📉", "Declining", str(int(declining_count)), "losing traction"),
    (c5, "🔥", "Hottest Topic", top_topic_row["topic"][:12], f"velocity +{top_topic_row['trend_velocity']:.1f}"),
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
# TREND VELOCITY CHART
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📈 Topic Trend Velocity</div>', unsafe_allow_html=True)
st.caption("Trend Velocity = combined growth in video volume + engagement rate (recent 6mo vs older)")

trend_sorted = trend_df.sort_values("trend_velocity", ascending=True)
trend_sorted["color"] = trend_sorted["trend_velocity"].apply(
    lambda v: "#34d399" if v > 10 else ("#facc15" if v > -10 else "#f87171")
)

fig_velocity = go.Figure(go.Bar(
    x=trend_sorted["trend_velocity"],
    y=trend_sorted["topic"],
    orientation="h",
    marker_color=trend_sorted["color"],
    text=[f"{v:+.1f}" for v in trend_sorted["trend_velocity"]],
    textposition="outside",
    textfont=dict(color="white", size=11),
    hovertemplate=(
        "<b>%{y}</b><br>"
        "Trend Velocity: %{x:+.1f}<br>"
        "<extra></extra>"
    )
))

fig_velocity.add_vline(x=0, line_color="white", line_width=1, line_dash="dash")
fig_velocity.update_layout(
    height=420, template="plotly_dark",
    paper_bgcolor="#050816", plot_bgcolor="#0f172a",
    font_color="white", title_font_size=14,
    margin=dict(l=0, r=80, t=10, b=0),
    xaxis_title="Trend Velocity Score",
    yaxis_title="",
)
st.plotly_chart(fig_velocity, use_container_width=True)

# ─────────────────────────────────────────
# MONTHLY TOPIC MOMENTUM (TIME SERIES)
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📅 Monthly Topic Momentum Over Time</div>', unsafe_allow_html=True)

if momentum_df is not None and not momentum_df.empty:
    sidebar_topics = sorted(momentum_df["topic"].unique())
    default_topics = sidebar_topics[:5] if len(sidebar_topics) >= 5 else sidebar_topics

    selected_topics = st.multiselect(
        "Select Topics to Compare",
        options=sidebar_topics,
        default=default_topics
    )

    if selected_topics:
        momentum_filtered = momentum_df[momentum_df["topic"].isin(selected_topics)]
        momentum_filtered = momentum_filtered.sort_values("year_month")

        fig_momentum = px.line(
            momentum_filtered,
            x="year_month",
            y="avg_engagement",
            color="topic",
            markers=True,
            labels={"year_month": "Month", "avg_engagement": "Avg Engagement (%)", "topic": "Topic"},
            title="Engagement Trend Over Time by Topic"
        )
        fig_momentum.update_layout(
            height=420, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14,
            xaxis_tickangle=-45,
            margin=dict(l=0, r=0, t=40, b=60),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_momentum, use_container_width=True)

        # Also show video volume over time
        fig_vol = px.bar(
            momentum_filtered,
            x="year_month",
            y="video_count",
            color="topic",
            barmode="stack",
            labels={"year_month": "Month", "video_count": "Number of Videos", "topic": "Topic"},
            title="Content Volume Over Time by Topic"
        )
        fig_vol.update_layout(
            height=320, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14,
            xaxis_tickangle=-45,
            margin=dict(l=0, r=0, t=40, b=60),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_vol, use_container_width=True)

# ─────────────────────────────────────────
# EMERGING STRUGGLE TOPICS
# ─────────────────────────────────────────

st.markdown('<div class="section-title">⚡ Emerging "Struggle Topics" — Before They Peak</div>', unsafe_allow_html=True)
st.caption(
    "These are the relatable problems/themes your audience is increasingly searching for. "
    "Create content around these NOW to get ahead of the wave."
)

if struggle_df is not None and not struggle_df.empty:
    col_chart, col_list = st.columns([3, 2])

    with col_chart:
        fig_struggle = px.bar(
            struggle_df.head(15),
            x="trend_score",
            y="keyword",
            orientation="h",
            color="theme",
            text=struggle_df.head(15)["trend_score"].apply(lambda v: f"{v:+.1f}"),
            labels={"trend_score": "Trend Score", "keyword": "Struggle Topic", "theme": "Theme"},
            title="Struggle Topic Trend Scores",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_struggle.add_vline(x=0, line_color="white", line_dash="dash", line_width=1)
        fig_struggle.update_traces(textposition="outside", textfont_size=10)
        fig_struggle.update_layout(
            height=480, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14,
            margin=dict(l=0, r=80, t=40, b=0),
        )
        st.plotly_chart(fig_struggle, use_container_width=True)

    with col_list:
        st.markdown("**Status Legend:**")
        st.markdown("""
        - **Emerging** (score > 20): Create content NOW
        - **Growing** (score > 0): Trending upward
        - **Stable** (score -20 to 0): Consistent demand
        - **Fading** (score < -20): Losing audience interest
        """)
        st.markdown("<br>", unsafe_allow_html=True)

        for _, row in struggle_df.head(10).iterrows():
            status     = str(row["status"])
            css_class  = "trend-rising" if "Emerging" in status or "Growing" in status else \
                         ("trend-stable" if "Stable" in status else "trend-decline")
            st.markdown(f"""
            <div class="trend-card {css_class}">
                <div class="trend-topic">{status}  <b>"{row['keyword']}"</b></div>
                <div class="trend-meta">
                    Theme: {row['theme']} &nbsp;|&nbsp;
                    Recent mentions: {int(row['recent_mentions'])} &nbsp;|&nbsp;
                    Engagement: {row['recent_avg_engagement']:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# BE AHEAD OF THE CURVE
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🔮 Be Ahead of the Curve</div>', unsafe_allow_html=True)
st.markdown("These topics are gaining traction but haven't peaked yet — ideal window to create content.")

if struggle_df is not None:
    emerging = struggle_df[struggle_df["trend_score"] > 0].head(6)

    cols = st.columns(3)
    for i, (_, row) in enumerate(emerging.iterrows()):
        with cols[i % 3]:
            prob = min(int(50 + row["trend_score"]), 99)
            st.markdown(f"""
            <div class="ahead-box">
                <div style="font-size:12px;color:#a5b4fc;text-transform:uppercase;letter-spacing:1px">
                    {row['theme']}
                </div>
                <div style="font-size:26px;font-weight:800;color:white;margin:8px 0">
                    "{row['keyword']}"
                </div>
                <div style="font-size:13px;color:#c7d2fe">
                    Trend Score: <b>{row['trend_score']:+.1f}</b><br>
                    Breakout probability: <b>{prob}%</b><br>
                    Recent engagement: <b>{row['recent_avg_engagement']:.2f}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# TOPIC BREAKOUT PROBABILITY TABLE
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📊 Full Trend Report</div>', unsafe_allow_html=True)

display_cols = ["topic", "trend_direction", "trend_velocity", "breakout_probability",
                "count_recent", "avg_engagement_recent", "count_older", "avg_engagement_older"]
available    = [c for c in display_cols if c in trend_df.columns]

with st.expander("View Full Trend Data Table"):
    st.dataframe(
        trend_df[available].rename(columns={
            "topic": "Topic",
            "trend_direction": "Direction",
            "trend_velocity": "Velocity",
            "breakout_probability": "Breakout %",
            "count_recent": "Recent Videos",
            "avg_engagement_recent": "Recent Eng %",
            "count_older": "Older Videos",
            "avg_engagement_older": "Older Eng %",
        }).sort_values("Velocity", ascending=False),
        use_container_width=True, height=400, hide_index=True
    )

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#334155;font-size:13px'>"
    "SMA Platform • Trend Forecasting Engine • UNLOX Academy"
    "</div>",
    unsafe_allow_html=True
)
