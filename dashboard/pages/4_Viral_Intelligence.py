import streamlit as st
import pandas as pd
import plotly.express as px
import os
import numpy as np

# ---------------- PATHS ----------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

VIRAL_PATH = os.path.join(BASE_DIR, "data", "viral_scores.csv")
YOUTUBE_PATH = os.path.join(BASE_DIR, "data", "youtube_data.csv")

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Viral Intelligence | SMA Platform",
    page_icon="🚀",
    layout="wide"
)

# ---------------- THEME ----------------

st.markdown("""
<style>
.stApp {
    background-color: #050816;
    color: white;
}

.page-header {
    font-size: 42px;
    font-weight: 800;
    background: linear-gradient(90deg, #f97316, #fb7185, #a78bfa);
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

.metric-label {
    font-size: 12px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    color: white;
    margin: 6px 0;
}

.metric-sub {
    font-size: 12px;
    color: #34d399;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: white;
    margin: 32px 0 16px;
    padding-left: 12px;
    border-left: 4px solid #fb7185;
}

.insight-card {
    background: rgba(249,115,22,0.08);
    border: 1px solid rgba(249,115,22,0.22);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 10px;
    color: #e2e8f0;
}

.viral-pill {
    display: inline-block;
    background: rgba(251,113,133,0.14);
    border: 1px solid rgba(251,113,133,0.25);
    color: #fda4af;
    border-radius: 999px;
    padding: 6px 14px;
    margin: 4px 6px 0 0;
    font-size: 12px;
}

section[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid rgba(255,255,255,0.06);
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    try:
        df = pd.read_csv(VIRAL_PATH)
    except FileNotFoundError:
        df = pd.read_csv(YOUTUBE_PATH)
        if "viral_score" not in df.columns:
            df["viral_score"] = (
                (df["views"] * 0.5) +
                (df["likes"] * 0.3) +
                (df["comments"] * 0.2)
            )

    # Safe conversions
    numeric_cols = ["views", "likes", "comments", "engagement_rate", "viral_score"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "published_at" in df.columns:
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")

    if "short_title" not in df.columns and "title" in df.columns:
        df["short_title"] = df["title"].apply(
            lambda x: x[:55] + "..." if len(str(x)) > 55 else str(x)
        )

    if "category" not in df.columns:
        df["category"] = "All"

    return df


df = load_data()

if df.empty:
    st.error("No viral data found. Please run your data pipeline first.")
    st.stop()

# ---------------- SIDEBAR FILTERS ----------------

st.sidebar.markdown("## 🎛️ Filters")

channels = ["All"] + sorted(df["channel"].dropna().unique().tolist())
selected_channel = st.sidebar.selectbox("Select Channel", channels)

if "category" in df.columns:
    categories = ["All"] + sorted(df["category"].dropna().unique().tolist())
    selected_category = st.sidebar.selectbox("Select Category", categories)
else:
    selected_category = "All"

min_viral = float(df["viral_score"].min())
max_viral = float(df["viral_score"].max())

viral_range = st.sidebar.slider(
    "Viral Score Range",
    min_value=float(min_viral),
    max_value=float(max_viral),
    value=(float(min_viral), float(max_viral))
)

min_views = st.sidebar.number_input(
    "Minimum Views",
    min_value=0,
    value=0,
    step=100000,
    format="%d"
)

filtered = df.copy()

if selected_channel != "All":
    filtered = filtered[filtered["channel"] == selected_channel]

if selected_category != "All":
    filtered = filtered[filtered["category"] == selected_category]

filtered = filtered[
    (filtered["viral_score"] >= viral_range[0]) &
    (filtered["viral_score"] <= viral_range[1]) &
    (filtered["views"] >= min_views)
].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Showing:** {len(filtered)} / {len(df)} videos")

# ---------------- HEADER ----------------

st.markdown(
    '<div class="page-header">🚀 Viral Intelligence Engine</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="page-sub">Track virality patterns, breakout content signals, and engagement momentum across creator videos</div>',
    unsafe_allow_html=True
)

# ---------------- KPI SECTION ----------------

highest_viral = filtered["viral_score"].max()
avg_viral = filtered["viral_score"].mean()
avg_engagement = filtered["engagement_rate"].mean() if "engagement_rate" in filtered.columns else np.nan

if "channel" in filtered.columns and not filtered.empty:
    top_channel = filtered.groupby("channel")["viral_score"].sum().idxmax()
else:
    top_channel = "N/A"

viral_threshold = filtered["viral_score"].quantile(0.80)
high_viral_count = int((filtered["viral_score"] >= viral_threshold).sum())

c1, c2, c3, c4, c5 = st.columns(5)

kpis = [
    (c1, "🚀", "Highest Viral Score", f"{highest_viral:,.0f}", "top breakout content"),
    (c2, "📊", "Average Viral Score", f"{avg_viral:,.0f}", "all filtered videos"),
    (c3, "🔥", "High Viral Videos", f"{high_viral_count}", "top 20% threshold"),
    (c4, "📈", "Avg Engagement", f"{avg_engagement:.2f}%" if pd.notna(avg_engagement) else "N/A", "engagement momentum"),
    (c5, "🏆", "Top Channel", top_channel[:14] if top_channel != "N/A" else "N/A", "by viral strength"),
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

# ---------------- VIRAL LEADERBOARD ----------------

st.markdown(
    '<div class="section-title">🏆 Top Viral Videos</div>',
    unsafe_allow_html=True
)

top10 = filtered.sort_values("viral_score", ascending=False).head(10).copy()

if not top10.empty:
    fig_top = px.bar(
        top10,
        x="viral_score",
        y="short_title",
        orientation="h",
        color="engagement_rate" if "engagement_rate" in top10.columns else "viral_score",
        color_continuous_scale="Plasma",
        text=top10["viral_score"].apply(lambda v: f"{v:,.0f}"),
        hover_data={
            "channel": True,
            "views": True,
            "likes": True,
            "comments": True
        },
        labels={
            "viral_score": "Viral Score",
            "short_title": "",
            "engagement_rate": "Engagement Rate"
        },
        title="Viral Score Leaderboard"
    )

    fig_top.update_traces(textposition="outside", textfont_size=11)
    fig_top.update_layout(
        height=420,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        coloraxis_showscale=True,
        margin=dict(l=0, r=80, t=10, b=10),
        yaxis=dict(tickfont=dict(size=11)),
        showlegend=False
    )

    st.plotly_chart(fig_top, use_container_width=True)

# ---------------- VIRAL DISTRIBUTION ----------------

st.markdown(
    '<div class="section-title">📊 Viral Score Distribution</div>',
    unsafe_allow_html=True
)

col_a, col_b = st.columns(2)

with col_a:
    fig_hist = px.histogram(
        filtered,
        x="viral_score",
        nbins=25,
        color_discrete_sequence=["#fb7185"],
        title="Distribution of Viral Scores",
        labels={"viral_score": "Viral Score"}
    )
    fig_hist.update_layout(
        height=360,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        bargap=0.05,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_b:
    if "engagement_rate" in filtered.columns:
        fig_scatter = px.scatter(
            filtered,
            x="engagement_rate",
            y="viral_score",
            size="views",
            color="channel",
            hover_name="short_title",
            hover_data={"views": True, "likes": True, "comments": True},
            title="Engagement vs Viral Score",
            labels={
                "engagement_rate": "Engagement Rate (%)",
                "viral_score": "Viral Score"
            }
        )
        fig_scatter.update_layout(
            height=360,
            template="plotly_dark",
            paper_bgcolor="#050816",
            plot_bgcolor="#0f172a",
            font_color="white",
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# ---------------- VIRAL CATEGORIES ----------------

st.markdown(
    '<div class="section-title">🧠 Viral Content Segments</div>',
    unsafe_allow_html=True
)

def viral_bucket(score):
    if score >= filtered["viral_score"].quantile(0.90):
        return "Mega Viral"
    elif score >= filtered["viral_score"].quantile(0.70):
        return "High Momentum"
    elif score >= filtered["viral_score"].quantile(0.50):
        return "Rising"
    elif score >= filtered["viral_score"].quantile(0.25):
        return "Average"
    else:
        return "Low Reach"

filtered["viral_bucket"] = filtered["viral_score"].apply(viral_bucket)

bucket_counts = (
    filtered["viral_bucket"]
    .value_counts()
    .reindex(["Mega Viral", "High Momentum", "Rising", "Average", "Low Reach"])
    .dropna()
    .reset_index()
)
bucket_counts.columns = ["viral_bucket", "count"]

col1, col2 = st.columns(2)

with col1:
    fig_bucket = px.pie(
        bucket_counts,
        values="count",
        names="viral_bucket",
        hole=0.5,
        title="Viral Content Segments",
        color_discrete_sequence=px.colors.sequential.RdPu
    )
    fig_bucket.update_layout(
        height=400,
        template="plotly_dark",
        paper_bgcolor="#050816",
        font_color="white"
    )
    st.plotly_chart(fig_bucket, use_container_width=True)

with col2:
    st.markdown("### Segment Definitions")
    st.markdown(
        '<div class="viral-pill">Mega Viral</div>'
        '<div class="viral-pill">High Momentum</div>'
        '<div class="viral-pill">Rising</div>'
        '<div class="viral-pill">Average</div>'
        '<div class="viral-pill">Low Reach</div>',
        unsafe_allow_html=True
    )
    st.write("")
    st.markdown("""
    - **Mega Viral** → top 10% viral score
    - **High Momentum** → top 10–30%
    - **Rising** → 50–70%
    - **Average** → middle range content
    - **Low Reach** → needs strategy improvement
    """)

# ---------------- AI INSIGHTS ----------------

st.markdown(
    '<div class="section-title">🧠 AI Insights</div>',
    unsafe_allow_html=True
)

best_video = filtered.loc[filtered["viral_score"].idxmax()] if not filtered.empty else None
best_engagement_video = filtered.loc[filtered["engagement_rate"].idxmax()] if "engagement_rate" in filtered.columns and not filtered.empty else None

if best_video is not None:
    st.markdown(f"""
    <div class="insight-card">
        🚀 <b>Most Viral Video:</b><br><br>
        {best_video['short_title']}<br><br>
        Viral Score: <b>{best_video['viral_score']:,.0f}</b> | Views: <b>{best_video['views']:,}</b>
    </div>
    """, unsafe_allow_html=True)

if best_engagement_video is not None:
    st.markdown(f"""
    <div class="insight-card">
        🔥 <b>Highest Engagement Video:</b><br><br>
        {best_engagement_video['short_title']}<br><br>
        Engagement Rate: <b>{best_engagement_video['engagement_rate']:.2f}%</b>
    </div>
    """, unsafe_allow_html=True)

top_channel_views = (
    filtered.groupby("channel")["views"]
    .sum()
    .sort_values(ascending=False)
    .head(1)
)

if not top_channel_views.empty:
    channel_name = top_channel_views.index[0]
    st.markdown(f"""
    <div class="insight-card">
        🏆 <b>Dominant Channel by Views:</b><br><br>
        {channel_name}<br><br>
        Total Views: <b>{top_channel_views.iloc[0]:,}</b>
    </div>
    """, unsafe_allow_html=True)

# ---------------- RAW DATA ----------------

st.markdown(
    '<div class="section-title">📂 Raw Viral Dataset</div>',
    unsafe_allow_html=True
)

with st.expander("View Viral Dataset"):
    display_cols = [
        c for c in [
            "title", "short_title", "channel", "views", "likes",
            "comments", "engagement_rate", "viral_score", "viral_bucket",
            "keyword", "category", "published_at"
        ] if c in filtered.columns
    ]
    st.dataframe(
        filtered[display_cols].sort_values("viral_score", ascending=False),
        use_container_width=True,
        height=450
    )

# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    """
    <div style='text-align:center;color:#334155;font-size:13px'>
    SMA Platform • Viral Intelligence Engine • UNLOX Academy
    </div>
    """,
    unsafe_allow_html=True
)