import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# ---------------- PATH SETUP ----------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "youtube_data.csv")

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Overview | SMA Platform",
    page_icon="📊",
    layout="wide"
)

# ---------------- THEME ----------------

st.markdown("""
<style>
.stApp { background-color: #050816; color: white; }

.page-header {
    font-size: 42px;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}

.page-sub {
    font-size: 16px;
    color: #64748b;
    margin-bottom: 30px;
}

.kpi-card {
    background: linear-gradient(145deg, #0f172a, #1e293b);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 24px 20px;
    text-align: center;
}

.kpi-label {
    font-size: 13px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
}

.kpi-value {
    font-size: 32px;
    font-weight: 800;
    color: white;
    margin-bottom: 4px;
}

.kpi-delta {
    font-size: 13px;
    color: #34d399;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: white;
    margin: 32px 0 16px 0;
    padding-left: 12px;
    border-left: 4px solid #6366f1;
}

.insight-pill {
    display: inline-block;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 20px;
    padding: 6px 16px;
    font-size: 13px;
    color: #a5b4fc;
    margin: 4px;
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
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        df = pd.read_csv("data/youtube_data.csv")

    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df["year"]         = df["published_at"].dt.year
    df["month"]        = df["published_at"].dt.to_period("M").astype(str)
    df["short_title"]  = df["title"].apply(lambda x: x[:48] + "…" if len(str(x)) > 48 else x)
    df["likes_per_view"]    = (df["likes"]    / df["views"].replace(0, 1) * 100).round(2)
    df["comments_per_view"] = (df["comments"] / df["views"].replace(0, 1) * 100).round(4)
    return df

df = load_data()

# ---------------- SIDEBAR FILTERS ----------------

st.sidebar.markdown("## 🎛️ Filters")

all_channels = sorted(df["channel"].unique())
selected_channels = st.sidebar.multiselect(
    "Select Channels",
    options=all_channels,
    default=all_channels
)

year_min = int(df["year"].min())
year_max = int(df["year"].max())
year_range = st.sidebar.slider(
    "Year Range",
    min_value=year_min,
    max_value=year_max,
    value=(year_min, year_max)
)

view_threshold = st.sidebar.number_input(
    "Min Views Filter",
    min_value=0,
    value=0,
    step=100000,
    format="%d"
)

# Apply filters
filtered = df[
    (df["channel"].isin(selected_channels)) &
    (df["year"] >= year_range[0]) &
    (df["year"] <= year_range[1]) &
    (df["views"] >= view_threshold)
].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Showing:** {len(filtered)} / {len(df)} videos")

# ---------------- HEADER ----------------

st.markdown('<div class="page-header">📊 Platform Overview</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Complete performance snapshot across all tracked creators and videos</div>', unsafe_allow_html=True)

# ---------------- KPI CARDS ----------------

total_views      = filtered["views"].sum()
total_likes      = filtered["likes"].sum()
total_comments   = filtered["comments"].sum()
avg_engagement   = filtered["engagement_rate"].mean()
top_channel      = filtered.groupby("channel")["views"].sum().idxmax() if not filtered.empty else "N/A"
total_videos     = len(filtered)

c1, c2, c3, c4, c5, c6 = st.columns(6)

kpis = [
    (c1, "👀", "Total Views",     f"{total_views/1e6:.1f}M",  "across all videos"),
    (c2, "👍", "Total Likes",     f"{total_likes/1e3:.0f}K",  "combined reactions"),
    (c3, "💬", "Total Comments",  f"{total_comments:,}",       "audience responses"),
    (c4, "🔥", "Avg Engagement",  f"{avg_engagement:.2f}%",    "likes + comments / views"),
    (c5, "🎬", "Videos Tracked",  str(total_videos),           "in current filter"),
    (c6, "🏆", "Top Channel",     top_channel[:14] if top_channel != "N/A" else "N/A", "by total views"),
]

for col, icon, label, value, sub in kpis:
    with col:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{icon} {label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------- ROW 1: Top Videos + Channel Breakdown ----------------

st.markdown('<div class="section-title">🏆 Top Performing Videos by Views</div>', unsafe_allow_html=True)

col_left, col_right = st.columns([3, 2])

with col_left:
    top10 = filtered.sort_values("views", ascending=False).head(10)

    fig_top = px.bar(
        top10,
        x="views",
        y="short_title",
        orientation="h",
        color="engagement_rate",
        color_continuous_scale="Viridis",
        text=top10["views"].apply(lambda v: f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.0f}K"),
        hover_data={"channel": True, "likes": True, "comments": True},
        labels={"views": "Views", "short_title": "", "engagement_rate": "Engagement %"}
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
    )
    st.plotly_chart(fig_top, use_container_width=True)

with col_right:
    channel_views = (
        filtered.groupby("channel")["views"]
        .sum()
        .sort_values(ascending=False)
        .head(8)
        .reset_index()
    )
    channel_views["channel_short"] = channel_views["channel"].apply(
        lambda x: x[:20] + "…" if len(x) > 20 else x
    )

    fig_ch = px.pie(
        channel_views,
        values="views",
        names="channel_short",
        hole=0.5,
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    fig_ch.update_traces(
        textposition="outside",
        textinfo="percent+label",
        textfont_size=11
    )
    fig_ch.update_layout(
        height=420,
        template="plotly_dark",
        paper_bgcolor="#050816",
        font_color="white",
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0),
        annotations=[dict(text="Views<br>Share", x=0.5, y=0.5,
                          font_size=14, font_color="white", showarrow=False)]
    )
    st.plotly_chart(fig_ch, use_container_width=True)

# ---------------- ROW 2: Engagement + Views over Time ----------------

st.markdown('<div class="section-title">📈 Engagement Analysis</div>', unsafe_allow_html=True)

col_a, col_b = st.columns(2)

with col_a:
    # Scatter: Views vs Engagement Rate
    fig_scatter = px.scatter(
        filtered,
        x="views",
        y="engagement_rate",
        size="likes",
        color="channel",
        hover_name="short_title",
        hover_data={"views": True, "likes": True, "engagement_rate": True},
        labels={"views": "Views", "engagement_rate": "Engagement Rate (%)"},
        title="Views vs Engagement Rate (bubble = likes)"
    )
    fig_scatter.update_layout(
        height=380,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        showlegend=False,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_b:
    # Channel avg engagement comparison (Top 10 channels for visual clarity)
    ch_eng = (
        filtered.groupby("channel")
        .agg(avg_eng=("engagement_rate", "mean"), video_count=("title", "count"))
        .sort_values("avg_eng", ascending=False)
        .head(10)
        .reset_index()
    )
    ch_eng["channel_short"] = ch_eng["channel"].apply(
        lambda x: x[:18] + "…" if len(x) > 18 else x
    )

    fig_eng = px.bar(
        ch_eng,
        x="channel_short",
        y="avg_eng",
        color="avg_eng",
        text=ch_eng["avg_eng"].apply(lambda v: f"{v:.2f}%"),
        color_continuous_scale="Plasma",
        labels={"channel_short": "Channel", "avg_eng": "Avg Engagement (%)"},
        title="Top 10 Channels by Average Engagement Rate"
    )
    fig_eng.update_traces(textposition="outside", textfont_size=10)
    fig_eng.update_layout(
        height=380,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        showlegend=False,
        xaxis_tickangle=-30,
        margin=dict(l=0, r=0, t=40, b=60)
    )
    st.plotly_chart(fig_eng, use_container_width=True)

# ---------------- ROW 3: Views Over Time ----------------

st.markdown('<div class="section-title">🕐 Content Timeline</div>', unsafe_allow_html=True)

timeline_df = (
    filtered.dropna(subset=["published_at"])
    .sort_values("published_at")
    .copy()
)

if not timeline_df.empty:
    fig_time = px.scatter(
        timeline_df,
        x="published_at",
        y="views",
        color="channel",
        size="engagement_rate",
        hover_name="short_title",
        labels={"published_at": "Published Date", "views": "Views"},
        title="Views Distribution Over Time (bubble = engagement rate)"
    )
    fig_time.update_layout(
        height=360,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        showlegend=False,  # Hidden legend to prevent overlap; hover provides details
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_time, use_container_width=True)

# ---------------- ROW 4: Distribution ----------------

st.markdown('<div class="section-title">📊 Views Distribution</div>', unsafe_allow_html=True)

col_hist, col_box = st.columns(2)

with col_hist:
    fig_hist = px.histogram(
        filtered,
        x="views",
        nbins=20,
        color_discrete_sequence=["#6366f1"],
        labels={"views": "Views", "count": "Number of Videos"},
        title="Views Frequency Distribution"
    )
    fig_hist.update_layout(
        height=340,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        bargap=0.05,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_box:
    top_channels = filtered["channel"].value_counts().head(6).index.tolist()
    box_df = filtered[filtered["channel"].isin(top_channels)]

    fig_box = px.box(
        box_df,
        x="channel",
        y="views",
        color="channel",
        points="all",
        labels={"channel": "", "views": "Views"},
        title="Views Spread by Channel (top 6)"
    )
    fig_box.update_layout(
        height=340,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        showlegend=False,
        xaxis_tickangle=-20,
        margin=dict(l=0, r=0, t=40, b=60)
    )
    st.plotly_chart(fig_box, use_container_width=True)

# ---------------- KEY INSIGHTS ----------------

st.markdown('<div class="section-title">💡 Key Insights</div>', unsafe_allow_html=True)

best_video     = filtered.loc[filtered["views"].idxmax()]
best_eng_video = filtered.loc[filtered["engagement_rate"].idxmax()]
most_liked     = filtered.loc[filtered["likes"].idxmax()]

insights = [
    f"🏆 Most viewed: <b>{best_video['short_title']}</b> — {best_video['views']/1e6:.1f}M views",
    f"🔥 Highest engagement: <b>{best_eng_video['short_title']}</b> — {best_eng_video['engagement_rate']:.2f}%",
    f"👍 Most liked: <b>{most_liked['short_title']}</b> — {most_liked['likes']/1e3:.0f}K likes",
    f"📺 Dominant channel: <b>{top_channel}</b> with the most total views",
    f"📊 Average engagement across {total_videos} videos: <b>{avg_engagement:.2f}%</b>",
]

for insight in insights:
    st.markdown(
        f"<div style='background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);"
        f"border-radius:10px;padding:12px 18px;margin-bottom:8px;font-size:15px;color:#e2e8f0'>"
        f"{insight}</div>",
        unsafe_allow_html=True
    )

# ---------------- RAW DATA TABLE ----------------

with st.expander("📂 View Full Dataset"):
    display_cols = ["title", "channel", "views", "likes", "comments",
                    "engagement_rate", "viral_score", "published_at"]
    st.dataframe(
        filtered[display_cols].sort_values("views", ascending=False),
        use_container_width=True,
        height=400
    )

# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#334155;font-size:13px'>"
    "SMA Platform • Data-Driven Social Engagement Initiative • UNLOX Academy"
    "</div>",
    unsafe_allow_html=True
)
