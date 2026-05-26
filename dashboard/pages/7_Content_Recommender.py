"""
7_Content_Recommender.py
========================
Module 5 — Engagement Optimization Recommender
A data-driven strategy engine that tells you exactly WHAT to create,
WHEN to post it, and HOW to format it — backed by real data.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import io

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Content Recommender | SMA",
    page_icon="💡",
    layout="wide"
)

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR     = os.path.join(BASE_DIR, "data")
REC_JSON     = os.path.join(DATA_DIR, "recommendations.json")
HEATMAP_PATH = os.path.join(DATA_DIR, "posting_heatmap.csv")
FORMAT_PATH  = os.path.join(DATA_DIR, "format_comparison.csv")

# ─────────────────────────────────────────
# THEME
# ─────────────────────────────────────────

st.markdown("""
<style>
.stApp { background-color: #050816; color: white; }

.page-header {
    font-size: 42px; font-weight: 800;
    background: linear-gradient(90deg, #34d399, #60a5fa, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}
.page-sub { font-size: 16px; color: #64748b; margin-bottom: 30px; }

.strategy-card {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid rgba(52,211,153,0.3);
    border-radius: 20px; padding: 28px; margin-bottom: 20px;
}
.strategy-title { font-size: 13px; color: #6ee7b7; text-transform: uppercase; letter-spacing: 2px; }
.strategy-value { font-size: 36px; font-weight: 800; color: white; margin: 6px 0 4px; }
.strategy-insight { font-size: 13px; color: #a7f3d0; line-height: 1.5; }

.rec-card {
    background: linear-gradient(145deg, #0f172a, #1e293b);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 22px; margin-bottom: 14px;
}
.rec-card-title { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 1px; }
.rec-card-value { font-size: 28px; font-weight: 800; color: white; margin: 6px 0 4px; }
.rec-card-insight { font-size: 13px; color: #94a3b8; line-height: 1.5; }

.section-title {
    font-size: 22px; font-weight: 700; color: white;
    margin: 32px 0 16px; padding-left: 12px;
    border-left: 4px solid #34d399;
}

.highlight-box {
    background: rgba(52,211,153,0.08);
    border: 1px solid rgba(52,211,153,0.2);
    border-radius: 12px; padding: 16px; margin-bottom: 10px;
    font-size: 15px; color: #e2e8f0;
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
def load_recommendations():
    try:
        with open(REC_JSON) as f:
            return json.load(f)
    except FileNotFoundError:
        return None

@st.cache_data
def load_heatmap():
    try:
        return pd.read_csv(HEATMAP_PATH)
    except:
        return None

@st.cache_data
def load_format():
    try:
        return pd.read_csv(FORMAT_PATH)
    except:
        return None

rec  = load_recommendations()
heat = load_heatmap()
fmt  = load_format()

if rec is None:
    st.error("Recommendation data not found. Run `scripts/recommender.py` first.")
    st.stop()

ws  = rec["weekly_strategy"]
bd  = rec["best_day"]
bh  = rec["best_hour"]
bf  = rec["best_format"]
bt  = rec["best_title"]
bto = rec["best_topic"]
vc  = rec["viral_coefficient"]

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────

st.markdown('<div class="page-header">💡 Content Strategy Recommender</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Every recommendation below is computed from real data — '
    f'analysed across {rec["dataset_size"]:,} YouTube videos. No guesswork.</div>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────
# THIS WEEK'S AI STRATEGY CARD
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🎯 This Week\'s AI Content Strategy</div>', unsafe_allow_html=True)

st.markdown(f"""
<div class="strategy-card">
    <div class="strategy-title">Data-Backed Weekly Recommendation</div>
    <div style="font-size:20px;font-weight:700;color:#34d399;margin:16px 0 8px">
        "{ws['quick_tip']}"
    </div>
    <div class="strategy-insight">
        Generated {rec['generated_at']} &nbsp;|&nbsp; Based on {rec['dataset_size']:,} videos analysed
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# 5-PILLAR RECOMMENDATIONS
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📊 The 5 Pillars of Your Strategy</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)

pillars = [
    (c1, "📅", "Best Day", ws["publish_on"], bd["insight"]),
    (c2, "⏰", "Best Time", ws["publish_at"], bh["insight"]),
    (c3, "🎬", "Best Format", ws["video_format"].replace("-Form Video","").replace("-Form",""), bf["insight"]),
    (c4, "🏷️",  "Best Title", ws["title_style"].replace(" Hook","").replace("-Led",""), bt["insight"]),
    (c5, "🎯", "Best Topic", ws["content_topic"].replace(" & "," &\n"), bto["insight"]),
]

for col, icon, label, value, insight in pillars:
    with col:
        st.markdown(f"""
        <div class="rec-card">
            <div class="rec-card-title">{icon} {label}</div>
            <div class="rec-card-value">{value}</div>
            <div class="rec-card-insight">{insight}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# POSTING TIME HEATMAP
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🗓️ Best Time to Post — Engagement Heatmap</div>', unsafe_allow_html=True)
st.caption("Colour intensity = average engagement rate. Green = publish here.")

if heat is not None and not heat.empty:
    day_order = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    heat["day_name"] = pd.Categorical(heat["day_name"], categories=day_order, ordered=True)

    pivot = heat.pivot_table(
        index="day_name", columns="hour",
        values="avg_engagement", aggfunc="mean"
    ).reindex(day_order)

    fig_heat = px.imshow(
        pivot,
        color_continuous_scale="Greens",
        labels={"x": "Hour of Day (0–23)", "y": "Day of Week", "color": "Avg Engagement %"},
        title="Engagement Rate by Publish Day × Hour",
        aspect="auto"
    )
    fig_heat.update_layout(
        height=320,
        template="plotly_dark",
        paper_bgcolor="#050816",
        plot_bgcolor="#0f172a",
        font_color="white",
        title_font_size=14,
        margin=dict(l=0, r=0, t=40, b=0),
        coloraxis_colorbar=dict(title="Eng %", tickfont=dict(color="white"))
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ─────────────────────────────────────────
# FORMAT COMPARISON
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🎬 Format Performance: Short vs Long-Form</div>', unsafe_allow_html=True)

if fmt is not None and not fmt.empty:
    col_l, col_r = st.columns(2)

    with col_l:
        fig_fmt = px.bar(
            fmt,
            x="format",
            y=["avg_engagement", "avg_views"],
            barmode="group",
            color_discrete_sequence=["#34d399", "#60a5fa"],
            labels={"value": "Value", "format": "Format", "variable": "Metric"},
            title="Short vs Long-Form: Engagement & Views"
        )
        fig_fmt.update_layout(
            height=360, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_fmt, use_container_width=True)

    with col_r:
        winner_fmt = bf["winner"]
        short_eng  = bf["short_stats"]["avg_engagement"]
        long_eng   = bf["long_stats"]["avg_engagement"]
        short_views = bf["short_stats"]["avg_views"]
        long_views  = bf["long_stats"]["avg_views"]
        short_comments = bf["short_stats"]["avg_comments"]
        long_comments  = bf["long_stats"]["avg_comments"]

        st.markdown(f"""
        <div class="highlight-box">
            <b>Winner: {winner_fmt}</b><br><br>
            <b>Short-Form:</b><br>
            &nbsp;&nbsp;Avg Engagement: {short_eng:.2f}% &nbsp;|&nbsp;
            Avg Views: {short_views:,} &nbsp;|&nbsp;
            Avg Comments: {short_comments:,}<br><br>
            <b>Long-Form:</b><br>
            &nbsp;&nbsp;Avg Engagement: {long_eng:.2f}% &nbsp;|&nbsp;
            Avg Views: {long_views:,} &nbsp;|&nbsp;
            Avg Comments: {long_comments:,}<br><br>
            <b>Insight:</b> {bf['insight']}
        </div>
        """, unsafe_allow_html=True)

        # Radar chart
        categories = ["Engagement", "Views (norm)", "Comments", "Likes", "Median Views"]
        max_vals = [
            max(short_eng, long_eng),
            max(short_views, long_views),
            max(short_comments, long_comments),
            max(bf["short_stats"]["avg_likes"], bf["long_stats"]["avg_likes"]),
            max(bf["short_stats"]["median_views"], bf["long_stats"]["median_views"]),
        ]
        def norm(val, mx): return (val / max(mx, 1)) * 100

        fig_radar = go.Figure()
        for label, stats in [("Short-Form", bf["short_stats"]), ("Long-Form", bf["long_stats"])]:
            vals = [
                norm(stats["avg_engagement"], max_vals[0]),
                norm(stats["avg_views"], max_vals[1]),
                norm(stats["avg_comments"], max_vals[2]),
                norm(stats["avg_likes"], max_vals[3]),
                norm(stats["median_views"], max_vals[4]),
            ]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=categories + [categories[0]],
                fill="toself", name=label, opacity=0.6,
            ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="#0f172a",
                radialaxis=dict(visible=True, range=[0, 100], color="white", gridcolor="#1e293b"),
                angularaxis=dict(color="white", gridcolor="#1e293b"),
            ),
            paper_bgcolor="#050816", font_color="white",
            legend=dict(font=dict(color="white")),
            height=300, margin=dict(l=30, r=30, t=10, b=10)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

# ─────────────────────────────────────────
# TITLE FORMAT ANALYSIS
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🏷️ Title Format Performance</div>', unsafe_allow_html=True)

title_data = bt.get("all_formats", {})
if title_data:
    tf_df = pd.DataFrame([
        {"Title Format": k, "Avg Engagement (%)": v}
        for k, v in sorted(title_data.items(), key=lambda x: -x[1])
    ])
    fig_title = px.bar(
        tf_df,
        x="Avg Engagement (%)",
        y="Title Format",
        orientation="h",
        color="Avg Engagement (%)",
        color_continuous_scale="Teal",
        text=tf_df["Avg Engagement (%)"].apply(lambda v: f"{v:.2f}%"),
        title="Engagement Rate by Title Format (real data)"
    )
    fig_title.update_traces(textposition="outside", textfont_size=12)
    fig_title.update_layout(
        height=320, template="plotly_dark",
        paper_bgcolor="#050816", plot_bgcolor="#0f172a",
        font_color="white", title_font_size=14,
        showlegend=False, coloraxis_showscale=False,
        margin=dict(l=0, r=80, t=40, b=0)
    )
    st.plotly_chart(fig_title, use_container_width=True)

# ─────────────────────────────────────────
# VIRAL COEFFICIENT INSIGHT
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🔬 Viral Coefficient Analysis</div>', unsafe_allow_html=True)

col_vc1, col_vc2 = st.columns([1, 2])

with col_vc1:
    avg_vc = vc["avg_viral_coefficient"]
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_vc,
        number={"suffix": "%", "font": {"color": "white", "size": 28}},
        title={"text": "Avg Viral Coefficient", "font": {"color": "white"}},
        gauge={
            "axis": {"range": [0, 3], "tickcolor": "white"},
            "bar":  {"color": "#34d399"},
            "bgcolor": "#0f172a",
            "threshold": {"line": {"color": "#f472b6", "width": 3}, "value": 0.5},
            "steps": [
                {"range": [0, 0.5],  "color": "#1e293b"},
                {"range": [0.5, 1.5],"color": "#134e4a"},
                {"range": [1.5, 3],  "color": "#065f46"},
            ],
        }
    ))
    fig_gauge.update_layout(
        paper_bgcolor="#050816", font_color="white",
        height=250, margin=dict(l=20, r=20, t=20, b=0)
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_vc2:
    st.markdown(f"""
    <div class="highlight-box">
        <b>What is the Viral Coefficient?</b><br><br>
        It measures how actively audiences engage beyond passive watching.
        Computed as: <b>(Comments × 0.7 + Likes × 0.3) / Views × 100</b><br><br>
        Comments are weighted higher than likes because leaving a comment
        requires active effort — a stronger signal of emotional resonance.<br><br>
        <b>Platform Average: {avg_vc:.3f}%</b><br>
        {vc['benchmark']}<br><br>
        <b>Top Performing Videos by Viral Coefficient:</b>
    </div>
    """, unsafe_allow_html=True)

    top_vc_df = pd.DataFrame(vc["top_viral_videos"])
    if not top_vc_df.empty:
        top_vc_df["title_short"] = top_vc_df["title"].apply(lambda x: str(x)[:50] + "..." if len(str(x)) > 50 else x)
        st.dataframe(
            top_vc_df[["title_short", "channel", "views", "comments", "viral_coefficient"]].rename(columns={
                "title_short": "Video", "viral_coefficient": "VC %"
            }),
            use_container_width=True, height=180, hide_index=True
        )

# ─────────────────────────────────────────
# TOPIC STRATEGY
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🎯 Topic Performance Breakdown</div>', unsafe_allow_html=True)

topic_data = bto.get("topic_breakdown", [])
if topic_data:
    topic_df = pd.DataFrame(topic_data).sort_values("avg_engagement", ascending=False)
    topic_df["topic"] = topic_df["topic"].astype(str)

    fig_topic = px.bar(
        topic_df,
        x="avg_engagement",
        y="topic",
        orientation="h",
        color="avg_views",
        color_continuous_scale="Bluyl",
        text=topic_df["avg_engagement"].apply(lambda v: f"{v:.2f}%"),
        hover_data={"avg_views": True, "avg_comments": True, "video_count": True},
        labels={"avg_engagement": "Avg Engagement (%)", "topic": "", "avg_views": "Avg Views"},
        title="Content Topics — Ranked by Audience Engagement"
    )
    fig_topic.update_traces(textposition="outside", textfont_size=11)
    fig_topic.update_layout(
        height=420, template="plotly_dark",
        paper_bgcolor="#050816", plot_bgcolor="#0f172a",
        font_color="white", title_font_size=14,
        margin=dict(l=0, r=80, t=40, b=0)
    )
    st.plotly_chart(fig_topic, use_container_width=True)

# ─────────────────────────────────────────
# DOWNLOAD STRATEGY CARD
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📥 Download Your Strategy Report</div>', unsafe_allow_html=True)

strategy_text = f"""
DATA-DRIVEN CONTENT STRATEGY REPORT
Generated: {rec['generated_at']}
Based on: {rec['dataset_size']:,} YouTube videos analysed

=== THIS WEEK'S STRATEGY ===
{ws['quick_tip']}

=== THE 5 PILLARS ===
1. Best Day to Post  : {ws['publish_on']}
   Insight: {bd['insight']}

2. Best Hour to Post : {ws['publish_at']}
   Insight: {bh['insight']}

3. Best Format       : {ws['video_format']}
   Insight: {bf['insight']}

4. Best Title Style  : {ws['title_style']}
   Insight: {bt['insight']}

5. Best Topic        : {ws['content_topic']}
   Insight: {bto['insight']}

=== VIRAL COEFFICIENT ===
Platform Average: {vc['avg_viral_coefficient']:.3f}%
{vc['benchmark']}

=== DATA NOTES ===
- All recommendations computed from real YouTube video performance data
- Engagement Rate = (Likes + Comments) / Views × 100
- Viral Coefficient = (Comments × 0.7 + Likes × 0.3) / Views × 100
"""

st.download_button(
    label="⬇️ Download Strategy Report (.txt)",
    data=strategy_text,
    file_name="sma_strategy_report.txt",
    mime="text/plain",
    use_container_width=True,
)

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#334155;font-size:13px'>"
    "SMA Platform • Engagement Optimization Recommender • UNLOX Academy"
    "</div>",
    unsafe_allow_html=True
)
