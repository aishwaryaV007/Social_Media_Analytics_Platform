"""
3_Sentiment_Analysis.py  (Rebuilt)
====================================
Module 3 — Audience Sentiment Analyzer (NLP)
Shows Problem Awareness Scores, Relatable content detection,
struggle topic distribution, and emotional resonance analysis.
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
    page_title="Sentiment Analysis | SMA",
    page_icon="😊",
    layout="wide"
)

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR      = os.path.join(BASE_DIR, "data")
SENT_PATH     = os.path.join(DATA_DIR, "sentiment_results.csv")
KEYWORD_PATH  = os.path.join(DATA_DIR, "keyword_results.csv")
STRUGGLE_PATH = os.path.join(DATA_DIR, "struggle_topics.csv")
COMMENTS_PATH = os.path.join(DATA_DIR, "comments_analyzed.csv")   # real comments if fetched

# ─────────────────────────────────────────
# THEME
# ─────────────────────────────────────────

st.markdown("""
<style>
.stApp { background-color: #050816; color: white; }

.page-header {
    font-size: 42px; font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #c084fc, #f472b6);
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
    border-left: 4px solid #a78bfa;
}

.insight-card {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px; padding: 16px; margin-bottom: 10px;
    font-size: 14px; color: #e2e8f0; line-height: 1.6;
}

.pa-card {
    border-radius: 14px; padding: 18px 22px; margin-bottom: 12px;
}
.pa-high    { background: rgba(52,211,153,0.1); border: 1px solid rgba(52,211,153,0.3); }
.pa-medium  { background: rgba(251,191,36,0.1); border: 1px solid rgba(251,191,36,0.3); }
.pa-low     { background: rgba(148,163,184,0.07); border: 1px solid rgba(148,163,184,0.2); }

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
        sent_df = pd.read_csv(SENT_PATH)
    except FileNotFoundError:
        st.error("Run `scripts/sentiment_analysis.py` first.")
        st.stop()

    try:
        kw_df = pd.read_csv(KEYWORD_PATH)
    except:
        kw_df = pd.DataFrame()

    try:
        struggle_df = pd.read_csv(STRUGGLE_PATH)
    except:
        struggle_df = pd.DataFrame()

    try:
        comments_df = pd.read_csv(COMMENTS_PATH)
    except:
        comments_df = pd.DataFrame()

    return sent_df, kw_df, struggle_df, comments_df

df, kw_df, struggle_df, comments_df = load_data()

# ─────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────

st.sidebar.markdown("## Filters")

all_channels = sorted(df["channel"].dropna().unique().tolist()) if "channel" in df.columns else []
selected_channels = st.sidebar.multiselect(
    "Select Channels", options=all_channels, default=all_channels
)
if selected_channels and "channel" in df.columns:
    df = df[df["channel"].isin(selected_channels)]

all_topics = sorted(df["topic"].dropna().unique().tolist()) if "topic" in df.columns else []
selected_topics = st.sidebar.multiselect(
    "Select Topics", options=all_topics, default=all_topics
)
if selected_topics and "topic" in df.columns:
    df = df[df["topic"].isin(selected_topics)]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Showing:** {len(df):,} videos")

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────

st.markdown('<div class="page-header">😊 Audience Sentiment & Problem Awareness</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">NLP analysis of video content to detect emotional resonance, '
    '"Problem Awareness" and relatable struggle topics that drive deep audience connection.</div>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────

total      = len(df)
pos_count  = (df["sentiment"] == "Positive").sum()
neg_count  = (df["sentiment"] == "Negative").sum()
neu_count  = (df["sentiment"] == "Neutral").sum()
relatable  = df["is_relatable"].sum() if "is_relatable" in df.columns else 0
avg_pa     = df["pa_score"].mean()    if "pa_score"    in df.columns else 0

c1, c2, c3, c4, c5, c6 = st.columns(6)
kpis = [
    (c1, "😊", "Positive",    f"{pos_count:,}",             f"{pos_count/total*100:.1f}% of videos"),
    (c2, "😐", "Neutral",     f"{neu_count:,}",             f"{neu_count/total*100:.1f}% of videos"),
    (c3, "😡", "Negative",    f"{neg_count:,}",             f"{neg_count/total*100:.1f}% of videos"),
    (c4, "💬", "Relatable",   f"{relatable:,}",             f"{relatable/total*100:.1f}% resonate deeply"),
    (c5, "🧠", "Avg PA Score", f"{avg_pa:.1f}",              "Problem Awareness / 100"),
    (c6, "📊", "Videos Analysed", f"{total:,}",             "in current filter"),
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
# WHAT IS PROBLEM AWARENESS?
# ─────────────────────────────────────────

with st.expander("ℹ️ What is Problem Awareness Score?"):
    st.markdown("""
    **Problem Awareness (PA) Score** measures how effectively a piece of content addresses
    a real struggle that the target audience experiences.

    **How it's computed:**
    - Presence of *struggle keywords* in the video description (anxiety, burnout, money, career, failure…)
    - Presence of *emotional resonance triggers* ("finally someone said this", "I needed to hear this"…)
    - Weighted by keyword density relative to content length

    **Why it matters:**
    > Content that names a real problem your audience faces generates more comments, saves, and shares
    > than content that simply entertains. The PA Score quantifies this "relatability signal."

    **Tier meanings:**
    - **High Resonance (PA ≥ 30):** Strong emotional connection — these videos make people feel understood
    - **Medium Resonance (10–30):** Some struggle themes present
    - **Low Resonance (< 10):** Primarily entertainment or neutral informational content
    """)

# ─────────────────────────────────────────
# SENTIMENT DISTRIBUTION
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📊 Sentiment Distribution</div>', unsafe_allow_html=True)

col_pie, col_bar = st.columns(2)

with col_pie:
    sent_counts = df["sentiment"].value_counts().reset_index()
    sent_counts.columns = ["Sentiment", "Count"]

    fig_pie = px.pie(
        sent_counts, values="Count", names="Sentiment", hole=0.5,
        color="Sentiment",
        color_discrete_map={"Positive": "#34d399", "Neutral": "#facc15", "Negative": "#f87171"},
        title="Overall Audience Sentiment"
    )
    fig_pie.update_layout(
        height=380, template="plotly_dark",
        paper_bgcolor="#050816", font_color="white",
        annotations=[dict(text="Sentiment", x=0.5, y=0.5,
                          font_size=14, font_color="white", showarrow=False)]
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col_bar:
    if "pa_label" in df.columns:
        label_counts = df["pa_label"].value_counts().reset_index()
        label_counts.columns = ["Label", "Count"]

        fig_label = px.bar(
            label_counts, x="Label", y="Count", color="Label",
            color_discrete_map={"Relatable": "#34d399", "Neutral": "#facc15", "Critical": "#f87171"},
            text="Count", title="Content Resonance Classification"
        )
        fig_label.update_traces(textposition="outside")
        fig_label.update_layout(
            height=380, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", showlegend=False,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_label, use_container_width=True)

# ─────────────────────────────────────────
# PROBLEM AWARENESS SCORE DISTRIBUTION
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🧠 Problem Awareness Score Distribution</div>', unsafe_allow_html=True)

col_hist, col_topic = st.columns(2)

with col_hist:
    if "pa_score" in df.columns:
        fig_pa_hist = px.histogram(
            df, x="pa_score", nbins=20,
            color_discrete_sequence=["#a78bfa"],
            labels={"pa_score": "Problem Awareness Score (0-100)", "count": "Videos"},
            title="Distribution of PA Scores Across All Videos"
        )
        fig_pa_hist.add_vline(
            x=df["pa_score"].mean(), line_dash="dash", line_color="#34d399",
            annotation_text=f"Avg: {df['pa_score'].mean():.1f}",
            annotation_font_color="#34d399"
        )
        fig_pa_hist.update_layout(
            height=360, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14, bargap=0.05,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_pa_hist, use_container_width=True)

with col_topic:
    if "topic" in df.columns and "pa_score" in df.columns:
        topic_pa = (
            df.groupby("topic")["pa_score"].mean()
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_topic_pa = px.bar(
            topic_pa, x="pa_score", y="topic", orientation="h",
            color="pa_score", color_continuous_scale="Purples",
            text=topic_pa["pa_score"].apply(lambda v: f"{v:.1f}"),
            labels={"pa_score": "Avg PA Score", "topic": ""},
            title="Average Problem Awareness Score by Topic"
        )
        fig_topic_pa.update_traces(textposition="outside", textfont_size=11)
        fig_topic_pa.update_layout(
            height=360, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14,
            showlegend=False, coloraxis_showscale=False,
            margin=dict(l=0, r=60, t=40, b=0)
        )
        st.plotly_chart(fig_topic_pa, use_container_width=True)

# ─────────────────────────────────────────
# MOST EMOTIONALLY RESONANT VIDEOS
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🔥 Most Emotionally Resonant Videos</div>', unsafe_allow_html=True)
st.caption("Videos with highest Problem Awareness Score — content that makes the audience feel truly understood.")

if "pa_score" in df.columns:
    top_resonant = (
        df.sort_values("pa_score", ascending=False)
        .head(8)
        [["title", "channel", "views", "engagement_rate", "pa_score", "pa_label", "topic"]]
        .reset_index(drop=True)
    )

    for _, row in top_resonant.head(5).iterrows():
        pa = row["pa_score"]
        css_class = "pa-high" if pa >= 30 else ("pa-medium" if pa >= 10 else "pa-low")
        label_color = "#34d399" if row.get("pa_label") == "Relatable" else "#94a3b8"
        st.markdown(f"""
        <div class="pa-card {css_class}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start">
                <div>
                    <div style="font-size:15px;font-weight:600;color:white;margin-bottom:6px">
                        {str(row['title'])[:90]}{"..." if len(str(row['title'])) > 90 else ""}
                    </div>
                    <div style="font-size:12px;color:#94a3b8">
                        {row['channel']} &nbsp;|&nbsp;
                        Topic: {row['topic']} &nbsp;|&nbsp;
                        {int(row['views']):,} views &nbsp;|&nbsp;
                        {row['engagement_rate']:.2f}% engagement
                    </div>
                </div>
                <div style="text-align:right;min-width:90px">
                    <div style="font-size:28px;font-weight:800;color:{label_color}">{pa:.0f}</div>
                    <div style="font-size:11px;color:{label_color}">{row.get('pa_label','')}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# STRUGGLE TOPICS DETECTED
# ─────────────────────────────────────────

st.markdown('<div class="section-title">⚡ Struggle Topics Detected in Content</div>', unsafe_allow_html=True)
st.caption(
    "These are the real problems/struggles mentioned across video descriptions. "
    "High frequency = strong audience identification with this theme."
)

if not struggle_df.empty:
    col_chart, col_theme = st.columns([3, 2])

    with col_chart:
        struggle_sorted = struggle_df.sort_values("frequency", ascending=True).tail(20)
        fig_struggle = px.bar(
            struggle_sorted,
            x="frequency", y="struggle_topic",
            orientation="h",
            color="theme",
            text="frequency",
            labels={"frequency": "Mention Frequency", "struggle_topic": "", "theme": "Theme"},
            title="Most Mentioned Struggle Topics",
            color_discrete_sequence=px.colors.qualitative.Vivid
        )
        fig_struggle.update_traces(textposition="outside", textfont_size=11)
        fig_struggle.update_layout(
            height=480, template="plotly_dark",
            paper_bgcolor="#050816", plot_bgcolor="#0f172a",
            font_color="white", title_font_size=14,
            margin=dict(l=0, r=60, t=40, b=0)
        )
        st.plotly_chart(fig_struggle, use_container_width=True)

    with col_theme:
        theme_summary = (
            struggle_df.groupby("theme")["frequency"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        fig_theme = px.pie(
            theme_summary, values="frequency", names="theme", hole=0.4,
            title="Struggle Themes Distribution",
            color_discrete_sequence=px.colors.qualitative.Vivid
        )
        fig_theme.update_layout(
            height=340, template="plotly_dark",
            paper_bgcolor="#050816", font_color="white",
        )
        st.plotly_chart(fig_theme, use_container_width=True)

        st.markdown("""
        <div class="insight-card">
            <b>Why this matters:</b><br><br>
            Content that names a real struggle converts casual viewers into
            engaged community members. The more specifically you address a
            struggle, the higher your comment rate — the strongest signal
            for algorithm amplification.
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# KEYWORD FREQUENCY
# ─────────────────────────────────────────

st.markdown('<div class="section-title">🔑 Top Keywords — What Your Audience Talks About</div>', unsafe_allow_html=True)

if not kw_df.empty:
    top_kw = kw_df.sort_values("count", ascending=True).tail(20)
    fig_kw = px.bar(
        top_kw, x="count", y="keyword", orientation="h",
        color="sentiment" if "sentiment" in top_kw.columns else "count",
        color_discrete_map={"Positive": "#34d399", "Neutral": "#60a5fa", "Negative": "#f87171"},
        text="count",
        labels={"count": "Frequency", "keyword": "", "sentiment": "Sentiment"},
        title="Top 20 Keywords (coloured by sentiment)"
    )
    fig_kw.update_traces(textposition="outside", textfont_size=11)
    fig_kw.update_layout(
        height=520, template="plotly_dark",
        paper_bgcolor="#050816", plot_bgcolor="#0f172a",
        font_color="white", title_font_size=14,
        margin=dict(l=0, r=60, t=40, b=0)
    )
    st.plotly_chart(fig_kw, use_container_width=True)

# ─────────────────────────────────────────
# REAL COMMENTS (if available)
# ─────────────────────────────────────────

if not comments_df.empty:
    st.markdown('<div class="section-title">💬 Real Comment Analysis</div>', unsafe_allow_html=True)
    st.caption(f"Analysed {len(comments_df):,} real YouTube comments from top videos.")

    c1, c2, c3 = st.columns(3)
    relatable_comments = comments_df["is_relatable"].sum() if "is_relatable" in comments_df.columns else 0
    with c1:
        st.metric("Relatable Comments", f"{relatable_comments:,}",
                  f"{relatable_comments/len(comments_df)*100:.1f}%")
    with c2:
        avg_comment_pa = comments_df["pa_score"].mean() if "pa_score" in comments_df.columns else 0
        st.metric("Avg Comment PA Score", f"{avg_comment_pa:.1f}")
    with c3:
        pos_comments = (comments_df["sentiment"] == "Positive").sum() if "sentiment" in comments_df.columns else 0
        st.metric("Positive Comments", f"{pos_comments:,}",
                  f"{pos_comments/len(comments_df)*100:.1f}%")

    col_sent, col_top = st.columns(2)
    with col_sent:
        cs = comments_df["sentiment"].value_counts().reset_index()
        cs.columns = ["Sentiment", "Count"]
        fig_cs = px.pie(cs, values="Count", names="Sentiment", hole=0.5,
                        color="Sentiment",
                        color_discrete_map={"Positive":"#34d399","Neutral":"#facc15","Negative":"#f87171"},
                        title="Comment Sentiment Distribution")
        fig_cs.update_layout(height=320, template="plotly_dark",
                              paper_bgcolor="#050816", font_color="white")
        st.plotly_chart(fig_cs, use_container_width=True)

    with col_top:
        if "pa_score" in comments_df.columns:
            top_comments = comments_df.nlargest(5, "pa_score")[["comment", "pa_score", "label", "video_title"]]
            st.markdown("**Most Emotionally Resonant Comments:**")
            for _, cr in top_comments.iterrows():
                st.markdown(f"""
                <div class="pa-card pa-high" style="margin-bottom:8px">
                    <div style="font-size:13px;color:white">"{str(cr['comment'])[:120]}"</div>
                    <div style="font-size:11px;color:#6ee7b7;margin-top:4px">
                        PA Score: {cr['pa_score']} | {cr['label']} | {str(cr['video_title'])[:40]}...
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# SENTIMENT vs ENGAGEMENT
# ─────────────────────────────────────────

st.markdown('<div class="section-title">📈 Sentiment vs Engagement Correlation</div>', unsafe_allow_html=True)
st.caption("Do more emotionally resonant videos actually get better engagement?")

if "compound_score" in df.columns and "engagement_rate" in df.columns:
    fig_corr = px.scatter(
        df.dropna(subset=["compound_score", "engagement_rate"]),
        x="compound_score", y="engagement_rate",
        color="sentiment" if "sentiment" in df.columns else None,
        size="views" if "views" in df.columns else None,
        hover_name="title" if "title" in df.columns else None,
        color_discrete_map={"Positive": "#34d399", "Neutral": "#facc15", "Negative": "#f87171"},
        labels={"compound_score": "Sentiment Score (-1 to +1)", "engagement_rate": "Engagement Rate (%)"},
        title="Sentiment Score vs Engagement Rate",
        trendline="ols"
    )
    fig_corr.update_layout(
        height=380, template="plotly_dark",
        paper_bgcolor="#050816", plot_bgcolor="#0f172a",
        font_color="white", title_font_size=14,
        showlegend=True, margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_corr, use_container_width=True)

# ─────────────────────────────────────────
# RAW DATA
# ─────────────────────────────────────────

with st.expander("View Full Sentiment Dataset"):
    display_cols = [c for c in [
        "title", "channel", "topic", "views", "engagement_rate",
        "sentiment", "compound_score", "pa_score", "pa_label", "is_relatable"
    ] if c in df.columns]
    st.dataframe(
        df[display_cols].sort_values("pa_score", ascending=False),
        use_container_width=True, height=400, hide_index=True
    )

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#334155;font-size:13px'>"
    "SMA Platform • Audience Sentiment & Problem Awareness • UNLOX Academy"
    "</div>",
    unsafe_allow_html=True
)