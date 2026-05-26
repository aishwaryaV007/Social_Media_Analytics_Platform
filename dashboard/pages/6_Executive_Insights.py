import streamlit as st
import pandas as pd
import sys
import os

# ==========================================
# PATH CONFIGURATION
# ==========================================

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../scripts")
    )
)

import importlib
import analyze_data
importlib.reload(analyze_data)

from analyze_data import (
    get_platform_summary,
    get_best_category,
    get_weakest_category,
    get_ab_testing_winner,
    get_sentiment_summary,
    calculate_health_score,
    generate_strategic_insights,
    generate_growth_recommendations,
    generate_risk_analysis,
    generate_ai_verdict
)

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Executive Insights",
    layout="wide"
)

# ==========================================
# LOAD DATA
# ==========================================

summary = get_platform_summary()

best_category = get_best_category()

weakest_category = get_weakest_category()

ab_winner = get_ab_testing_winner()

sentiment = get_sentiment_summary()

health_score = calculate_health_score()

insights = generate_strategic_insights()

recommendations = generate_growth_recommendations()

risks = generate_risk_analysis()

verdict = generate_ai_verdict()

# ==========================================
# PAGE HEADER
# ==========================================

st.title("🧠 Executive Intelligence Dashboard")

st.markdown(
    "AI-powered strategic business insights generated from audience engagement analytics"
)

st.markdown("---")

# ==========================================
# KPI SECTION
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "📺 Total Views",
        f"{summary['total_views']:,}"
    )

with col2:
    st.metric(
        "👍 Total Likes",
        f"{summary['total_likes']:,}"
    )

with col3:
    st.metric(
        "🔥 Avg Engagement",
        f"{summary['avg_engagement']}%"
    )

with col4:
    st.metric(
        "🚀 Platform Health",
        f"{health_score}/10"
    )

# ==========================================
# CATEGORY INSIGHTS
# ==========================================

st.markdown("## 🏆 Content Intelligence")

col1, col2 = st.columns(2)

with col1:

    st.info(
        f"""
### 🚀 Best Performing Category

**Category:** {best_category['category']}

**Average Engagement:** {best_category['score']}%

This category currently demonstrates the strongest audience interaction patterns.
"""
    )

with col2:

    st.warning(
        f"""
### ⚠️ Weakest Performing Category

**Category:** {weakest_category['category']}

**Average Engagement:** {weakest_category['score']}%

This category may require stronger hooks or audience targeting.
"""
    )

# ==========================================
# A/B TEST INSIGHTS
# ==========================================

st.markdown("## 🧪 Experiment Intelligence")

st.success(
    f"""
### 🏆 Winning Variant

Variant **{ab_winner['winner']}** dominates experimental performance.

**Win Rate:** {ab_winner['win_rate']}%
"""
)

# ==========================================
# SENTIMENT INSIGHTS
# ==========================================

st.markdown("## 😊 Audience Sentiment Intelligence")

st.info(
    f"""
### Dominant Audience Sentiment

**Sentiment:** {sentiment['sentiment']}

**Percentage:** {sentiment['percentage']}%

Audience response patterns currently indicate strong emotional engagement.
"""
)

# ==========================================
# STRATEGIC INSIGHTS
# ==========================================

st.markdown("## 🧠 Strategic AI Insights")

for insight in insights:

    st.markdown(
        f"""
<div style="
background-color:#111827;
padding:18px;
border-radius:12px;
margin-bottom:12px;
border:1px solid #1f2937;
">
✅ {insight}
</div>
""",
        unsafe_allow_html=True
    )

# ==========================================
# GROWTH RECOMMENDATIONS
# ==========================================

st.markdown("## 📈 Growth Recommendations")

for recommendation in recommendations:

    st.markdown(
        f"""
<div style="
background-color:#0f172a;
padding:18px;
border-radius:12px;
margin-bottom:12px;
border-left:5px solid #22c55e;
">
🚀 {recommendation}
</div>
""",
        unsafe_allow_html=True
    )

# ==========================================
# RISK ANALYSIS
# ==========================================

st.markdown("## ⚠️ Risk Intelligence")

for risk in risks:

    st.markdown(
        f"""
<div style="
background-color:#1f172a;
padding:18px;
border-radius:12px;
margin-bottom:12px;
border-left:5px solid #ef4444;
">
⚠️ {risk}
</div>
""",
        unsafe_allow_html=True
    )

# ==========================================
# FINAL AI VERDICT
# ==========================================

st.markdown("## 🤖 Final AI Verdict")

st.success(
    f"""
### Executive Summary

{verdict}
"""
)

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "AI Social Media Analytics Platform • Executive Intelligence System"
)