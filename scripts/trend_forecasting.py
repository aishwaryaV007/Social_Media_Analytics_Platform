"""
trend_forecasting.py
====================
Module 7 — Trend Forecasting Engine

Detects RISING vs DECLINING content topics using our real dataset's
publish dates and engagement metrics. No external API needed.

How it works:
  1. Split dataset into "older" (>6 months) vs "recent" (<6 months)
  2. Compare engagement + volume for each topic in both windows
  3. Topics with rising volume AND engagement = EMERGING TRENDS
  4. Output a trend velocity score for each topic

Outputs:
  data/trend_forecast.csv      — topic-level trend scores
  data/topic_momentum.csv      — monthly topic momentum over time
  data/emerging_struggles.csv  — struggle topics gaining traction
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta, timezone

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(BASE_DIR, "data")

YT_PATH      = os.path.join(DATA_DIR, "youtube_data.csv")
SENT_PATH    = os.path.join(DATA_DIR, "sentiment_results.csv")
TREND_PATH   = os.path.join(DATA_DIR, "trend_forecast.csv")
MOMENTUM_PATH = os.path.join(DATA_DIR, "topic_momentum.csv")
STRUGGLE_TREND_PATH = os.path.join(DATA_DIR, "emerging_struggles.csv")

# ─────────────────────────────────────────
# LOAD & PREPARE
# ─────────────────────────────────────────

print("\n📡 Loading data for trend forecasting...")
df = pd.read_csv(YT_PATH)
df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
df = df.dropna(subset=["published_at"])

# Merge topic labels if sentiment_results exists
try:
    sent = pd.read_csv(SENT_PATH)
    df   = df.merge(sent[["title","topic","pa_score","pa_label"]], on="title", how="left")
    print("   ✅ Sentiment data merged for richer topic analysis")
except Exception:
    print("   ⚠️  No sentiment data — inferring topics from keywords")
    def detect_topic(title):
        t = str(title).lower()
        if any(w in t for w in ["ai","artificial","chatgpt","tech","coding"]):           return "AI & Technology"
        if any(w in t for w in ["money","invest","stock","wealth","crore","rich","profit"]): return "Finance & Wealth"
        if any(w in t for w in ["startup","entrepreneur","business","brand","marketing"]): return "Business & Startups"
        if any(w in t for w in ["productivity","habit","routine","focus","time"]):         return "Productivity"
        if any(w in t for w in ["mindset","motivation","anxiety","mental","stress"]):      return "Mental Health & Mindset"
        if any(w in t for w in ["podcast","interview","episode"]):                         return "Podcast"
        if any(w in t for w in ["shorts","#shorts"]):                                      return "Short-Form Content"
        if any(w in t for w in ["career","job","salary","hire","skill","freelance"]):      return "Career & Skills"
        return "General"
    df["topic"] = df["title"].apply(detect_topic)
    df["pa_score"] = 30

print(f"   ✅ {len(df):,} dated videos available")

now = datetime.now(timezone.utc)
cutoff = now - timedelta(days=180)        # 6-month boundary

recent_df = df[df["published_at"] >= cutoff].copy()
older_df  = df[df["published_at"] <  cutoff].copy()

print(f"   Recent (<6mo): {len(recent_df):,} videos")
print(f"   Older  (>6mo): {len(older_df):,} videos\n")


# ─────────────────────────────────────────
# TOPIC TREND VELOCITY
# ─────────────────────────────────────────

def topic_stats(d, label):
    if len(d) == 0:
        return pd.DataFrame()
    return (
        d.groupby("topic")
        .agg(
            count=("title", "count"),
            avg_engagement=("engagement_rate", "mean"),
            avg_views=("views", "mean"),
            avg_comments=("comments", "mean"),
            avg_pa=("pa_score", "mean"),
        )
        .round(3)
        .add_suffix(f"_{label}")
    )

print("📈 Calculating topic trend velocity...")

recent_stats = topic_stats(recent_df, "recent")
older_stats  = topic_stats(older_df,  "older")

trend_df = recent_stats.join(older_stats, how="outer").fillna(0)

# Trend metrics
trend_df["volume_growth"]     = np.where(
    trend_df["count_older"] > 0,
    ((trend_df["count_recent"] - trend_df["count_older"]) / trend_df["count_older"] * 100).round(1),
    100.0
)
trend_df["engagement_growth"] = np.where(
    trend_df["avg_engagement_older"] > 0,
    ((trend_df["avg_engagement_recent"] - trend_df["avg_engagement_older"]) / trend_df["avg_engagement_older"] * 100).round(1),
    0.0
)
trend_df["pa_growth"] = np.where(
    trend_df["avg_pa_older"] > 0,
    ((trend_df["avg_pa_recent"] - trend_df["avg_pa_older"]) / trend_df["avg_pa_older"] * 100).round(1),
    0.0
)

# Trend velocity score: weighted combo of volume + engagement growth
trend_df["trend_velocity"] = (
    trend_df["volume_growth"] * 0.4 +
    trend_df["engagement_growth"] * 0.4 +
    trend_df["pa_growth"] * 0.2
).round(2)

# Direction label
trend_df["trend_direction"] = trend_df["trend_velocity"].apply(
    lambda v: "🚀 Rapidly Rising" if v > 30 else
              "📈 Rising"          if v > 10 else
              "➡️  Stable"          if v > -10 else
              "📉 Declining"
)

# Forecast: probability of being a top topic next month
trend_df["breakout_probability"] = trend_df["trend_velocity"].apply(
    lambda v: min(max(int(50 + v), 0), 99)
)

trend_out = trend_df.reset_index().rename(columns={"index": "topic"})
trend_out = trend_out.sort_values("trend_velocity", ascending=False)
trend_out.to_csv(TREND_PATH, index=False)


# ─────────────────────────────────────────
# MONTHLY MOMENTUM (time series per topic)
# ─────────────────────────────────────────

print("📅 Building monthly topic momentum...")

df["year_month"] = df["published_at"].dt.to_period("M").astype(str)

monthly = (
    df.groupby(["year_month", "topic"])
    .agg(
        video_count=("title", "count"),
        avg_engagement=("engagement_rate", "mean"),
        avg_views=("views", "mean"),
    )
    .round(3)
    .reset_index()
    .sort_values(["topic", "year_month"])
)
monthly.to_csv(MOMENTUM_PATH, index=False)


# ─────────────────────────────────────────
# EMERGING STRUGGLE TOPICS
# ─────────────────────────────────────────

print("⚡ Detecting emerging struggle topics...")

import re

STRUGGLE_KEYWORDS = {
    "anxiety":     "Mental Health",
    "stress":      "Mental Health",
    "burnout":     "Mental Health",
    "mindset":     "Mindset",
    "motivation":  "Mindset",
    "procrastination": "Mindset",
    "money":       "Finance",
    "debt":        "Finance",
    "salary":      "Finance",
    "invest":      "Finance",
    "startup":     "Business",
    "failure":     "Business",
    "entrepreneur":"Business",
    "freelance":   "Career",
    "job":         "Career",
    "career":      "Career",
    "productivity":"Productivity",
    "focus":       "Productivity",
    "habit":       "Productivity",
    "ai":          "Technology",
    "tech":        "Technology",
}

def count_keyword_in_df(d, keyword):
    mask = d["title"].str.lower().str.contains(keyword, na=False)
    return {
        "count":          int(mask.sum()),
        "avg_engagement": round(float(d[mask]["engagement_rate"].mean()), 3) if mask.sum() > 0 else 0,
        "avg_views":      int(d[mask]["views"].mean()) if mask.sum() > 0 else 0,
    }

struggle_rows = []
for keyword, theme in STRUGGLE_KEYWORDS.items():
    r = count_keyword_in_df(recent_df, keyword)
    o = count_keyword_in_df(older_df,  keyword)

    if r["count"] == 0 and o["count"] == 0:
        continue

    vol_growth = ((r["count"] - o["count"]) / max(o["count"], 1)) * 100
    eng_growth = ((r["avg_engagement"] - o["avg_engagement"]) / max(o["avg_engagement"], 0.001)) * 100

    trend_score = round(vol_growth * 0.5 + eng_growth * 0.5, 1)

    struggle_rows.append({
        "keyword":           keyword,
        "theme":             theme,
        "recent_mentions":   r["count"],
        "older_mentions":    o["count"],
        "volume_growth_pct": round(vol_growth, 1),
        "engagement_growth_pct": round(eng_growth, 1),
        "trend_score":       trend_score,
        "status":            (
            "🔥 Emerging" if trend_score > 20 else
            "📈 Growing"  if trend_score > 0  else
            "➡️  Stable"   if trend_score > -20 else
            "📉 Fading"
        ),
        "recent_avg_engagement": r["avg_engagement"],
        "recent_avg_views":      r["avg_views"],
    })

struggle_trend_df = (
    pd.DataFrame(struggle_rows)
    .sort_values("trend_score", ascending=False)
)
struggle_trend_df.to_csv(STRUGGLE_TREND_PATH, index=False)


# ─────────────────────────────────────────
# PRINT SUMMARY
# ─────────────────────────────────────────

print(f"""
{'='*60}
  📡 TREND FORECASTING COMPLETE
{'='*60}

  🚀 TOP RISING TOPICS:""")

for _, row in trend_out.head(4).iterrows():
    print(f"     {row['trend_direction']}  {row['topic']:<25}  velocity={row['trend_velocity']:+.1f}")

print(f"""
  ⚡ EMERGING STRUGGLE THEMES:""")

for _, row in struggle_trend_df.head(5).iterrows():
    print(f"     {row['status']}  '{row['keyword']}'  ({row['theme']})  trend={row['trend_score']:+.1f}")

print(f"""
  Files saved:
    → {TREND_PATH}
    → {MOMENTUM_PATH}
    → {STRUGGLE_TREND_PATH}
{'='*60}
""")

print("🚀 Done!\n")
