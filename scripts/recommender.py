"""
recommender.py
==============
Module 5 — Engagement Optimization Recommender

Reads our real YouTube dataset and computes EVIDENCE-BASED content
strategy recommendations. Every suggestion is backed by actual data.

Outputs:
  data/recommendations.json   — structured strategy card
  data/posting_heatmap.csv    — hour × day engagement grid
  data/format_comparison.csv  — Short vs Long-form stats
"""

import pandas as pd
import numpy as np
import json
import os
import re
from datetime import datetime

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")

YT_PATH     = os.path.join(DATA_DIR, "youtube_data.csv")
SENT_PATH   = os.path.join(DATA_DIR, "sentiment_results.csv")
OUT_JSON    = os.path.join(DATA_DIR, "recommendations.json")
HEATMAP_PATH = os.path.join(DATA_DIR, "posting_heatmap.csv")
FORMAT_PATH = os.path.join(DATA_DIR, "format_comparison.csv")

# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────

print("\n📊 Loading dataset for recommendation engine...")
df = pd.read_csv(YT_PATH)
df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
df["hour"]   = df["published_at"].dt.hour
df["dow"]    = df["published_at"].dt.dayofweek      # 0=Mon … 6=Sun
df["dow_name"] = df["published_at"].dt.day_name()
df["month"]  = df["published_at"].dt.month
df["year"]   = df["published_at"].dt.year

# Load enriched sentiment data if available
try:
    sent_df = pd.read_csv(SENT_PATH)
    df = df.merge(
        sent_df[["title", "topic", "is_short_form", "pa_score", "pa_label"]],
        on="title", how="left"
    )
    print("   ✅ Sentiment data merged")
except Exception:
    print("   ⚠️  Sentiment data not found — using raw data only")
    df["topic"]        = "General"
    df["is_short_form"] = df["title"].str.contains("#shorts|#short", case=False, na=False)
    df["pa_score"]     = 50

print(f"   ✅ {len(df):,} videos loaded\n")


# ─────────────────────────────────────────
# 1. BEST DAY TO POST
# ─────────────────────────────────────────

def get_best_day():
    day_stats = (
        df.dropna(subset=["dow"])
        .groupby("dow_name")
        .agg(
            avg_views=("views", "mean"),
            avg_engagement=("engagement_rate", "mean"),
            avg_comments=("comments", "mean"),
            video_count=("title", "count"),
        )
        .round(2)
    )
    best_day        = day_stats["avg_engagement"].idxmax()
    best_day_data   = day_stats.loc[best_day]
    worst_day       = day_stats["avg_engagement"].idxmin()
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    day_stats = day_stats.reindex([d for d in day_order if d in day_stats.index])
    return {
        "best_day":           best_day,
        "best_engagement":    round(float(best_day_data["avg_engagement"]), 2),
        "best_avg_views":     int(best_day_data["avg_views"]),
        "worst_day":          worst_day,
        "day_breakdown":      day_stats.reset_index().to_dict("records"),
        "insight":            f"Post on {best_day} — {best_day_data['avg_engagement']:.2f}% avg engagement vs {day_stats['avg_engagement'].min():.2f}% on {worst_day}.",
    }


# ─────────────────────────────────────────
# 2. BEST HOUR TO POST
# ─────────────────────────────────────────

def get_best_hour():
    hour_stats = (
        df.dropna(subset=["hour"])
        .groupby("hour")
        .agg(
            avg_views=("views", "mean"),
            avg_engagement=("engagement_rate", "mean"),
            video_count=("title", "count"),
        )
        .round(2)
    )
    best_hour     = int(hour_stats["avg_engagement"].idxmax())
    best_hour_eng = float(hour_stats.loc[best_hour, "avg_engagement"])

    def fmt_hour(h):
        suffix = "AM" if h < 12 else "PM"
        h12    = h % 12 or 12
        return f"{h12}:00 {suffix}"

    return {
        "best_hour":        best_hour,
        "best_hour_label":  fmt_hour(best_hour),
        "best_engagement":  round(best_hour_eng, 2),
        "hour_breakdown":   hour_stats.reset_index().to_dict("records"),
        "insight":          f"Publish at {fmt_hour(best_hour)} — data shows {best_hour_eng:.2f}% avg engagement at this hour.",
    }


# ─────────────────────────────────────────
# 3. BEST CONTENT FORMAT: Short vs Long
# ─────────────────────────────────────────

def get_best_format():
    shorts_df  = df[df["is_short_form"] == True]
    long_df    = df[df["is_short_form"] == False]

    def stats(d):
        return {
            "count":          int(len(d)),
            "avg_views":      int(d["views"].mean()) if len(d) else 0,
            "avg_engagement": round(float(d["engagement_rate"].mean()), 2) if len(d) else 0,
            "avg_comments":   int(d["comments"].mean()) if len(d) else 0,
            "avg_likes":      int(d["likes"].mean()) if len(d) else 0,
            "median_views":   int(d["views"].median()) if len(d) else 0,
        }

    short_stats = stats(shorts_df)
    long_stats  = stats(long_df)

    winner = "Short-Form (#Shorts)" if short_stats["avg_engagement"] >= long_stats["avg_engagement"] else "Long-Form"

    format_df = pd.DataFrame([
        {"format": "Short-Form (#Shorts)", **short_stats},
        {"format": "Long-Form",            **long_stats},
    ])
    format_df.to_csv(FORMAT_PATH, index=False)

    return {
        "winner":        winner,
        "short_stats":   short_stats,
        "long_stats":    long_stats,
        "insight":       (
            f"{winner} wins with {max(short_stats['avg_engagement'], long_stats['avg_engagement']):.2f}% "
            f"avg engagement vs {min(short_stats['avg_engagement'], long_stats['avg_engagement']):.2f}%."
        ),
    }


# ─────────────────────────────────────────
# 4. BEST TITLE FORMAT
# ─────────────────────────────────────────

def get_best_title_format():
    df2 = df.copy()
    df2["has_question"] = df2["title"].str.contains(r"\?", na=False)
    df2["has_number"]   = df2["title"].str.contains(r"\d", na=False)
    df2["has_hashtag"]  = df2["title"].str.contains(r"#", na=False)

    formats = {
        "Question Hook (?)":      df2[df2["has_question"]]["engagement_rate"].mean(),
        "Number-Led (Top 5…)":    df2[df2["has_number"] & ~df2["has_question"]]["engagement_rate"].mean(),
        "Hashtag Title":          df2[df2["has_hashtag"]]["engagement_rate"].mean(),
        "Plain Statement":        df2[~df2["has_question"] & ~df2["has_number"] & ~df2["has_hashtag"]]["engagement_rate"].mean(),
    }
    formats_clean = {k: round(float(v), 2) for k, v in formats.items() if not np.isnan(v)}
    best_format   = max(formats_clean, key=formats_clean.get)
    worst_format  = min(formats_clean, key=formats_clean.get)

    return {
        "best_format":   best_format,
        "engagement":    formats_clean[best_format],
        "all_formats":   formats_clean,
        "worst_format":  worst_format,
        "insight":       f"'{best_format}' titles generate {formats_clean[best_format]:.2f}% engagement — outperforms '{worst_format}' ({formats_clean[worst_format]:.2f}%).",
    }


# ─────────────────────────────────────────
# 5. BEST CONTENT TOPIC
# ─────────────────────────────────────────

def get_best_topic():
    if "topic" not in df.columns:
        return {"best_topic": "Business & Startups", "insight": "Focus on business content."}

    topic_stats = (
        df.groupby("topic")
        .agg(
            avg_engagement=("engagement_rate", "mean"),
            avg_views=("views", "mean"),
            avg_comments=("comments", "mean"),
            video_count=("title", "count"),
        )
        .round(2)
        .sort_values("avg_engagement", ascending=False)
    )
    topic_stats = topic_stats[topic_stats["video_count"] >= 5]    # min sample size
    best_topic  = topic_stats.index[0]
    best_data   = topic_stats.iloc[0]

    return {
        "best_topic":        best_topic,
        "avg_engagement":    float(best_data["avg_engagement"]),
        "avg_views":         int(best_data["avg_views"]),
        "topic_breakdown":   topic_stats.reset_index().to_dict("records"),
        "insight":           (
            f"'{best_topic}' content dominates with {best_data['avg_engagement']:.2f}% avg engagement "
            f"and {int(best_data['avg_views']):,} avg views."
        ),
    }


# ─────────────────────────────────────────
# 6. POSTING FREQUENCY HEATMAP
# ─────────────────────────────────────────

def get_posting_heatmap():
    heatmap = (
        df.dropna(subset=["hour", "dow"])
        .groupby(["dow", "hour"])
        .agg(avg_engagement=("engagement_rate", "mean"), count=("title", "count"))
        .round(3)
        .reset_index()
    )
    day_map = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
    heatmap["day_name"] = heatmap["dow"].map(day_map)
    heatmap.to_csv(HEATMAP_PATH, index=False)
    return heatmap.to_dict("records")


# ─────────────────────────────────────────
# 7. VIRAL COEFFICIENT ANALYSIS
# ─────────────────────────────────────────

def get_viral_coefficient():
    """
    True viral coefficient = engagement actions / views.
    Higher comment weight per the brief (comments = active participation > likes).
    """
    df["viral_coefficient"] = (
        (df["likes"] * 0.3 + df["comments"] * 0.7) /
        df["views"].replace(0, 1)
    ) * 100

    avg_vc  = round(float(df["viral_coefficient"].mean()), 4)
    top_vc  = df.nlargest(5, "viral_coefficient")[["title", "channel", "views", "comments", "viral_coefficient"]]

    return {
        "avg_viral_coefficient": avg_vc,
        "benchmark":             "A viral coefficient above 0.5% indicates strong organic sharing potential.",
        "top_viral_videos":      top_vc.to_dict("records"),
        "insight":               f"Platform avg viral coefficient: {avg_vc:.3f}%. Videos above this benchmark have outsized growth potential.",
    }


# ─────────────────────────────────────────
# ASSEMBLE FULL RECOMMENDATION PACKAGE
# ─────────────────────────────────────────

print("⚙️  Computing recommendations...\n")

best_day    = get_best_day()
best_hour   = get_best_hour()
best_format = get_best_format()
best_title  = get_best_title_format()
best_topic  = get_best_topic()
heatmap     = get_posting_heatmap()
viral_coeff = get_viral_coefficient()

# ─────────────────────────────────────────
# WEEKLY STRATEGY CARD
# ─────────────────────────────────────────

strategy = {
    "generated_at":   datetime.now().strftime("%Y-%m-%d %H:%M"),
    "dataset_size":   len(df),
    "weekly_strategy": {
        "publish_on":      best_day["best_day"],
        "publish_at":      best_hour["best_hour_label"],
        "content_topic":   best_topic["best_topic"],
        "video_format":    best_format["winner"],
        "title_style":     best_title["best_format"],
        "quick_tip":       (
            f"Create a {best_format['winner']} video on '{best_topic['best_topic']}' "
            f"using a '{best_title['best_format']}' title. "
            f"Publish on {best_day['best_day']} at {best_hour['best_hour_label']}."
        ),
    },
    "best_day":       best_day,
    "best_hour":      best_hour,
    "best_format":    best_format,
    "best_title":     best_title,
    "best_topic":     best_topic,
    "viral_coefficient": viral_coeff,
    "heatmap":        heatmap,
}

with open(OUT_JSON, "w") as f:
    json.dump(strategy, f, indent=2, default=str)

# ─────────────────────────────────────────
# PRINT STRATEGY CARD
# ─────────────────────────────────────────

print(f"""
{'='*60}
  📊 DATA-DRIVEN CONTENT STRATEGY REPORT
{'='*60}

  📅 Best Day to Post    : {best_day['best_day']}
     Engagement          : {best_day['best_engagement']}%
     → {best_day['insight']}

  ⏰ Best Hour to Post   : {best_hour['best_hour_label']}
     Engagement          : {best_hour['best_engagement']}%
     → {best_hour['insight']}

  🎬 Best Format         : {best_format['winner']}
     → {best_format['insight']}

  🏷️  Best Title Style   : {best_title['best_format']}
     Engagement          : {best_title['engagement']}%
     → {best_title['insight']}

  🎯 Best Topic          : {best_topic['best_topic']}
     Engagement          : {best_topic['avg_engagement']:.2f}%
     → {best_topic['insight']}

  🔬 Viral Coefficient   : {viral_coeff['avg_viral_coefficient']:.3f}%
     → {viral_coeff['benchmark']}

{'='*60}
  💡 THIS WEEK'S AI RECOMMENDATION:
  {strategy['weekly_strategy']['quick_tip']}
{'='*60}
""")

print(f"✅ Recommendations saved → {OUT_JSON}")
print(f"✅ Heatmap saved         → {HEATMAP_PATH}")
print(f"✅ Format data saved     → {FORMAT_PATH}")
print("\n🚀 Done!\n")
