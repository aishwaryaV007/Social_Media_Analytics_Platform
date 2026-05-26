"""
fetch_comments.py
=================
Fetches real YouTube comments for the top 100 most-viewed videos
in our dataset, then runs VADER sentiment + Problem Awareness detection.

Outputs:
  data/comments_analyzed.csv  — one row per comment
  data/problem_awareness.csv  — one row per video (aggregated PA score)
"""

import pandas as pd
import os
import time
import re
import nltk
from collections import Counter

nltk.download("vader_lexicon", quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from googleapiclient.discovery import build
from dotenv import load_dotenv

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────

load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY")

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
YT_PATH    = os.path.join(DATA_DIR, "youtube_data.csv")
OUT_PATH   = os.path.join(DATA_DIR, "comments_analyzed.csv")
PA_PATH    = os.path.join(DATA_DIR, "problem_awareness.csv")

COMMENTS_PER_VIDEO = 20
TOP_N_VIDEOS       = 100

# ─────────────────────────────────────────
# PROBLEM AWARENESS DETECTION
# Core logic: find comments that signal deep emotional resonance
# ─────────────────────────────────────────

RELATABLE_TRIGGERS = [
    # Personal identification
    "me too", "same here", "same", "relatable", "this is me",
    "literally me", "i needed this", "needed to hear",
    # Struggle acknowledgement
    "struggle", "struggling", "anxiety", "depressed", "overwhelmed",
    "nobody talks", "no one talks", "finally someone", "real talk",
    # Positive resonance
    "changed my life", "life changing", "so helpful", "best video",
    "eye opening", "mind blown", "wake up call", "saved me",
    "thank you", "grateful", "blessed", "you understood",
    # Problem awareness
    "never thought", "didn't realize", "didn't know", "so true",
    "i've been", "been dealing", "going through",
]

sia = SentimentIntensityAnalyzer()


def classify_comment(text: str) -> dict:
    """
    Returns sentiment label, compound score, and problem awareness flag.
    """
    text_lower = str(text).lower()
    scores     = sia.polarity_scores(text)
    compound   = scores["compound"]

    # Sentiment label
    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    # Problem awareness / relatability detection
    is_relatable = any(trigger in text_lower for trigger in RELATABLE_TRIGGERS)

    # Count trigger hits for a PA score (0-100)
    trigger_hits = sum(1 for t in RELATABLE_TRIGGERS if t in text_lower)
    pa_score     = min(int((trigger_hits / 3) * 100), 100)

    # Emotional depth: combines compound strength + relatability
    emotional_depth = round(abs(compound) * 50 + (pa_score * 0.5), 1)

    return {
        "sentiment":       sentiment,
        "compound_score":  round(compound, 4),
        "is_relatable":    is_relatable,
        "pa_score":        pa_score,
        "emotional_depth": emotional_depth,
        "label":           "Relatable" if is_relatable else (
                               "Critical" if sentiment == "Negative" else "Neutral"
                           ),
    }


# ─────────────────────────────────────────
# LOAD DATA — pick top N videos by views
# ─────────────────────────────────────────

df = pd.read_csv(YT_PATH)
df = df.dropna(subset=["views"]).sort_values("views", ascending=False)

# We need video IDs — reconstruct from keyword search
# Since we only stored titles/channels not video IDs, we'll search by title
# Alternative: use the description URLs to extract video IDs

def extract_video_id_from_description(description: str) -> str:
    """Try to find the video's own ID from its description links."""
    if not isinstance(description, str):
        return None
    # Pattern: youtu.be/XXXXXXXXXXX or youtube.com/watch?v=XXXXXXXXXXX
    patterns = [
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/watch\?v=([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, description)
        if m:
            return m.group(1)
    return None


# ─────────────────────────────────────────
# YOUTUBE API SETUP
# ─────────────────────────────────────────

if not API_KEY:
    raise ValueError("YOUTUBE_API_KEY not found in .env file.")

youtube = build("youtube", "v3", developerKey=API_KEY)


def fetch_comments_for_video(video_id: str, max_results: int = 20) -> list:
    """Fetch top comments for a video. Returns list of comment strings."""
    try:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=max_results,
            order="relevance",        # top-ranked comments first
            textFormat="plainText",
        )
        response = request.execute()
        comments = []
        for item in response.get("items", []):
            text = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(text)
        return comments
    except Exception as e:
        # Comments disabled / private / quota exceeded
        return []


def search_video_id(title: str, channel: str) -> str:
    """Search YouTube for a video by title+channel and return its ID."""
    try:
        query   = f"{title} {channel}"[:100]
        request = youtube.search().list(
            part="snippet",
            q=query,
            type="video",
            maxResults=1,
        )
        response = request.execute()
        items    = response.get("items", [])
        if items:
            return items[0]["id"]["videoId"]
    except Exception:
        pass
    return None


# ─────────────────────────────────────────
# MAIN FETCH LOOP
# ─────────────────────────────────────────

print(f"\n🚀 Fetching comments for top {TOP_N_VIDEOS} videos...")
print(f"   Each video: up to {COMMENTS_PER_VIDEO} comments\n")

top_videos    = df.head(TOP_N_VIDEOS).reset_index(drop=True)
all_comments  = []
pa_per_video  = []

for idx, row in top_videos.iterrows():
    title   = row["title"]
    channel = row["channel"]
    views   = int(row["views"])

    print(f"  [{idx+1:>3}/{TOP_N_VIDEOS}] {title[:60]}...")

    # Step 1: Try to extract video ID from description
    video_id = extract_video_id_from_description(row.get("description", ""))

    # Step 2: Fallback — search YouTube
    if not video_id:
        video_id = search_video_id(title, channel)
        time.sleep(0.3)                     # be gentle on quota

    if not video_id:
        print(f"         ⚠️  Could not find video ID — skipping")
        continue

    # Step 3: Fetch comments
    comments = fetch_comments_for_video(video_id, COMMENTS_PER_VIDEO)

    if not comments:
        print(f"         ℹ️  No comments fetched (disabled or quota)")
        continue

    print(f"         ✅ {len(comments)} comments fetched")

    # Step 4: Analyse each comment
    video_pa_scores = []
    relatable_count = 0

    for comment_text in comments:
        result = classify_comment(comment_text)
        video_pa_scores.append(result["pa_score"])
        if result["is_relatable"]:
            relatable_count += 1

        all_comments.append({
            "video_title":     title,
            "channel":         channel,
            "video_id":        video_id,
            "views":           views,
            "comment":         comment_text,
            "sentiment":       result["sentiment"],
            "compound_score":  result["compound_score"],
            "is_relatable":    result["is_relatable"],
            "pa_score":        result["pa_score"],
            "emotional_depth": result["emotional_depth"],
            "label":           result["label"],
        })

    # Step 5: Aggregate PA score for this video
    avg_pa    = round(sum(video_pa_scores) / max(len(video_pa_scores), 1), 1)
    rel_rate  = round((relatable_count / max(len(comments), 1)) * 100, 1)

    pa_per_video.append({
        "video_title":      title,
        "channel":          channel,
        "video_id":         video_id,
        "views":            views,
        "engagement_rate":  row.get("engagement_rate", 0),
        "viral_score":      row.get("viral_score", 0),
        "comments_fetched": len(comments),
        "avg_pa_score":     avg_pa,
        "relatable_rate":   rel_rate,          # % of comments that are relatable
        "pa_tier":          (
            "High Resonance"   if avg_pa >= 30 else
            "Medium Resonance" if avg_pa >= 10 else
            "Low Resonance"
        ),
    })

    time.sleep(0.5)    # respect API quota


# ─────────────────────────────────────────
# SAVE OUTPUTS
# ─────────────────────────────────────────

if all_comments:
    comments_df = pd.DataFrame(all_comments)
    comments_df.to_csv(OUT_PATH, index=False)
    print(f"\n✅ Comments saved  → {OUT_PATH}")
    print(f"   Total comments analysed : {len(comments_df)}")
    print(f"   Relatable comments      : {comments_df['is_relatable'].sum()}")
    print(f"   Avg PA Score            : {comments_df['pa_score'].mean():.1f}")
else:
    print("\n⚠️  No comments were collected.")

if pa_per_video:
    pa_df = pd.DataFrame(pa_per_video).sort_values("avg_pa_score", ascending=False)
    pa_df.to_csv(PA_PATH, index=False)
    print(f"\n✅ Problem Awareness data → {PA_PATH}")
    print(f"   Videos with data        : {len(pa_df)}")
    print(f"\n📊 Top 5 Most Resonant Videos:")
    for _, r in pa_df.head(5).iterrows():
        print(f"   {r['video_title'][:55]}... PA={r['avg_pa_score']}")

print("\n🚀 Comment fetch complete!\n")
