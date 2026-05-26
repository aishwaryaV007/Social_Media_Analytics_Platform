"""
sentiment_analysis.py  (Rebuilt)
==================================
Runs NLP sentiment + Problem Awareness analysis on:
  1. Video DESCRIPTIONS  (28,000+ rich text entries we already have)
  2. Video TITLES         (as a secondary signal)

Produces:
  data/sentiment_results.csv   — one row per video, full sentiment breakdown
  data/keyword_results.csv     — top 30 keywords with sentiment labels
  data/struggle_topics.csv     — detected "struggle/problem" topics

Labels:
  sentiment    → Positive / Neutral / Negative
  pa_label     → Relatable / Neutral / Critical
  pa_score     → 0-100 Problem Awareness score
"""

import pandas as pd
import os
import re
import nltk
from collections import Counter

nltk.download("vader_lexicon", quiet=True)
nltk.download("stopwords", quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(BASE_DIR, "data")

DATA_PATH    = os.path.join(DATA_DIR, "youtube_data.csv")
OUT_PATH     = os.path.join(DATA_DIR, "sentiment_results.csv")
KEYWORD_PATH = os.path.join(DATA_DIR, "keyword_results.csv")
STRUGGLE_PATH = os.path.join(DATA_DIR, "struggle_topics.csv")

# ─────────────────────────────────────────
# PROBLEM AWARENESS TRIGGERS
# Words / phrases that signal an audience felt understood or identified a struggle
# ─────────────────────────────────────────

STRUGGLE_WORDS = {
    # Financial struggles
    "money", "debt", "broke", "poor", "salary", "loan", "savings", "afford",
    # Career / ambition struggles
    "job", "unemployed", "career", "work", "boss", "startup", "fail", "failure",
    "rejection", "dropout", "college", "degree",
    # Mental health / motivation
    "anxiety", "stress", "fear", "confidence", "motivation", "mindset",
    "procrastination", "lazy", "overwhelmed", "burnout", "pressure",
    # Relatability signals
    "struggle", "problem", "issue", "challenge", "mistake", "wrong",
    "nobody", "alone", "lost", "confused", "truth", "reality",
    # Aspiration / transformation
    "dream", "success", "rich", "grow", "change", "transform", "better",
    "goals", "achieve", "hustle", "grind",
}

RELATABLE_TRIGGERS = [
    "finally someone", "nobody talks", "no one talks", "so true",
    "i needed this", "needed to hear", "same here", "same problem",
    "me too", "literally me", "this is real", "real talk",
    "been struggling", "going through", "dealing with",
    "thank you for this", "life changing", "eye opening",
    "changed my perspective", "wake up call",
]

sia    = SentimentIntensityAnalyzer()
STOPS  = set(stopwords.words("english")) | {
    "the", "a", "an", "in", "of", "to", "and", "for", "is", "on",
    "with", "this", "that", "how", "why", "what", "when", "are",
    "your", "you", "from", "have", "has", "had", "will", "can",
    "into", "about", "more", "than", "just", "also", "now", "one",
    "get", "got", "make", "made", "like", "know", "want", "need",
}


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def clean_text(text: str) -> str:
    """Strip URLs, emojis, special chars — keep meaningful words."""
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # remove URLs
    text = re.sub(r"[^\w\s']", " ", text)                  # keep words
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def analyze_sentiment(text: str) -> dict:
    """Full sentiment + PA analysis for a single text block."""
    raw   = str(text)
    lower = clean_text(raw)
    scores = sia.polarity_scores(raw[:5000])               # VADER limit guard
    compound = scores["compound"]

    # Sentiment label
    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    # Problem Awareness score
    words        = lower.split()
    struggle_hits = sum(1 for w in words if w in STRUGGLE_WORDS)
    trigger_hits  = sum(1 for t in RELATABLE_TRIGGERS if t in lower)

    pa_score = min(
        int((struggle_hits / max(len(words), 1)) * 400) + (trigger_hits * 15),
        100
    )

    is_relatable = (trigger_hits > 0) or (struggle_hits >= 3)

    pa_label = (
        "Relatable" if is_relatable else
        "Critical"  if sentiment == "Negative" else
        "Neutral"
    )

    return {
        "sentiment":      sentiment,
        "compound_score": round(compound, 4),
        "positive_score": round(scores["pos"], 4),
        "negative_score": round(scores["neg"], 4),
        "neutral_score":  round(scores["neu"], 4),
        "pa_score":       pa_score,
        "is_relatable":   is_relatable,
        "pa_label":       pa_label,
        "struggle_hits":  struggle_hits,
    }


def extract_keywords(text: str, top_n: int = 5) -> list:
    """Extract meaningful keywords from text."""
    words = re.findall(r"\b[a-zA-Z]{4,}\b", clean_text(text))
    filtered_words = [w for w in words if w not in STOPS]
    return filtered_words[:top_n]


def detect_topic(title: str, description: str) -> str:
    """Detect content topic from title + description."""
    combined = (str(title) + " " + str(description)).lower()

    if any(w in combined for w in ["ai", "artificial intelligence", "machine learning", "chatgpt"]):
        return "AI & Technology"
    if any(w in combined for w in ["money", "invest", "stock", "wealth", "crore", "rich", "profit"]):
        return "Finance & Wealth"
    if any(w in combined for w in ["startup", "entrepreneur", "business", "brand", "marketing"]):
        return "Business & Startups"
    if any(w in combined for w in ["productivity", "habit", "routine", "focus", "time management"]):
        return "Productivity"
    if any(w in combined for w in ["mindset", "motivation", "anxiety", "mental", "stress", "psychology"]):
        return "Mental Health & Mindset"
    if any(w in combined for w in ["podcast", "interview", "conversation", "episode"]):
        return "Podcast"
    if any(w in combined for w in ["shorts", "#shorts"]):
        return "Short-Form Content"
    if any(w in combined for w in ["career", "job", "salary", "hire", "skill", "freelance"]):
        return "Career & Skills"
    return "General"


# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────

print("\n[INFO] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"   [SUCCESS] {len(df):,} videos loaded")

# ─────────────────────────────────────────
# FEATURE ENGINEERING
# Use BOTH description AND title for richer signal
# ─────────────────────────────────────────

print("\n[INFO] Running sentiment + Problem Awareness analysis...")
print("   (Analysing video descriptions — the richest text signal we have)\n")

results = []

for idx, row in df.iterrows():
    title       = str(row.get("title", ""))
    description = str(row.get("description", ""))

    # Use description as primary text; fall back to title if description is empty
    primary_text = description if len(description) > 80 else title

    analysis = analyze_sentiment(primary_text)

    # Detect content topic
    topic = detect_topic(title, description)

    # Format detection
    is_short = "#shorts" in title.lower() or "#short" in title.lower()
    has_question = "?" in title
    has_number = bool(re.search(r"\d+", title))

    results.append({
        "title":          title,
        "channel":        row.get("channel", ""),
        "views":          row.get("views", 0),
        "likes":          row.get("likes", 0),
        "comments":       row.get("comments", 0),
        "engagement_rate": row.get("engagement_rate", 0),
        "viral_score":    row.get("viral_score", 0),
        "published_at":   row.get("published_at", ""),
        "topic":          topic,
        "is_short_form":  is_short,
        "has_question":   has_question,
        "has_number":     has_number,
        **analysis,
    })

    if (idx + 1) % 1000 == 0:
        print(f"   Processed {idx+1:,} / {len(df):,} ...")

result_df = pd.DataFrame(results)

print(f"\n[SUCCESS] Analysis complete for {len(result_df):,} videos")

# ─────────────────────────────────────────
# KEYWORD EXTRACTION
# ─────────────────────────────────────────

print("\n[INFO] Extracting top keywords...")

all_words = []
for _, row in df.iterrows():
    kws = extract_keywords(str(row.get("title", "")) + " " + str(row.get("description", ""))[:500])
    all_words.extend(kws[:10])

top_keywords = Counter(all_words).most_common(50)

keyword_rows = []
for word, count in top_keywords:
    # Tag sentiment of this keyword
    kw_sentiment = sia.polarity_scores(word)["compound"]
    kw_label     = "Positive" if kw_sentiment > 0.05 else ("Negative" if kw_sentiment < -0.05 else "Neutral")

    keyword_rows.append({
        "keyword":   word,
        "count":     count,
        "sentiment": kw_label,
        "category":  "All",
    })

keyword_df = pd.DataFrame(keyword_rows)

# ─────────────────────────────────────────
# STRUGGLE TOPIC ANALYSIS
# ─────────────────────────────────────────

print("\n[INFO] Detecting struggle topics...")

struggle_words_found = []
for _, row in df.iterrows():
    combined = clean_text(str(row.get("title", "")) + " " + str(row.get("description", ""))[:800])
    words    = combined.split()
    hits     = [w for w in words if w in STRUGGLE_WORDS]
    struggle_words_found.extend(hits)

struggle_counts = Counter(struggle_words_found).most_common(30)

struggle_rows = []
for word, count in struggle_counts:
    struggle_rows.append({
        "struggle_topic": word,
        "frequency":      count,
        "theme": (
            "Finance"   if word in {"money","debt","salary","loan","savings","invest","wealth","afford","profit","rich"} else
            "Career"    if word in {"job","career","work","startup","fail","failure","rejection","dropout","degree","freelance"} else
            "Mindset"   if word in {"anxiety","stress","fear","confidence","motivation","mindset","procrastination","burnout","pressure","overwhelmed"} else
            "Aspiration"
        ),
    })

struggle_df = pd.DataFrame(struggle_rows)

# ─────────────────────────────────────────
# SAVE ALL OUTPUTS
# ─────────────────────────────────────────

result_df.to_csv(OUT_PATH, index=False)
keyword_df.to_csv(KEYWORD_PATH, index=False)
struggle_df.to_csv(STRUGGLE_PATH, index=False)

# ─────────────────────────────────────────
# PRINT SUMMARY
# ─────────────────────────────────────────

total      = len(result_df)
pos_pct    = (result_df["sentiment"] == "Positive").sum() / total * 100
neg_pct    = (result_df["sentiment"] == "Negative").sum() / total * 100
neu_pct    = (result_df["sentiment"] == "Neutral").sum()  / total * 100
relatable  = result_df["is_relatable"].sum()
avg_pa     = result_df["pa_score"].mean()

print(f"""
{'='*55}
  SENTIMENT ANALYSIS COMPLETE
{'='*55}
  Total Videos Analysed  : {total:,}
  Positive Sentiment     : {pos_pct:.1f}%
  Negative Sentiment     : {neg_pct:.1f}%
  Neutral Sentiment      : {neu_pct:.1f}%
  Relatable Content      : {relatable:,} videos ({relatable/total*100:.1f}%)
  Avg Problem Awareness  : {avg_pa:.1f} / 100

  Top Topic by Engagement:
    {result_df.groupby('topic')['engagement_rate'].mean().idxmax()}

  Files saved:
    -> {OUT_PATH}
    -> {KEYWORD_PATH}
    -> {STRUGGLE_PATH}
{'='*55}
""")

print("[INFO] Done!\n")