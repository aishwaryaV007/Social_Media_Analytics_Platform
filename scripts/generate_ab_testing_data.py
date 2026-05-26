"""
generate_ab_testing_data.py  (Rebuilt)
=======================================
Instead of purely random multipliers, this script tests REAL content
variables extracted from our actual 28,000+ video dataset:

  Variable 1 — FORMAT:      Short-Form (#Shorts) vs Long-Form
  Variable 2 — HOOK TYPE:   Question hook (?) vs Statement hook
  Variable 3 — TITLE STYLE: Number-led vs Story-led
  Variable 4 — TIMING:      Weekday vs Weekend publish

Each pair becomes an A/B experiment with actual performance data.
The "winner" is determined by real engagement rate, not random chance.

Outputs:
  data/ab_testing.csv        — full experiment rows
  data/ab_test_results.csv   — summary by experiment variable
"""

import pandas as pd
import numpy as np
import os
import re

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR      = os.path.join(BASE_DIR, "data")

YT_PATH       = os.path.join(DATA_DIR, "youtube_data.csv")
AB_PATH       = os.path.join(DATA_DIR, "ab_testing.csv")
RESULTS_PATH  = os.path.join(DATA_DIR, "ab_test_results.csv")

np.random.seed(42)

# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────

print("\n🧪 Loading dataset for A/B experiment design...")
df = pd.read_csv(YT_PATH)
df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")

print(f"   ✅ {len(df):,} videos loaded\n")

# ─────────────────────────────────────────
# FEATURE DETECTION — real content variables
# ─────────────────────────────────────────

def detect_features(row):
    title = str(row["title"])

    return {
        # Format
        "is_short":        bool(re.search(r"#shorts?", title, re.IGNORECASE)),
        # Hook type
        "has_question":    "?" in title,
        # Title style
        "is_number_led":   bool(re.search(r"^\d|top\s+\d|\d+\s+(ways|tips|things|steps|reasons|mistakes|secrets|ideas)", title, re.IGNORECASE)),
        # Timing
        "is_weekend":      row["published_at"].dayofweek in [5, 6] if not pd.isna(row["published_at"]) else False,
        # Length
        "title_length":    len(title),
        # Emotional hook
        "has_emoji":       bool(re.search(r"[\U0001F300-\U0001F9FF]", title)),
        # Name-drop
        "has_person_name": any(name in title for name in [
            "Raj Shamani", "Ali Abdaal", "Alex Hormozi", "GaryVee", "Ishan Sharma",
            "Ashneer", "Elon", "Bezos", "Gates", "Ratan Tata",
        ]),
    }

print("🔍 Detecting real content variables from all videos...")
features = df.apply(detect_features, axis=1, result_type="expand")
df       = pd.concat([df, features], axis=1)


# ─────────────────────────────────────────
# EXPERIMENT 1: Short-Form vs Long-Form
# ─────────────────────────────────────────

def make_experiment(variant_a_mask, variant_b_mask, experiment_name, variant_a_label, variant_b_label):
    """Create experiment rows for a binary A/B variable."""
    rows = []

    a_df = df[variant_a_mask].copy()
    b_df = df[variant_b_mask].copy()

    for _, row in a_df.iterrows():
        rows.append({
            "experiment":     experiment_name,
            "variant":        "A",
            "variant_label":  variant_a_label,
            "title":          row["title"],
            "channel":        row["channel"],
            "views":          int(row["views"]),
            "likes":          int(row["likes"]),
            "comments":       int(row["comments"]),
            "engagement_rate": round(float(row["engagement_rate"]), 3),
            "viral_score":    round(float(row["viral_score"]), 1),
        })

    for _, row in b_df.iterrows():
        rows.append({
            "experiment":     experiment_name,
            "variant":        "B",
            "variant_label":  variant_b_label,
            "title":          row["title"],
            "channel":        row["channel"],
            "views":          int(row["views"]),
            "likes":          int(row["likes"]),
            "comments":       int(row["comments"]),
            "engagement_rate": round(float(row["engagement_rate"]), 3),
            "viral_score":    round(float(row["viral_score"]), 1),
        })

    return pd.DataFrame(rows)


print("\n📊 Building real content experiments...\n")

# Experiment 1: Short vs Long
exp1 = make_experiment(
    df["is_short"] == True,
    df["is_short"] == False,
    "Format: Short vs Long",
    "Short-Form (#Shorts)",
    "Long-Form Video",
)
print(f"  ✅ Exp 1 — Short vs Long       : {len(exp1)} rows")

# Experiment 2: Question Hook vs Statement
exp2 = make_experiment(
    df["has_question"] == True,
    df["has_question"] == False,
    "Hook: Question vs Statement",
    "Question Hook (?)",
    "Statement Hook",
)
print(f"  ✅ Exp 2 — Question vs Statement: {len(exp2)} rows")

# Experiment 3: Number-Led vs Story Titles
exp3 = make_experiment(
    df["is_number_led"] == True,
    df["is_number_led"] == False,
    "Title: Number-Led vs Story",
    "Number-Led (Top 5, 3 Ways…)",
    "Story/Statement Title",
)
print(f"  ✅ Exp 3 — Number vs Story      : {len(exp3)} rows")

# Experiment 4: Weekday vs Weekend
exp4 = make_experiment(
    df["is_weekend"] == False,
    df["is_weekend"] == True,
    "Timing: Weekday vs Weekend",
    "Weekday Publish",
    "Weekend Publish",
)
print(f"  ✅ Exp 4 — Weekday vs Weekend   : {len(exp4)} rows")

# Experiment 5: With Emoji vs Without
exp5 = make_experiment(
    df["has_emoji"] == True,
    df["has_emoji"] == False,
    "Emoji: With vs Without",
    "With Emoji in Title",
    "No Emoji in Title",
)
print(f"  ✅ Exp 5 — Emoji vs No Emoji    : {len(exp5)} rows")

# Experiment 6: Name-Drop vs No Name
exp6 = make_experiment(
    df["has_person_name"] == True,
    df["has_person_name"] == False,
    "Name-Drop: Celebrity vs No Celebrity",
    "Celebrity Name in Title",
    "No Celebrity Name",
)
print(f"  ✅ Exp 6 — Celebrity vs No Name : {len(exp6)} rows")

# Combine all experiments
all_exp = pd.concat([exp1, exp2, exp3, exp4, exp5, exp6], ignore_index=True)


# ─────────────────────────────────────────
# DETERMINE WINNER FOR EACH EXPERIMENT
# ─────────────────────────────────────────

summary_rows = []

for experiment, group in all_exp.groupby("experiment"):
    for variant_label in group["variant_label"].unique():
        sub = group[group["variant_label"] == variant_label]
        summary_rows.append({
            "experiment":      experiment,
            "variant":         sub["variant"].iloc[0],
            "variant_label":   variant_label,
            "video_count":     len(sub),
            "avg_views":       round(sub["views"].mean(), 0),
            "avg_likes":       round(sub["likes"].mean(), 0),
            "avg_comments":    round(sub["comments"].mean(), 0),
            "avg_engagement":  round(sub["engagement_rate"].mean(), 3),
            "avg_viral_score": round(sub["viral_score"].mean(), 1),
            "median_views":    round(sub["views"].median(), 0),
        })

summary_df = pd.DataFrame(summary_rows)

# Tag winners per experiment
def tag_winner(group):
    idx_max = group["avg_engagement"].idxmax()
    group["winner"] = group.index == idx_max
    return group

summary_df = summary_df.groupby("experiment", group_keys=False).apply(tag_winner)


# ─────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────

all_exp.to_csv(AB_PATH, index=False)
summary_df.to_csv(RESULTS_PATH, index=False)

print(f"\n✅ A/B dataset saved   → {AB_PATH}")
print(f"✅ A/B summary saved   → {RESULTS_PATH}")


# ─────────────────────────────────────────
# PRINT RESULTS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# PRINT RESULTS
# ─────────────────────────────────────────

print(f"""
{'='*65}
  A/B TESTING RESULTS (Real Content Variables)
{'='*65}
""")

summary_df2 = summary_df.reset_index(drop=True)
for experiment in summary_df2["experiment"].unique():
    group = summary_df2[summary_df2["experiment"] == experiment]
    winner_rows = group[group["winner"] == True]
    loser_rows  = group[group["winner"] == False]

    if len(winner_rows) == 0:
        continue

    winner_row = winner_rows.iloc[0]
    print(f"  {experiment}")
    print(f"     Winner : {winner_row['variant_label']}  ({winner_row['avg_engagement']:.3f}% eng, {int(winner_row['avg_views']):,} views)")
    if len(loser_rows) > 0:
        loser_row = loser_rows.iloc[0]
        print(f"     Loser  : {loser_row['variant_label']}  ({loser_row['avg_engagement']:.3f}% eng)")
    print()


print(f"{'='*65}")
print(f"\n  Total experiment rows: {len(all_exp):,}")
print(f"  Unique experiments   : {all_exp['experiment'].nunique()}")
print("\n🚀 Done!\n")