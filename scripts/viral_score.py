import pandas as pd

# ---------------- LOAD DATA ----------------

df = pd.read_csv("../data/youtube_data.csv")

# ---------------- VIRAL SCORE FORMULA ----------------

df["viral_score"] = (
    (df["views"] * 0.5)
    +
    (df["likes"] * 0.3)
    +
    (df["comments"] * 0.2)
)

# ---------------- SORT ----------------

df = df.sort_values(
    by="viral_score",
    ascending=False
)

# ---------------- SAVE ----------------

df.to_csv(
    "../data/viral_scores.csv",
    index=False
)

# ---------------- OUTPUT ----------------

print("\nViral Score Dataset Created!")

print(df[[
    "title",
    "views",
    "likes",
    "comments",
    "viral_score"
]].head())