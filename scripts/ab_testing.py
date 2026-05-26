import pandas as pd

# Load dataset
df = pd.read_csv("../data/ab_testing.csv")

# Calculate engagement rate
df["engagement_rate"] = (
    (df["likes"] + df["comments"]) / df["views"]
) * 100

# Group analysis
group_results = df.groupby("version")[
    ["views", "likes", "comments", "engagement_rate"]
].mean()

print("\nA/B Testing Results:\n")

print(group_results)

# Determine winner
winner = group_results["engagement_rate"].idxmax()

print(f"\nBest Performing Version: {winner}")

# Save results
group_results.to_csv("../data/ab_test_results.csv")

print("\nA/B Testing completed successfully!")