import pandas as pd
import numpy as np
import joblib
import os
import re

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# ---------------- PATHS ----------------

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "youtube_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- LOAD DATA ----------------

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------- FEATURE ENGINEERING ----------------

print("\n🔧 Engineering features...")

df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")

# Title-based features
df["title_length"]     = df["title"].apply(lambda x: len(str(x)))
df["title_word_count"] = df["title"].apply(lambda x: len(str(x).split()))
df["has_hashtag"]      = df["title"].apply(lambda x: 1 if "#" in str(x) else 0)
df["has_number"]       = df["title"].apply(
    lambda x: 1 if bool(re.search(r"\d", str(x))) else 0
)
df["has_question"]     = df["title"].apply(lambda x: 1 if "?" in str(x) else 0)

# Time-based features
df["publish_hour"] = df["published_at"].dt.hour.fillna(12).astype(int)
df["publish_dow"]  = df["published_at"].dt.dayofweek.fillna(0).astype(int)
df["publish_year"] = df["published_at"].dt.year.fillna(2023).astype(int)

# Interaction features
df["likes_comments_ratio"] = (
    df["likes"] / df["comments"].replace(0, 1)
).round(4)

df["engagement_x_likes"] = (
    df["engagement_rate"] * df["likes"]
).round(2)

# ---------------- DEFINE FEATURES & TARGET ----------------

FEATURES = [
    "likes",
    "comments",
    "engagement_rate",
    "title_length",
    "title_word_count",
    "has_hashtag",
    "has_number",
    "publish_hour",
    "likes_comments_ratio",
    "engagement_x_likes",
]

TARGET = "views"

df_clean = df[FEATURES + [TARGET]].dropna()

X = df_clean[FEATURES]
y = df_clean[TARGET]

print(f"\n📊 Features used: {len(FEATURES)}")
for i, f in enumerate(FEATURES, 1):
    print(f"   {i:02d}. {f}")

print(f"\n🎯 Target: {TARGET}")
print(f"   Range: {y.min():,.0f} → {y.max():,.0f}")
print(f"   Mean:  {y.mean():,.0f}")

# ---------------- TRAIN / TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✂️  Train: {len(X_train)} samples | Test: {len(X_test)} samples")

# ---------------- MODEL 1: RANDOM FOREST ----------------

print("\n🌳 Training Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
rf_r2    = r2_score(y_test, rf_preds)
rf_mae   = mean_absolute_error(y_test, rf_preds)
rf_rmse  = np.sqrt(mean_squared_error(y_test, rf_preds))

print(f"   R²  : {rf_r2:.4f}")
print(f"   MAE : {rf_mae:,.0f}")
print(f"   RMSE: {rf_rmse:,.0f}")

# ---------------- MODEL 2: GRADIENT BOOSTING ----------------

print("\n⚡ Training Gradient Boosting...")

gb_model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    random_state=42
)
gb_model.fit(X_train, y_train)
gb_preds = gb_model.predict(X_test)
gb_r2    = r2_score(y_test, gb_preds)
gb_mae   = mean_absolute_error(y_test, gb_preds)
gb_rmse  = np.sqrt(mean_squared_error(y_test, gb_preds))

print(f"   R²  : {gb_r2:.4f}")
print(f"   MAE : {gb_mae:,.0f}")
print(f"   RMSE: {gb_rmse:,.0f}")

# ---------------- PICK BEST MODEL ----------------

if rf_r2 >= gb_r2:
    best_model = rf_model
    best_name  = "Random Forest"
    best_r2    = rf_r2
    best_mae   = rf_mae
    best_rmse  = rf_rmse
    best_preds = rf_preds
else:
    best_model = gb_model
    best_name  = "Gradient Boosting"
    best_r2    = gb_r2
    best_mae   = gb_mae
    best_rmse  = gb_rmse
    best_preds = gb_preds

print(f"\n🏆 Best model: {best_name}")

# ---------------- CROSS-VALIDATION ----------------

cv_scores = cross_val_score(
    best_model, X, y, cv=5, scoring="r2"
)
print(f"\n📈 5-Fold Cross-Validation R² scores:")
for i, s in enumerate(cv_scores, 1):
    print(f"   Fold {i}: {s:.4f}")
print(f"   Mean CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ---------------- FEATURE IMPORTANCE ----------------

importance_df = pd.DataFrame({
    "feature":    FEATURES,
    "importance": best_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\n📌 Feature Importances:")
for _, row in importance_df.iterrows():
    bar = "█" * int(row["importance"] * 50)
    print(f"   {row['feature']:<25} {bar} {row['importance']:.4f}")

# ---------------- SAVE MODEL + METADATA ----------------

model_path = os.path.join(MODEL_DIR, "viral_prediction_model.pkl")

save_package = {
    "model":           best_model,
    "features":        FEATURES,
    "model_name":      best_name,
    "r2_score":        best_r2,
    "mae":             best_mae,
    "rmse":            best_rmse,
    "cv_mean":         float(cv_scores.mean()),
    "cv_std":          float(cv_scores.std()),
    "feature_importance": importance_df.to_dict("records"),
    "y_test":          y_test.tolist(),
    "y_pred":          best_preds.tolist(),
    "train_size":      len(X_train),
    "test_size":       len(X_test),
}

joblib.dump(save_package, model_path)

print(f"\n✅ Model saved → {model_path}")
print(f"\n{'='*50}")
print(f"  MODEL SUMMARY")
print(f"{'='*50}")
print(f"  Algorithm : {best_name}")
print(f"  R² Score  : {best_r2:.4f}  ({best_r2*100:.1f}% variance explained)")
print(f"  MAE       : {best_mae:,.0f} views")
print(f"  RMSE      : {best_rmse:,.0f} views")
print(f"  CV R²     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Features  : {len(FEATURES)}")
print(f"{'='*50}")
print("\n🚀 Done! You can now run the dashboard.\n")