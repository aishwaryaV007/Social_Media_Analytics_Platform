from googleapiclient.discovery import build
import pandas as pd
import time
from dotenv import load_dotenv
import os

# ==========================================
# LOAD ENV VARIABLES
# ==========================================

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")

# ==========================================
# API KEY VALIDATION
# ==========================================

if not API_KEY:

    raise ValueError(
        "YouTube API key not found. "
        "Check your .env file."
    )

# ==========================================
# BASE DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "youtube_data.csv"
)

# ==========================================
# API SETUP
# ==========================================

youtube = build(
    "youtube",
    "v3",
    developerKey=API_KEY
)

# ==========================================
# CREATOR-FOCUSED KEYWORDS
# ==========================================

keywords = [

    "Raj Shamani business",
    "Raj Shamani startup",

    "Ali Abdaal productivity",
    "Ali Abdaal business",

    "Alex Hormozi entrepreneurship",
    "Alex Hormozi marketing",

    "GaryVee branding",
    "GaryVee content strategy",

    "Ishan Sharma AI startup",
    "Ishan Sharma freelancing"
]

# ==========================================
# STORAGE
# ==========================================

all_videos = []

# ==========================================
# FETCH ENGINE
# ==========================================

for keyword in keywords:

    print(f"\nFetching videos for: {keyword}")

    next_page_token = None

    # Fetch multiple pages
    for page in range(5):

        try:

            request = youtube.search().list(
                part="snippet",
                q=keyword,
                type="video",
                maxResults=50,
                pageToken=next_page_token
            )

            response = request.execute()

            video_ids = []

            for item in response["items"]:

                if "videoId" in item["id"]:

                    video_ids.append(
                        item["id"]["videoId"]
                    )

            # Skip if no videos found
            if not video_ids:

                print("No videos found.")
                continue

            # ==========================================
            # VIDEO DETAILS
            # ==========================================

            stats_request = youtube.videos().list(
                part="statistics,snippet,contentDetails",
                id=",".join(video_ids)
            )

            stats_response = stats_request.execute()

            # ==========================================
            # PROCESS VIDEOS
            # ==========================================

            for video in stats_response["items"]:

                try:

                    snippet = video["snippet"]
                    statistics = video["statistics"]

                    title = snippet.get(
                        "title",
                        "Unknown"
                    )

                    channel = snippet.get(
                        "channelTitle",
                        "Unknown"
                    )

                    published_at = snippet.get(
                        "publishedAt",
                        "Unknown"
                    )

                    description = snippet.get(
                        "description",
                        ""
                    )

                    views = int(
                        statistics.get(
                            "viewCount",
                            0
                        )
                    )

                    likes = int(
                        statistics.get(
                            "likeCount",
                            0
                        )
                    )

                    comments = int(
                        statistics.get(
                            "commentCount",
                            0
                        )
                    )

                    # ==========================================
                    # ENGAGEMENT RATE
                    # ==========================================

                    engagement_rate = (
                        (likes + comments)
                        / max(views, 1)
                    ) * 100

                    # ==========================================
                    # VIRAL SCORE
                    # ==========================================

                    viral_score = (
                        (likes * 0.4)
                        + (comments * 0.6)
                    )

                    # ==========================================
                    # CATEGORY
                    # ==========================================

                    category = "Business"

                    # ==========================================
                    # SAVE ROW
                    # ==========================================

                    all_videos.append({

                        "keyword": keyword,

                        "category": category,

                        "title": title,

                        "channel": channel,

                        "published_at": published_at,

                        "description": description,

                        "views": views,

                        "likes": likes,

                        "comments": comments,

                        "engagement_rate": round(
                            engagement_rate,
                            2
                        ),

                        "viral_score": round(
                            viral_score,
                            2
                        )
                    })

                except Exception as e:

                    print(
                        "Video Processing Error:",
                        e
                    )

            # ==========================================
            # NEXT PAGE
            # ==========================================

            next_page_token = response.get(
                "nextPageToken"
            )

            if not next_page_token:
                break

            print(
                f"Completed Page {page + 1} "
                f"for {keyword}"
            )

            time.sleep(1)

        except Exception as e:

            print(
                f"Fetch Error for {keyword}:",
                e
            )

            break

# ==========================================
# CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(all_videos)

# ==========================================
# CHECK EMPTY DATAFRAME
# ==========================================

if df.empty:

    print("\nNo data fetched from YouTube API.")
    exit()

# ==========================================
# REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates(
    subset=["title"]
)

# ==========================================
# SORT BY VIEWS
# ==========================================

df = df.sort_values(
    by="views",
    ascending=False
)

# ==========================================
# RESET INDEX
# ==========================================

df = df.reset_index(drop=True)

# ==========================================
# SAVE CSV
# ==========================================

df.to_csv(
    DATA_PATH,
    index=False
)

# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nDataset Created Successfully!")

print("\nTop 5 Rows:")
print(df.head())

print(f"\nTotal Rows: {len(df)}")

print("\nColumns:")
print(df.columns)

print("\nData Saved To:")
print(DATA_PATH)