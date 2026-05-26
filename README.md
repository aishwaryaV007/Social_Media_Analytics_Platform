# 🌐 Social Media Analytics (SMA) Platform

An evidence-based analytics ecosystem that replaces creative guesswork with advanced statistical modeling, Natural Language Processing (NLP), and machine learning (ML) to optimize digital content strategy and community engagement.

> [!NOTE]
> This platform ingests YouTube creator metrics, performs deep sentiment and relatability analysis on comments, trains virality prediction models, and calculates A/B testing significance to drive maximum audience resonance.

---

## 🗺️ Dashboard Modules (8 Core Panels)

The platform features a multi-page **Streamlit** dashboard accessible via sidebar navigation:

1. **Platform Overview**: Visualizes aggregated channel traffic, total views, likes, comments, and engagement distributions with interactive Plotly charts.
2. **AI Virality Prediction**: Ingests features (like expected likes, comment ratio, title parameters) and uses a trained **Random Forest Regressor** to estimate video reach.
3. **Sentiment & Resonance**: Analyzes comment threads to output a **Problem Awareness (PA) Score** (0-100), showing how deeply content resonates with target audience pain points.
4. **Viral Score Intelligence**: Calculates a normalized Z-Score metric ("Viral Score") to find statistical content outliers that outperformed standard algorithms.
5. **A/B Testing Framework**: Computes Student's t-test p-values on title/format variants (e.g., Short vs. Long, Statement vs. Question hook) to prove statistical significance.
6. **Executive Insights**: Translates overall data trends into clear risk assessments, category wins, and an automated consulting report.
7. **AI-Driven Recommender**: Computes an optimal posting heatmap, tag cluster recommendations, and exports downloadable strategies.
8. **Trend Forecasting**: Tracks topic velocity over time to flag emerging breakout struggles before the market is saturated.

---

## ⚙️ System Architecture & Data Flow

Below is the end-to-end data pipeline showing how raw metrics are transformed into interactive insights:

```
[1. DATA EXTRACTION] (scripts/youtube_fetch.py)
   │ 
   ▼ (Retrieves views, likes, comments, and metadata via YouTube API)
[2. RAW INGESTION] (data/youtube_data.csv)
   │
   ├─► [3. MODEL TRAINING ENGINE] (scripts/train_model.py)
   │      │
   │      ▼ (Random Forest Regressor / Gradient Boosting)
   │   [SAVED ML MODEL] (models/viral_prediction_model.pkl)
   │
   ├─► [4. NLP & RESONANCE ENGINE] (scripts/sentiment_analysis.py & fetch_comments.py)
   │      │
   │      ▼ (VADER Sentiment & Rule-Based Relatability Classification)
   │   [PROCESSED DATASETS] (data/sentiment_results.csv, comments_analyzed.csv)
   │
   └─► [5. HYPOTHESIS & STATISTICS] (scripts/ab_testing.py & recommender.py)
          │
          ▼ (T-Tests, Velocity calculations, Heatmaps)
       [STRATEGIC VERDICTS] (data/recommendations.json, trend_forecast.csv)
          │
          ▼
    [6. STREAMLIT INTERACTIVE PORTAL] (dashboard/app.py)
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- Python 3.10 or higher
- Git

### 2. Clone the Repository
```bash
git clone <your-repository-url>
cd SMA
```

### 3. Create & Activate a Virtual Environment
**On Windows:**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables
Copy the example environment file and add your YouTube API Key:
```bash
copy .env.example .env   # On Windows
cp .env.example .env     # On macOS/Linux
```
Open `.env` and enter your API key:
```env
YOUTUBE_API_KEY=your_actual_youtube_api_key
```

---

## 📈 Running the Pipelines

The project contains backend pipelines under the `scripts/` directory to scrape data, run sentiment engines, and train the predictive ML models.

> [!TIP]
> On Windows PowerShell, if you encounter encoding errors due to emojis or special characters in the CLI output, run `$env:PYTHONIOENCODING="utf-8"` before launching the script.

### Data Ingestion Pipeline
Ingests creator profiles (e.g., Ali Abdaal, GaryVee, Alex Hormozi) and saves metadata to `data/youtube_data.csv`:
```bash
python scripts/youtube_fetch.py
```

### Sentiment & Relatability Engine
Performs VADER Sentiment scoring and Topic/Struggle detection:
```bash
python scripts/sentiment_analysis.py
```

### Live Comments Scraper
Fetches and scores live comment resonance for top-performing videos (requires configured API key):
```bash
python scripts/fetch_comments.py
```

### Machine Learning Model Training
Trains and saves the Random Forest model package to `models/viral_prediction_model.pkl`:
```bash
python scripts/train_model.py
```

---

## 🖥️ Running the Dashboard

Start the local Streamlit development server:
```bash
streamlit run dashboard/app.py
```
This will automatically open the interactive executive portal in your default web browser (typically at `http://localhost:8501`).

---

## 📂 Project Structure

```
SMA/
│
├── .env.example            # Environment variables template
├── .gitignore              # Git ignore rules for virtual environments/IDE caches
├── requirements.txt        # Primary python project dependencies
├── README.md               # Project documentation
│
├── dashboard/              # Streamlit Web Application
│   ├── app.py              # Main dashboard portal entrypoint
│   ├── styles.py           # Custom CSS styling themes
│   └── pages/              # Sidebar pages for modules 1-8
│
├── data/                   # Raw and processed datasets (CSV/JSON)
│   ├── youtube_data.csv    # Scraped video metrics
│   ├── sentiment_results.csv
│   └── comments_analyzed.csv
│
├── models/                 # Serialized Machine Learning models
│   └── viral_prediction_model.pkl
│
└── scripts/                # Python processing & model pipelines
    ├── youtube_fetch.py
    ├── fetch_comments.py
    ├── sentiment_analysis.py
    └── train_model.py
```
