# 📈 Stock Market Prediction using News Sentiment Analysis (NIFTY50)

A machine learning pipeline that combines NIFTY50 stock data with financial news sentiment scores to predict stock market movement using 8 classical ML models with XAI (Explainable AI) and Bayesian optimization.

---

## 📁 Project Structure

```
├── notebooks/
│   ├── NIFTY50_Preprocessed.ipynb
│   ├── NewsHeadlines_Preprocessed.ipynb
│   ├── News_SentiWordNet_Preprocessed.ipynb
│   ├── News_Flair_Preprocessed.ipynb
│   ├── News_TextBlob_Preprocessed.ipynb
│   ├── Datasets.ipynb
│   ├── xaibayesian_SVM.ipynb
│   ├── xaibayesian_XGBoost.ipynb
│   ├── xaibayesian_GradientBoost.ipynb
│   ├── xaibayesian_AdaBoost.ipynb
│   ├── xaibayesian_kNN.ipynb
│   ├── xaibayesian_RandomForest.ipynb
│   ├── xaibayesian_DecisionTree.ipynb
│   └── xaibayesian_NaiveBayes.ipynb
├── data/
│   ├── raw/
│   │   ├── Nifty50.csv
│   │   └── NewsHeadlines.csv
│   └── processed/
│       ├── Nifty50_Preprocessed.csv
│       ├── NewsHeadlines_Preprocessed.csv
│       ├── News_SentiWordNet_Preprocessed.csv
│       ├── News_Flair_Preprocessed.csv
│       ├── News_TextBlob_Preprocessed.csv
│       ├── SentiWordNet.csv
│       ├── Flair.csv
│       └── TextBlob.csv
└── README.md
```

---

## 🗃️ Data Collection

### 1. NIFTY50 Stock Data

**Source:** [Yahoo Finance](https://finance.yahoo.com)  
**Date Range:** 01-05-2014 to 30-06-2017  
**Frequency:** Daily

Steps to download:
1. Go to [Yahoo Finance](https://finance.yahoo.com) and search for `^NSEI` (NIFTY 50).
2. Click the **Historical Data** tab.
3. Set the time period: `01-05-2014` to `30-06-2017`.
4. Set frequency to **Daily**.
5. Click **Apply**, then **Download** to save as CSV.

---

### 2. Financial News Headlines

**Source:** [Pulse Zerodha](https://pulse.zerodha.com) — a real-time financial news aggregator.

**Option A — Manual Collection:**
Browse the Pulse Zerodha homepage and copy headlines into a spreadsheet or CSV.

**Option B — Automated Web Scraping:**

```python
import requests
from bs4 import BeautifulSoup

# Fetch the Pulse Zerodha homepage
url = 'https://pulse.zerodha.com/'
response = requests.get(url)
soup = BeautifulSoup(response.text, 'html.parser')

# Extract all news headlines
headlines = soup.find_all('a', class_='link')

# Print or save the headlines
for headline in headlines:
    print(headline.text)
```

> ⚠️ Review Pulse Zerodha's terms and conditions before performing automated scraping.

Once collected, save headlines to a CSV file for preprocessing.

---

## ⚙️ Pipeline Overview

```
 RAW DATA
 ────────────────────────────────────────────
 Nifty50.csv              NewsHeadlines.csv
      |                          |
      v                          v
 NIFTY50_Preprocessed    NewsHeadlines_Preprocessed
      |                    /         |         \
      |                   v          v          v
      |     News_SentiWordNet  News_Flair  News_TextBlob
      |          _Preprocessed  _Preprocessed  _Preprocessed
      |                   \         |         /
      |                    v        v        v
      +-----------------> Datasets.ipynb
                           /        |        \
                          v         v         v
                     SentiWordNet  Flair   TextBlob
                          \         |         /
                           v        v        v
                         8 ML Model Notebooks
                        (xaibayesian_*.ipynb)
                                   |
                                   v
                            Final Results
```

---

## 🚀 Implementation Steps

### Step 1 — Preprocess NIFTY50 Data
- Upload `Nifty50.csv` to `NIFTY50_Preprocessed.ipynb` and run.
- **Output:** `Nifty50_Preprocessed.csv`

### Step 2 — Preprocess News Headlines
- Upload `NewsHeadlines.csv` to `NewsHeadlines_Preprocessed.ipynb` and run.
- **Output:** `NewsHeadlines_Preprocessed.csv`

### Step 3 — Generate Sentiment Scores
Upload `NewsHeadlines_Preprocessed.csv` to each of the three sentiment notebooks and run:

| Notebook | Output |
|----------|--------|
| `News_SentiWordNet_Preprocessed.ipynb` | `News_SentiWordNet_Preprocessed.csv` |
| `News_Flair_Preprocessed.ipynb` | `News_Flair_Preprocessed.csv` |
| `News_TextBlob_Preprocessed.ipynb` | `News_TextBlob_Preprocessed.csv` |

### Step 4 — Build Final Datasets
- Upload `Nifty50_Preprocessed.csv` + all three sentiment CSVs to `Datasets.ipynb` and run.
- **Output:** Three final datasets — `SentiWordNet.csv`, `Flair.csv`, `TextBlob.csv`

### Step 5 — Train & Evaluate ML Models
Use each of the three final datasets with each of the 8 model notebooks:

| Notebook | Model |
|----------|-------|
| `xaibayesian_SVM.ipynb` | Support Vector Machine |
| `xaibayesian_XGBoost.ipynb` | XGBoost |
| `xaibayesian_GradientBoost.ipynb` | Gradient Boosting |
| `xaibayesian_AdaBoost.ipynb` | AdaBoost |
| `xaibayesian_kNN.ipynb` | k-Nearest Neighbors |
| `xaibayesian_RandomForest.ipynb` | Random Forest |
| `xaibayesian_DecisionTree.ipynb` | Decision Tree |
| `xaibayesian_NaiveBayes.ipynb` | Naive Bayes |

Each notebook uses **Bayesian optimization** for hyperparameter tuning and **XAI** (Explainable AI) techniques for model interpretability.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Data Source:** Yahoo Finance, Pulse Zerodha
- **Sentiment Libraries:** SentiWordNet, Flair, TextBlob
- **ML Models:** scikit-learn, XGBoost
- **Explainability:** XAI (SHAP / LIME)
- **Hyperparameter Tuning:** Bayesian Optimization
- **Web Scraping:** BeautifulSoup, requests

---

## 📦 Dependencies

```bash
pip install requests beautifulsoup4 pandas numpy scikit-learn xgboost textblob flair nltk
```

For SentiWordNet:
```python
import nltk
nltk.download('sentiwordnet')
nltk.download('wordnet')
```