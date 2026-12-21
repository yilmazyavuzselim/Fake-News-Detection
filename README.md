# Fake News Detection Using NLP and Machine Learning

A university Natural Language Processing (NLP) and Machine Learning project for binary classification of fake and real news articles using the **ISOT Fake News Dataset**, **TF-IDF (unigram + bigram)** feature extraction, and classical machine learning models (**Multinomial Naive Bayes** and **Logistic Regression**).

---

## 1. Objectives

1. Prepare a clean, deduplicated, and balanced **10,000-article** benchmark subset (`5,000 Fake` + `5,000 Real`) from the official University of Victoria ISOT Fake News Dataset using a reproducible single-command pipeline (`random_seed = 42`).
2. Extract **TF-IDF (unigram + bigram)** text representations from combined article `title` and `text`, fitting the vectorizer strictly on the **80% stratified training set** to prevent data leakage.
3. Train, evaluate, and compare **Multinomial Naive Bayes** and **Logistic Regression** on the held-out **20% stratified test set** using **Accuracy**, **Precision**, **Recall**, **F1-score**, and **Confusion Matrices**.
4. Maintain transparent, phase-by-phase documentation, structured JSON summaries, and evaluation figures on GitHub for external review.

---

## 2. Dataset Information

- **Source:** Official **ISOT Fake News Dataset** — Information Security and Object Technology (ISOT) Research Lab, University of Victoria ([Dataset Portal](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/))
- **Original Files:**
  - `Fake.csv` — `23,481` rows (`Fake = 1`)
  - `True.csv` — `21,417` rows (`Real = 0`)
  - **Original Total:** `44,898` rows (`title`, `text`, `subject`, `date`)
- **Cleaned & Deduplicated Unique Pool:** `38,584` articles (`17,395` Fake + `21,189` Real) after removing `631` whitespace-only rows, `5,628` raw exact duplicates, `53` URL/HTML-only rows, and `2` post-cleaning duplicates.
- **Working Balanced Subset (`data/processed/balanced_dataset_10000.csv`):**
  - `5,000` Fake articles (`label = 1`)
  - `5,000` Real articles (`label = 0`)
  - `10,000` articles total (`random_seed = 42`)
  - **Primary Input:** Combined cleaned `title` + `text` (`combined_text`)

> **Note on Data Storage:** Per repository policy, raw and processed CSV files remain local (`data/raw/` and `data/processed/` are excluded via `.gitignore`) and can be regenerated with a single command.

---

## 3. Methods

- **Preprocessing:** Lightweight, deterministic text cleaning (HTML tag removal, URL removal, lowercasing, control-character removal, whitespace normalization) plus empty-record and exact-duplicate removal. No stemming, lemmatization, or deep-learning/transformer components are used.
- **Data Split:** 80% training (`8,000` records) / 20% testing (`2,000` records), stratified by class label with `random_seed = 42`.
- **Feature Extraction:** `TfidfVectorizer` with unigrams + bigrams (`ngram_range=(1, 2)`), fit exclusively on training data.
- **Planned Classifiers:**
  1. **Multinomial Naive Bayes**
  2. **Logistic Regression**
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

---

## 4. Project Structure

```text
Fake News Detection/
├── data/
│   ├── raw/                  # Local only: Fake.csv, True.csv (gitignored)
│   └── processed/            # Local only: balanced_dataset_10000.csv (gitignored)
├── models/                   # Local only: saved model/vectorizer binaries (gitignored)
├── results/                  # Tracked figures and evaluation charts
│   └── phase_01_dataset_distribution.png
├── reports/
│   ├── phase_01/
│   │   ├── phase_01_report.md
│   │   └── phase_01_summary.json
│   ├── phase_02/
│   ├── phase_03/
│   └── final/
├── src/
│   └── prepare_data.py       # Reproducible Phase 01 dataset download & preparation
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 5. Setup and Reproduction Instructions

### Prerequisites
- Python 3.11+ (tested with Python `3.12.16`)
- Git

### 1. Clone the Repository
```powershell
git clone https://github.com/yilmazyavuzselim/Fake-News-Detection.git
cd "Fake-News-Detection"
```

### 2. Create a Virtual Environment and Install Dependencies
```powershell
# Using standard Python venv:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Or using uv:
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 3. Reproduce Phase 01 Dataset Preparation
```powershell
.\.venv\Scripts\python.exe src\prepare_data.py
```
If `data/raw/Fake.csv` and `data/raw/True.csv` are not already present locally, `src/prepare_data.py` automatically downloads and extracts the official University of Victoria ISOT dataset archive, performs cleaning and deduplication, generates `data/processed/balanced_dataset_10000.csv` (`5,000` Fake + `5,000` Real), updates `reports/phase_01/phase_01_summary.json` and `results/phase_01_dataset_distribution.png`, and verifies all output invariants.

---

## 6. Project Phases and Report Links

| Phase | Description | Status | Reports & Summaries |
| :--- | :--- | :---: | :--- |
| **Phase 01** | Project Setup and Dataset Preparation | **Completed** | [Markdown Report](reports/phase_01/phase_01_report.md) · [JSON Summary](reports/phase_01/phase_01_summary.json) · [Distribution Chart](results/phase_01_dataset_distribution.png) |
| **Phase 02** | TF-IDF Feature Extraction & Model Training | Planned | *Pending Phase 01 review* |
| **Phase 03** | Model Comparison, Evaluation & Visual Analysis | Planned | *Pending* |
| **Final** | Final Project Consolidation & Academic Report | Planned | *Pending* |
