# Fake News Detection Using NLP and Machine Learning

A university Natural Language Processing (NLP) and Machine Learning project for binary classification of fake and real news articles using the **ISOT Fake News Dataset**, **TF-IDF (unigram + bigram)** feature extraction, and classical machine learning models (**Multinomial Naive Bayes** and **Logistic Regression**).

---

## Final Project Deliverables (Turkish Academic Report & Presentation)

- **Final Academic Report (Markdown):** [reports/final/Fake_News_Detection_Final_Report.md](reports/final/Fake_News_Detection_Final_Report.md)
- **Final Academic Report (Word / DOCX):** [reports/final/Fake_News_Detection_Final_Report.docx](reports/final/Fake_News_Detection_Final_Report.docx)
- **Final Presentation (PowerPoint / PPTX, 16:9):** [presentations/final/Fake_News_Detection_Final_Presentation.pptx](presentations/final/Fake_News_Detection_Final_Presentation.pptx)
- **Final Turkish Figures:** [reports/final/figures/](reports/final/figures/)

---

## 1. Objectives

1. Prepare a clean, deduplicated, and balanced **10,000-article** benchmark subset (`5,000 Fake` + `5,000 Real`) from the official University of Victoria ISOT Fake News Dataset using a reproducible single-command pipeline (`random_seed = 42`).
2. Extract **TF-IDF (unigram + bigram)** text representations from combined article `title` and `text`, fitting the vectorizer strictly on the **80% stratified training set** to prevent data leakage.
3. Train, evaluate, and compare **Multinomial Naive Bayes** and **Logistic Regression** on the held-out **20% stratified test set** using **Accuracy**, **Precision**, **Recall**, **F1-score**, and **Confusion Matrices**.
4. Document the complete experimental workflow, empirical findings, and scientific limitations (distinguishing corpus-based text classification from real-time fact-checking) in a formal academic report and presentation.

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

> **Note on Data & Binary Storage:** Per repository policy, raw/processed dataset CSVs (`data/raw/`, `data/processed/`) and trained `.joblib` model binaries (`models/`) remain local via `.gitignore` and can be reproduced deterministically from the scripts in `src/`.

---

## 3. Methods and Experimental Results Summary

- **Preprocessing:** Lightweight, deterministic text cleaning (HTML tag removal, URL removal, lowercasing, control-character removal, whitespace normalization) plus empty-record and exact-duplicate removal.
- **Stratified Split:** 80% training (`8,000` records: `4,000` Fake / `4,000` Real) and 20% test (`2,000` records: `1,000` Fake / `1,000` Real) with `random_state = 42`.
- **Feature Extraction:** `TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=100000, sublinear_tf=True)` fit **exclusively on training text** (`100,000` extracted features: `20,096` unigrams + `79,904` bigrams).
- **Held-Out Test Set Performance (`n = 2,000`, Positive Class: `Fake = 1`, Confusion Matrix Order: `[Real, Fake]`):**

| Model | Accuracy | Precision (`Fake=1`) | Recall (`Fake=1`) | F1-Score (`Fake=1`) | Confusion Matrix `[[TN, FP], [FN, TP]]` | Train Time | Predict Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | `0.9610` | `0.9564` | `0.9660` | `0.9612` | `[[956, 44], [34, 966]]` | `0.013934 s` | `0.006700 s` |
| **Logistic Regression** | **`0.9800`** | **`0.9810`** | **`0.9790`** | **`0.9800`** | **`[[981, 19], [21, 979]]`** | `0.380967 s` | **`0.002689 s`** |

---

## 4. Project Structure

```text
Fake News Detection/
├── data/
│   ├── raw/                  # Local only: Fake.csv, True.csv (gitignored)
│   └── processed/            # Local only: balanced_dataset_10000.csv (gitignored)
├── models/                   # Local only: tfidf_vectorizer, naive_bayes, logistic_regression (.joblib, gitignored)
├── presentations/
│   └── final/
│       └── Fake_News_Detection_Final_Presentation.pptx
├── results/                  # Tracked figures and evaluation summaries
│   ├── phase_01_dataset_distribution.png
│   └── phase_02/
│       ├── confusion_matrix_logistic_regression.png
│       ├── confusion_matrix_naive_bayes.png
│       ├── model_comparison.csv
│       ├── model_comparison.json
│       └── model_comparison.png
├── reports/
│   ├── phase_01/
│   │   ├── phase_01_report.md
│   │   └── phase_01_summary.json
│   ├── phase_02/
│   │   ├── phase_02_report.md
│   │   └── phase_02_summary.json
│   ├── phase_03/
│   └── final/
│       ├── Fake_News_Detection_Final_Report.docx
│       ├── Fake_News_Detection_Final_Report.md
│       └── figures/
│           ├── sekil_01_veri_hazirlama_dagilimi.png
│           ├── sekil_02_proje_is_akisi.png
│           ├── sekil_03_model_performans_karsilastirmasi.png
│           └── sekil_04_karmasiklik_matrisleri.png
├── src/
│   ├── prepare_data.py       # Phase 01: dataset download, cleaning & balanced sampling
│   ├── train.py              # Phase 02: stratified split, leakage-free TF-IDF & model training
│   └── evaluate.py           # Phase 02: held-out test evaluation, metrics & visual charts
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

### 3. Reproduce Phase 01 (Dataset Preparation)
```powershell
.\.venv\Scripts\python.exe src\prepare_data.py
```

### 4. Reproduce Phase 02 (TF-IDF Extraction, Training & Evaluation)
```powershell
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\evaluate.py
```

---

## 6. Project Phases and Deliverable Links

| Phase | Description | Status | Reports, Summaries & Deliverables |
| :--- | :--- | :---: | :--- |
| **Phase 01** | Project Setup and Dataset Preparation | **Completed** | [Markdown Report](reports/phase_01/phase_01_report.md) · [JSON Summary](reports/phase_01/phase_01_summary.json) · [Distribution Chart](results/phase_01_dataset_distribution.png) |
| **Phase 02** | NLP Feature Extraction and Model Training | **Completed** | [Markdown Report](reports/phase_02/phase_02_report.md) · [JSON Summary](reports/phase_02/phase_02_summary.json) · [Comparison CSV](results/phase_02/model_comparison.csv) · [Comparison JSON](results/phase_02/model_comparison.json) · [Comparison Chart](results/phase_02/model_comparison.png) · [NB Confusion Matrix](results/phase_02/confusion_matrix_naive_bayes.png) · [LR Confusion Matrix](results/phase_02/confusion_matrix_logistic_regression.png) |
| **Final** | Turkish Academic Report & Presentation | **Completed** | [Final Markdown Report](reports/final/Fake_News_Detection_Final_Report.md) · [Final Word Report (.docx)](reports/final/Fake_News_Detection_Final_Report.docx) · [Final Presentation (.pptx)](presentations/final/Fake_News_Detection_Final_Presentation.pptx) |
