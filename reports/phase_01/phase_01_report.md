# Phase 01 Report: Project Setup and Dataset Preparation

## 1. Project Setup

- **Project Title:** Fake News Detection Using NLP and Machine Learning
- **Local Workspace:** `C:\Users\yilma\Desktop\Fake News Detection` (verified direct Windows Desktop path; no OneDrive path used)
- **GitHub Repository URL:** https://github.com/yilmazyavuzselim/Fake-News-Detection
- **Repository Visibility & Default Branch:** `PUBLIC`, `main`
- **Python Environment:** Python `3.12.16` (local `.venv`, excluded from Git via `.gitignore`)
- **Core Dependencies (`requirements.txt`):** `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.10.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`

The project directory structure was initialized according to the project specification, separating raw and processed datasets (`data/raw/`, `data/processed/`), source code (`src/`), model artifacts (`models/`), evaluation charts (`results/`), and phase-by-phase documentation (`reports/phase_01/` through `reports/final/`). Raw CSVs, processed CSVs, virtual environments, caches, credentials, and model binaries are excluded via `.gitignore` so that only source code, reports, JSON experiment summaries, and lightweight charts are tracked on GitHub.

---

## 2. Dataset Source and Original Dataset Size

- **Dataset:** Official **ISOT Fake News Dataset** (Information Security and Object Technology Research Lab, University of Victoria)
- **Official Dataset Page:** https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
- **Official Archive URL:** https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip

Both original files share an identical 4-column schema: `title`, `text`, `subject`, and `date`.

| Raw File | Assigned Label | Original Rows | File Size (Bytes) | SHA-256 Checksum |
| :--- | :--- | ---: | ---: | :--- |
| `data/raw/Fake.csv` | `1` (`Fake`) | 23,481 | 62,789,876 | `bebf8bcfe95678bf2c732bf413a2ce5f621af0102c82bf08083b2e5d3c693d0c` |
| `data/raw/True.csv` | `0` (`Real`) | 21,417 | 53,582,940 | `ba0844414a65dc6ae7402b8eee5306da24b6b56488d6767135af466c7dcb2775` |
| **Total** | — | **44,898** | **116,372,816** | — |

**Original Subject Breakdown:**
- `Fake.csv`: `News` (9,050), `politics` (6,841), `left-news` (4,459), `Government News` (1,570), `US_News` (783), `Middle-east` (778)
- `True.csv`: `politicsNews` (11,272), `worldnews` (10,145)

---

## 3. Cleaning Operations and Removed Records

In keeping with the project scope, preprocessing in `src/prepare_data.py` was intentionally kept simple, deterministic, and free of stemming, lemmatization, or complex NLP transformations:

1. **Raw Empty / Whitespace Filtering:** Removed records where `title` or `text` was null, empty, or contained only whitespace characters (`630` whitespace-only `text` rows in `Fake.csv` and `1` whitespace-only `text` row in `True.csv`).
2. **Raw Exact Duplicate Removal:** Removed exact duplicate articles within each class based on stripped `(title, text)` pairs and identical stripped `text` bodies (`5,402` duplicates in `Fake.csv`, largely caused by cross-posting across subject tags, and `226` duplicates in `True.csv`).
3. **Basic Text Cleaning:**
   - Removed HTML tags (`<[^>]+>`)
   - Removed raw URLs (`http://`, `https://`, `www.`)
   - Converted text to lowercase
   - Removed ASCII control characters and collapsed consecutive whitespace into a single space
4. **Post-Cleaning Empty Record Filtering:** Removed `53` records in `Fake.csv` whose `title` or `text` consisted solely of raw URLs (e.g., standalone YouTube or external links with no article prose) and therefore became empty after URL removal.
5. **Post-Cleaning Exact Duplicate & Cross-Class Check:** Removed `2` additional records (`1` Fake, `1` Real) that became exact duplicates after lowercasing/URL normalization, and verified `0` cross-class exact text overlaps between `Fake` and `Real`.

### Step-by-Step Removal Summary

| Stage / Metric | Fake (`label = 1`) | Real (`label = 0`) | Total |
| :--- | ---: | ---: | ---: |
| **Original Raw Records** | **23,481** | **21,417** | **44,898** |
| Raw `NaN` values (`title`, `text`, `subject`, `date`) | 0 | 0 | 0 |
| Removed: Raw empty / whitespace-only (`title` or `text`) | -630 | -1 | -631 |
| Removed: Raw exact `(title, text)` duplicates | -5,390 | -221 | -5,611 |
| Removed: Raw exact `text` body duplicates (distinct title) | -12 | -5 | -17 |
| Removed: Post-cleaning empty records (URL/HTML-only) | -53 | 0 | -53 |
| Removed: Post-cleaning exact duplicates | -1 | -1 | -2 |
| Removed: Cross-class exact `text` overlap | 0 | 0 | 0 |
| **Total Removed Records** | **-6,086** | **-228** | **-6,314** |
| **Remaining Clean, Unique Pool** | **17,395** | **21,189** | **38,584** |
| **Sampled Balanced Subset (`random_seed = 42`)** | **5,000** | **5,000** | **10,000** |

![Phase 01 Dataset Distribution](../../results/phase_01_dataset_distribution.png)

---

## 4. Final Balanced Dataset and Class Distribution

- **Local Output Path:** `data/processed/balanced_dataset_10000.csv` *(kept local per `.gitignore` policy)*
- **Random Seed:** `42` (used both for per-class random sampling without replacement and for final dataset shuffling)
- **Final Dataset Size:** `10,000` articles (`51,534,250` bytes)
- **SHA-256 Checksum:** `fff81c34ec7b6daf9950bade2fb0fd8a69484e30f2e8ac13ec6fe27ec2f25139`
- **Output Columns:** `title`, `text`, `combined_text` (`title + " " + text`), `subject`, `date`, `label`, `label_name`

| Class | Numeric Label | Article Count | Share | Mean Words (`combined_text`) | Median Words | Min Words | Max Words |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fake** | `1` | 5,000 | 50.0% | 439.42 | 391.0 | 11 | 5,753 |
| **Real** | `0` | 5,000 | 50.0% | 400.87 | 376.0 | 35 | 3,210 |
| **Total** | — | **10,000** | **100.0%** | — | — | — | — |

In **Phase 02**, this balanced 10,000-article dataset will be partitioned using an **80% train / 20% test stratified split** (`8,000` train / `2,000` test, `random_state = 42`), and the TF-IDF (unigram + bigram) vectorizer will be fit strictly on the training split to prevent data leakage.

---

## 5. Generated Files

### Tracked in GitHub Repository
- `.gitignore` — Excludes raw/processed CSVs, archives, virtual environments, caches, credentials, and model binaries
- `README.md` — Project overview, methodology, structure, setup instructions, and phase links
- `requirements.txt` — Pinned Python package versions
- `src/prepare_data.py` — Single-command reproducible download, cleaning, sampling, and verification pipeline
- `reports/phase_01/phase_01_report.md` — Detailed Phase 01 technical documentation
- `reports/phase_01/phase_01_summary.json` — Machine-readable factual execution metrics and verification flags
- `results/phase_01_dataset_distribution.png` — Visual comparison of raw, cleaned, and sampled class counts

### Stored Locally Only (Excluded from GitHub)
- `data/raw/Fake.csv` — Original raw Fake news records (23,481 rows)
- `data/raw/True.csv` — Original raw Real news records (21,417 rows)
- `data/processed/balanced_dataset_10000.csv` — Cleaned, deduplicated, balanced 10,000-record dataset

---

## 6. Verification Results

All automated assertions in `src/prepare_data.py` and independent file-hash reproducibility checks passed:

- `file_exists`: **PASS** (`data/processed/balanced_dataset_10000.csv` present on disk)
- `total_rows_equals_10000`: **PASS** (`10,000` rows)
- `fake_rows_equals_5000`: **PASS** (`5,000` rows with `label = 1`)
- `real_rows_equals_5000`: **PASS** (`5,000` rows with `label = 0`)
- `no_null_required_fields`: **PASS** (`0` null values across `title`, `text`, `combined_text`, `label`, `label_name`)
- `no_empty_titles`: **PASS** (`0` empty titles)
- `no_empty_texts`: **PASS** (`0` empty article bodies)
- `no_empty_combined_text`: **PASS** (`0` empty combined inputs)
- `no_duplicate_texts`: **PASS** (`0` duplicate cleaned article bodies)
- `no_duplicate_combined_text`: **PASS** (`0` duplicate `combined_text` records)
- **Deterministic Re-execution Check:** Running `python src/prepare_data.py` twice produced bit-for-bit identical output CSVs (`SHA-256: fff81c34ec7b6daf9950bade2fb0fd8a69484e30f2e8ac13ec6fe27ec2f25139`).

---

## 7. Problems Encountered and Resolutions

1. **Windows Store Python Alias on Default `PATH`:** Running `python` directly invoked the unconfigured Windows `App Execution Alias` stub. *Resolution:* Used the installed `uv` toolchain (`uv 0.13.13`) with locally installed `CPython 3.12.16` to provision a clean virtual environment (`.venv`) inside the project folder.
2. **Hidden Empty & URL-Only Articles in `Fake.csv`:** Although `pandas.isna()` reported `0` null values in `Fake.csv` and `True.csv`, inspection revealed `631` whitespace-only `text` rows (`630` Fake, `1` Real) plus `53` non-duplicate `Fake.csv` rows where `text` or `title` contained only raw URLs with no prose. *Resolution:* Added explicit pre-cleaning whitespace checks and post-cleaning emptiness checks in `src/prepare_data.py` so every sampled record is guaranteed to have non-empty cleaned `title` and `text`.
