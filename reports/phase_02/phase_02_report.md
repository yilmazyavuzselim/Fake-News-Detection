# Phase 02 Report: NLP Feature Extraction and Model Training

## 1. Experimental Setup

- **Project:** Fake News Detection Using NLP and Machine Learning
- **Local Workspace:** `C:\Users\yilma\Desktop\Fake News Detection`
- **GitHub Repository:** https://github.com/yilmazyavuzselim/Fake-News-Detection (`main` branch)
- **Runtime Environment:** Python `3.12.16`, `scikit-learn==1.10.0`, `pandas==3.1.2`, `numpy==2.5.5`, `matplotlib==3.11.2`, `seaborn==0.13.2`
- **Scripts Implemented:**
  - `src/train.py` — Input verification, stratified train/test splitting, leakage-free TF-IDF fitting on training text, model training, and artifact/metadata persistence.
  - `src/evaluate.py` — Independent loading of trained artifacts and saved split indices, test-only TF-IDF transformation, metric calculation, and chart/summary generation.
- **Classification Convention:** Binary classification with **Positive Class = `Fake` (`label = 1`)** and **Negative Class = `Real` (`label = 0`)**.

No Phase 01 dataset files or reports were regenerated or modified during Phase 02.

---

## 2. Dataset Verification

Before splitting or feature extraction, `src/train.py` (and independently `src/evaluate.py`) verified `data/processed/balanced_dataset_10000.csv` against all mandatory integrity checks:

| Verification Check | Expected | Observed | Status |
| :--- | :--- | :--- | :---: |
| File exists (`data/processed/balanced_dataset_10000.csv`) | Present | Present | **PASS** |
| SHA-256 checksum matches Phase 01 output | `fff81c34...c2f25139` | `fff81c34ec7b6daf9950bade2fb0fd8a69484e30f2e8ac13ec6fe27ec2f25139` | **PASS** |
| Total record count | `10,000` | `10,000` | **PASS** |
| Fake records (`label = 1`) | `5,000` | `5,000` | **PASS** |
| Real records (`label = 0`) | `5,000` | `5,000` | **PASS** |
| Missing (`NaN`) or empty `combined_text` values | `0` | `0` (`0` null, `0` empty/whitespace) | **PASS** |
| Unexpected label values | None (`{0, 1}` only) | `[]` (`{0, 1}` only) | **PASS** |

---

## 3. Train/Test Split

The verified 10,000-record dataset was split using `sklearn.model_selection.train_test_split` with `combined_text` as input and `label` as target:

- **Training Split (80%):** `8,000` records — `4,000` Fake (`label = 1`) and `4,000` Real (`label = 0`)
- **Test Split (20%):** `2,000` records — `1,000` Fake (`label = 1`) and `1,000` Real (`label = 0`)
- **Stratification:** Enabled (`stratify=labels`)
- **Random State:** `42`
- **Reproducibility & Disjointness:** Exact integer row indices (`train_indices` and `test_indices`) and their SHA-256 digests (`train_indices_sha256 = e52fc1e8f9d326bbb40d6cd7c593356fe105bc20c3f946dc91629a583ff83110`, `test_indices_sha256 = 054e302a6b08f19e0cdb59c07b3d05dea6348cf3fb6c2f149a2f42a675a57021`) were saved locally to `models/training_metadata.json`. Both `src/train.py` and `src/evaluate.py` assert that the two index sets are strictly disjoint and partition all `10,000` rows, guaranteeing that both models are trained and evaluated on the exact same records.

---

## 4. TF-IDF Configuration

Text features were extracted using `sklearn.feature_extraction.text.TfidfVectorizer` with simple default word tokenization and the exact specified parameters:

- `ngram_range = (1, 2)` (unigrams and bigrams)
- `lowercase = True`
- `max_features = 100000`
- `sublinear_tf = True` (`1 + log(tf)` term-frequency scaling)

### Extracted Feature Matrix Statistics

- **Actual Extracted Feature Count:** `100,000` (`20,096` unigrams + `79,904` bigrams)
- **Training TF-IDF Matrix:** `(8000, 100000)` sparse CSR matrix with `3,391,746` non-zero entries (`0.4240%` density)
- **Test TF-IDF Matrix:** `(2000, 100000)` sparse CSR matrix with `853,036` non-zero entries (`0.4265%` density)
- **TF-IDF Fit + Transform Time (Train):** `5.831817 s`
- **TF-IDF Transform Time (Test):** `0.878380 s`
- **Local Artifact:** `models/tfidf_vectorizer.joblib` (gitignored)

---

## 5. Data Leakage Prevention

Strict methodological safeguards were enforced across `src/train.py` and `src/evaluate.py`:

1. **Split Before Vectorization:** Raw `combined_text` was partitioned into `8,000` training records and `2,000` test records *before* creating or fitting `TfidfVectorizer`.
2. **Test Set Untouched in `src/train.py`:** `src/train.py` extracts only `X_train_text = df.iloc[train_indices]["combined_text"]` and fits the vectorizer exclusively via `vectorizer.fit_transform(X_train_text)`. The 2,000 test texts are never accessed during training.
3. **Cryptographic Vocabulary Verification:** Immediately after fitting on training data, `src/train.py` computes a SHA-256 checksum over the sorted `(term, index)` vocabulary (`502c7800c231978b62fbdb6d25a3536d0c4abea7054757cb145bc4906f20ffa8`). During evaluation, `src/evaluate.py` reloads `models/tfidf_vectorizer.joblib`, verifies that its vocabulary checksum is identical, and calls only `vectorizer.transform(X_test_text)`.
4. **Shared Feature Space & Zero Test-Set Tuning:** Both models were trained on the exact same `X_train_tfidf` matrix and evaluated once on the exact same `X_test_tfidf` matrix without using the test set for hyperparameter selection or feature filtering.

---

## 6. Model Configurations

| Model | Scikit-learn Estimator | Configuration | Local Artifact (Gitignored) |
| :--- | :--- | :--- | :--- |
| **Model 1: Multinomial Naive Bayes** | `sklearn.naive_bayes.MultinomialNB` | Default (`alpha=1.0`, `fit_prior=True`, `class_prior=None`) | `models/naive_bayes.joblib` |
| **Model 2: Logistic Regression** | `sklearn.linear_model.LogisticRegression` | `max_iter=1000`, `random_state=42`, `solver="liblinear"` (L2 penalty, `C=1.0`; converged in `5` iterations) | `models/logistic_regression.joblib` |

---

## 7. Actual Performance Metrics and Timing

All primary classification metrics below are computed on the untouched **2,000-article test set** (`1,000` Fake, `1,000` Real) with **`Fake (label = 1)` as the positive class**:

| Model | Train Samples | Test Samples | Features | Accuracy | Precision (`Fake=1`) | Recall (`Fake=1`) | F1-Score (`Fake=1`) | Train Time (s) | Predict Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | 8,000 | 2,000 | 100,000 | `0.9610` | `0.9564` (`0.956436`) | `0.9660` | `0.9612` (`0.961194`) | `0.013934` | `0.006700` |
| **Logistic Regression** | 8,000 | 2,000 | 100,000 | **`0.9800`** | **`0.9810`** (`0.980962`) | **`0.9790`** | **`0.9800`** (`0.979980`) | `0.380967` | **`0.002689`** |
| **Difference (`LR - MNB`)** | 0 | 0 | 0 | `+0.0190` | `+0.0245` (`+0.024526`) | `+0.0130` | `+0.0188` (`+0.018786`) | `+0.367033` | `-0.004011` |

*(Supplemental `Real (label = 0)` class metrics: Multinomial Naive Bayes achieved `Precision = 0.9657`, `Recall = 0.9560`, `F1 = 0.9608`; Logistic Regression achieved `Precision = 0.9790`, `Recall = 0.9810`, `F1 = 0.9800`.)*

![Phase 02 Model Comparison](../../results/phase_02/model_comparison.png)

### Training and Prediction Timing Analysis

- **Training Speed:** Both models train in well under half a second on the `(8000, 100000)` sparse TF-IDF matrix. `MultinomialNB` requires a single closed-form pass over feature counts (`0.0139 s`), making it roughly `27.3x` faster to fit than `LogisticRegression` (`0.3810 s`, which converged cleanly in `5` `liblinear` coordinate-descent iterations). End-to-end training runtime is dominated by TF-IDF vectorization (`5.8318 s`) rather than classifier fitting.
- **Inference Speed:** Both models classify all `2,000` test articles in a few milliseconds once vectorized (`0.0067 s` for Naive Bayes vs. `0.0027 s` for Logistic Regression, plus `0.8784 s` for sparse TF-IDF transformation).

---

## 8. Confusion Matrix Interpretation

Rows represent actual labels `[Real (0), Fake (1)]` and columns represent predicted labels `[Real (0), Fake (1)]`:

| Model | True Negatives (`Real -> Real`) | False Positives (`Real -> Fake`) | False Negatives (`Fake -> Real`) | True Positives (`Fake -> Fake`) | Total Errors (out of 2,000) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | 956 (47.80%) | 44 (2.20%) | 34 (1.70%) | 966 (48.30%) | **78** (3.90%) |
| **Logistic Regression** | **981** (49.05%) | **19** (0.95%) | **21** (1.05%) | **979** (48.95%) | **40** (2.00%) |

### Confusion Matrix Figures

![Confusion Matrix — Multinomial Naive Bayes](../../results/phase_02/confusion_matrix_naive_bayes.png)

![Confusion Matrix — Logistic Regression](../../results/phase_02/confusion_matrix_logistic_regression.png)

### Key Error Patterns

1. **Multinomial Naive Bayes (`78` total errors):** Correctly identifies `966 / 1,000` Fake articles (`FN = 34`) and `956 / 1,000` Real articles (`FP = 44`). Its error distribution skews slightly toward **False Positives** (`44` legitimate news articles flagged as Fake vs. `34` missed Fake articles), explaining why its Fake Recall (`0.9660`) exceeds its Fake Precision (`0.9564`).
2. **Logistic Regression (`40` total errors):** Correctly identifies `979 / 1,000` Fake articles (`FN = 21`) and `981 / 1,000` Real articles (`FP = 19`). Its errors are balanced symmetrically across both classes (`19` FP vs. `21` FN), cutting False Positives by **56.8%** (`44 -> 19`) and False Negatives by **38.2%** (`34 -> 21`) relative to Naive Bayes.

---

## 9. Initial Comparison of the Two Models

- **Predictive Performance:** **Logistic Regression** outperforms **Multinomial Naive Bayes** on every evaluation metric (`98.00%` vs. `96.10%` Accuracy; `0.9800` vs. `0.9612` Fake F1-score), cutting overall misclassifications nearly in half (`40` vs. `78` errors). Because unigram + bigram TF-IDF features (`79,904` bigrams alongside `20,096` unigrams) contain strong lexical overlap (e.g., a bigram and its constituent unigrams co-occurring in the same document), Naive Bayes' conditional independence assumption double-counts correlated n-grams, whereas L2-regularized Logistic Regression jointly optimizes discriminative feature weights across correlated unigrams and bigrams.
- **Computational Efficiency:** **Multinomial Naive Bayes** offers near-instantaneous single-pass training (`0.0139 s`), making it a strong, ultra-fast probabilistic baseline (`96.10%` Accuracy), while **Logistic Regression** achieves substantially higher precision and recall at a negligible training cost (`0.3810 s`).

---

## 10. Limitations and Technical Observations

1. **ISOT Editorial Style Cues:** In the ISOT corpus, `True.csv` articles originate primarily from Reuters wire reports (frequently carrying formal datelines such as `"washington (reuters) -"` and wire-service phrasing), whereas `Fake.csv` aggregates opinionated political blogs and social-media style sources. High test performance (`96%–98%`) therefore reflects stylistic and source cues within the ISOT distribution in addition to topical veracity, and may not generalize unchanged to cross-domain news sources without domain adaptation.
2. **Scikit-learn `1.10.0` `liblinear` Deprecation Notice:** Under `scikit-learn==1.10.0`, `LogisticRegression(solver="liblinear", max_iter=1000, random_state=42)` executes accurately and converges in `5` iterations, while emitting a `FutureWarning` noting that `solver="liblinear"` is deprecated in `1.10` and scheduled for removal in `1.12`. Keeping `requirements.txt` pinned to `scikit-learn==1.10.0` ensures full reproducibility for this project.
3. **Git Exclusion Check for `results/` CSVs:** Phase 01's `.gitignore` initially used a global `*.csv` rule to prevent dataset uploads. In Phase 02, `!results/**/*.csv` was added so lightweight metric tables (`results/phase_02/model_comparison.csv`, `375` bytes) are tracked on GitHub while all raw/processed dataset CSVs (`data/raw/*.csv`, `data/processed/*.csv`) and `.joblib` model binaries (`models/*.joblib`) remain strictly excluded.
