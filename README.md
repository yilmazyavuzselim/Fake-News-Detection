# Fake News Detection Using NLP and Machine Learning

A university Natural Language Processing (NLP) and Machine Learning project focused on binary classification of fake and real news articles using the **ISOT Fake News Dataset**, **TF-IDF (unigram + bigram)** text representations, and classical machine learning classifiers (**Multinomial Naive Bayes** and **Logistic Regression**).

---

## Project Overview

- **Task:** Binary classification of news articles (`Fake = 1`, `Real = 0`)
- **Dataset:** ISOT Fake News Dataset (`Fake.csv` and `True.csv`)
- **Working Subset:** Balanced 10,000-article dataset (5,000 Fake + 5,000 Real, `random_seed = 42`)
- **Primary Input:** Article `title` + `text`
- **Feature Extraction:** TF-IDF Vectorizer (unigrams and bigrams, fit strictly on the 80% stratified training split)
- **Models Compared:** Multinomial Naive Bayes and Logistic Regression
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score, and Confusion Matrix

---

## Project Status

- **Phase 01 (In Progress):** Project Setup and Dataset Preparation
- **Phase 02 (Planned):** Feature Extraction and Baseline Model Training
- **Phase 03 (Planned):** Model Comparison, Error Analysis, and Evaluation Charts
- **Final Phase (Planned):** Final Summary and Academic Reporting
