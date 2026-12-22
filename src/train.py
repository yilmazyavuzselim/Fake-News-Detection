"""Phase 02: Stratified train/test split, leakage-free TF-IDF extraction, and model training.

Trains Multinomial Naive Bayes and Logistic Regression on the verified 10,000-record
balanced ISOT dataset without modifying any Phase 01 outputs.

Usage:
    python src/train.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

EXPECTED_TOTAL_ROWS = 10_000
EXPECTED_CLASS_ROWS = 5_000
RANDOM_STATE = 42
TEST_SIZE = 0.20
TRAIN_SIZE = 0.80


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_vocabulary_sha256(vocabulary: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest of a fitted TfidfVectorizer vocabulary."""
    hasher = hashlib.sha256()
    for term in sorted(vocabulary.keys()):
        hasher.update(f"{term}\t{int(vocabulary[term])}\n".encode("utf-8"))
    return hasher.hexdigest()


def compute_indices_sha256(indices: list[int]) -> str:
    """Compute deterministic SHA-256 digest of an ordered integer index list."""
    payload = ",".join(str(i) for i in indices).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_input_dataset(dataset_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Perform mandatory Phase 02 checks on data/processed/balanced_dataset_10000.csv."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Mandatory input file does not exist: {dataset_path}. "
            "Stopping without regenerating or modifying Phase 01 outputs."
        )

    df = pd.read_csv(dataset_path)
    required_columns = {"combined_text", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_columns)}")

    total_rows = int(len(df))
    null_labels = int(df["label"].isna().sum())
    unique_labels = set(df["label"].dropna().unique().tolist())
    unexpected_labels = sorted(str(v) for v in unique_labels if v not in {0, 1})
    fake_count = int((df["label"] == 1).sum())
    real_count = int((df["label"] == 0).sum())

    null_combined = int(df["combined_text"].isna().sum())
    empty_combined = int(
        (df["combined_text"].fillna("").astype(str).str.strip() == "").sum()
    )

    checks = {
        "file_exists": True,
        "exact_10000_records": total_rows == EXPECTED_TOTAL_ROWS,
        "exact_5000_fake_label_1": fake_count == EXPECTED_CLASS_ROWS,
        "exact_5000_real_label_0": real_count == EXPECTED_CLASS_ROWS,
        "no_missing_or_empty_combined_text": (null_combined == 0 and empty_combined == 0),
        "no_unexpected_labels": (null_labels == 0 and len(unexpected_labels) == 0),
    }

    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        raise ValueError(
            f"Input dataset verification failed ({failed}): "
            f"rows={total_rows}, fake={fake_count}, real={real_count}, "
            f"null_combined={null_combined}, empty_combined={empty_combined}, "
            f"unexpected_labels={unexpected_labels}"
        )

    verification_info = {
        "dataset_path": str(dataset_path.as_posix()),
        "dataset_sha256": sha256_file(dataset_path),
        "total_records": total_rows,
        "fake_records_label_1": fake_count,
        "real_records_label_0": real_count,
        "null_combined_text_count": null_combined,
        "empty_combined_text_count": empty_combined,
        "unexpected_labels": unexpected_labels,
        "checks": checks,
    }
    return df, verification_info


def sanitize_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert estimator get_params() dictionary into JSON-safe values."""
    clean: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = value
        elif isinstance(value, tuple):
            clean[key] = list(value)
        else:
            clean[key] = str(value)
    return clean


def train_pipeline(project_root: Path) -> dict[str, Any]:
    """Execute verified stratified split, TF-IDF fitting on train only, and model training."""
    dataset_path = project_root / "data" / "processed" / "balanced_dataset_10000.csv"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("1. Verifying mandatory Phase 01 input dataset...")
    df, dataset_verification = verify_input_dataset(dataset_path)
    print(
        f"   Verified {dataset_verification['total_records']} records "
        f"(Fake={dataset_verification['fake_records_label_1']}, "
        f"Real={dataset_verification['real_records_label_0']})."
    )

    print("2. Performing 80/20 stratified train/test split (random_state=42)...")
    all_indices = np.arange(len(df), dtype=int)
    labels = df["label"].to_numpy(dtype=int)

    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        train_size=TRAIN_SIZE,
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    train_indices = [int(i) for i in train_idx]
    test_indices = [int(i) for i in test_idx]

    if not set(train_indices).isdisjoint(set(test_indices)):
        raise AssertionError("Train and test index sets overlap!")
    if len(train_indices) != 8_000 or len(test_indices) != 2_000:
        raise AssertionError(
            f"Unexpected split sizes: train={len(train_indices)}, test={len(test_indices)}"
        )

    # Extract training text and labels ONLY; test text is intentionally untouched here.
    X_train_text = df.iloc[train_indices]["combined_text"].tolist()
    y_train = labels[train_idx]
    y_test = labels[test_idx]

    train_fake = int((y_train == 1).sum())
    train_real = int((y_train == 0).sum())
    test_fake = int((y_test == 1).sum())
    test_real = int((y_test == 0).sum())
    print(
        f"   Train set: {len(train_indices)} (Fake={train_fake}, Real={train_real}) | "
        f"Test set: {len(test_indices)} (Fake={test_fake}, Real={test_real})"
    )

    print("3. Fitting TF-IDF vectorizer strictly on training text...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        max_features=100_000,
        sublinear_tf=True,
    )
    t0_tfidf = time.perf_counter()
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    tfidf_fit_transform_seconds = time.perf_counter() - t0_tfidf

    actual_feature_count = int(X_train_tfidf.shape[1])
    feature_names = vectorizer.get_feature_names_out()
    unigram_count = int(sum(1 for term in feature_names if " " not in term))
    bigram_count = int(actual_feature_count - unigram_count)
    vocab_sha256 = compute_vocabulary_sha256(vectorizer.vocabulary_)
    train_nnz = int(X_train_tfidf.nnz)
    train_density = float(train_nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]))

    vectorizer_path = models_dir / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vectorizer_path)
    print(
        f"   Extracted {actual_feature_count:,} TF-IDF features "
        f"({unigram_count:,} unigrams, {bigram_count:,} bigrams) "
        f"in {tfidf_fit_transform_seconds:.4f}s."
    )

    print("4. Training Model 1: Multinomial Naive Bayes...")
    nb_model = MultinomialNB()
    t0_nb = time.perf_counter()
    nb_model.fit(X_train_tfidf, y_train)
    nb_train_seconds = time.perf_counter() - t0_nb

    nb_path = models_dir / "naive_bayes.joblib"
    joblib.dump(nb_model, nb_path)
    print(f"   Saved MultinomialNB to {nb_path} (train time: {nb_train_seconds:.4f}s).")

    print("5. Training Model 2: Logistic Regression (solver='liblinear', max_iter=1000, random_state=42)...")
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        solver="liblinear",
    )
    t0_lr = time.perf_counter()
    lr_model.fit(X_train_tfidf, y_train)
    lr_train_seconds = time.perf_counter() - t0_lr
    lr_n_iter = [int(x) for x in np.ravel(lr_model.n_iter_)]

    lr_path = models_dir / "logistic_regression.joblib"
    joblib.dump(lr_model, lr_path)
    print(
        f"   Saved LogisticRegression to {lr_path} "
        f"(train time: {lr_train_seconds:.4f}s, iterations: {lr_n_iter})."
    )

    training_metadata: dict[str, Any] = {
        "phase": "phase_02",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sklearn_version": sklearn.__version__,
        "dataset_verification": dataset_verification,
        "split": {
            "train_ratio": TRAIN_SIZE,
            "test_ratio": TEST_SIZE,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "train_samples": len(train_indices),
            "test_samples": len(test_indices),
            "train_class_distribution": {"Fake_1": train_fake, "Real_0": train_real},
            "test_class_distribution": {"Fake_1": test_fake, "Real_0": test_real},
            "train_indices_sha256": compute_indices_sha256(train_indices),
            "test_indices_sha256": compute_indices_sha256(test_indices),
            "train_indices": train_indices,
            "test_indices": test_indices,
        },
        "tfidf": {
            "artifact_path": "models/tfidf_vectorizer.joblib",
            "fit_exclusively_on_train_set": True,
            "test_set_accessed_during_training": False,
            "requested_configuration": {
                "ngram_range": [1, 2],
                "lowercase": True,
                "max_features": 100_000,
                "sublinear_tf": True,
            },
            "full_estimator_params": sanitize_params(vectorizer.get_params()),
            "actual_feature_count": actual_feature_count,
            "unigram_feature_count": unigram_count,
            "bigram_feature_count": bigram_count,
            "train_matrix_shape": [int(X_train_tfidf.shape[0]), int(X_train_tfidf.shape[1])],
            "train_matrix_nnz": train_nnz,
            "train_matrix_density": round(train_density, 6),
            "vocabulary_sha256": vocab_sha256,
            "fit_transform_time_seconds": round(tfidf_fit_transform_seconds, 6),
        },
        "models": {
            "multinomial_naive_bayes": {
                "display_name": "Multinomial Naive Bayes",
                "estimator_class": "sklearn.naive_bayes.MultinomialNB",
                "artifact_path": "models/naive_bayes.joblib",
                "requested_configuration": {
                    "alpha": 1.0,
                    "fit_prior": True,
                    "class_prior": None,
                },
                "full_estimator_params": sanitize_params(nb_model.get_params()),
                "training_time_seconds": round(nb_train_seconds, 6),
            },
            "logistic_regression": {
                "display_name": "Logistic Regression",
                "estimator_class": "sklearn.linear_model.LogisticRegression",
                "artifact_path": "models/logistic_regression.joblib",
                "requested_configuration": {
                    "max_iter": 1000,
                    "random_state": RANDOM_STATE,
                    "solver": "liblinear",
                },
                "full_estimator_params": sanitize_params(lr_model.get_params()),
                "converged_iterations": lr_n_iter,
                "training_time_seconds": round(lr_train_seconds, 6),
            },
        },
    }

    metadata_path = models_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(training_metadata, indent=2), encoding="utf-8")
    print(f"6. Saved local training & split reproducibility metadata to {metadata_path}.")
    return training_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Phase 02 TF-IDF + MultinomialNB and LogisticRegression models."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the project root directory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_pipeline(project_root=args.project_root.resolve())
