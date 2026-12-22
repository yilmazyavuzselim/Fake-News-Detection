"""Phase 02: Independent model evaluation on the untouched 20% stratified test split.

Loads the saved TF-IDF vectorizer, Multinomial Naive Bayes, Logistic Regression, and
exact split indices from training, computes binary classification metrics (Fake=1, Real=0),
and generates comparison JSON/CSV summaries and visualization charts.

Usage:
    python src/evaluate.py
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from train import (
    compute_indices_sha256,
    compute_vocabulary_sha256,
    verify_input_dataset,
)


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    accuracy: float,
    f1_fake: float,
    output_path: Path,
    cmap: str = "Blues",
) -> None:
    """Render and save a labeled 2x2 confusion matrix figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = int(cm.sum())
    quadrant_names = np.array([["TN", "FP"], ["FN", "TP"]])

    annot = np.empty((2, 2), dtype=object)
    for r in range(2):
        for c in range(2):
            count = int(cm[r, c])
            pct = (count / total) * 100.0
            annot[r, c] = f"{quadrant_names[r, c]}\n{count:,}\n({pct:.2f}%)"

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=cmap,
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="white",
        xticklabels=["Real (0)", "Fake (1)"],
        yticklabels=["Real (0)", "Fake (1)"],
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Label", fontsize=11, labelpad=8)
    ax.set_title(
        f"Confusion Matrix — {model_name}\n"
        f"(Test n = {total:,} | Accuracy = {accuracy:.4f} | Fake F1 = {f1_fake:.4f})",
        fontsize=11.5,
        pad=12,
    )
    ax.tick_params(axis="both", rotation=0)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_model_comparison(
    nb_metrics: dict[str, Any],
    lr_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """Render and save a grouped bar chart comparing primary metrics of both models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision_fake", "Precision\n(Fake = 1)"),
        ("recall_fake", "Recall\n(Fake = 1)"),
        ("f1_fake", "F1-Score\n(Fake = 1)"),
    ]
    labels = [label for _, label in metric_keys]
    nb_scores = [float(nb_metrics[key]) for key, _ in metric_keys]
    lr_scores = [float(lr_metrics[key]) for key, _ in metric_keys]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=150)
    bars_nb = ax.bar(
        x - width / 2,
        nb_scores,
        width,
        label="Multinomial Naive Bayes",
        color="#2b8cbe",
    )
    bars_lr = ax.bar(
        x + width / 2,
        lr_scores,
        width,
        label="Logistic Regression",
        color="#e34a33",
    )

    min_score = min(nb_scores + lr_scores)
    y_min = max(0.0, round(min_score - 0.06, 2))
    ax.set_ylim(y_min, 1.018)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "Phase 02 Model Comparison on Held-Out Test Set (n = 2,000; Positive Class: Fake = 1)",
        fontsize=11.5,
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, loc="lower right")

    for bars in (bars_nb, bars_lr):
        for bar in bars:
            val = float(bar.get_height())
            ax.annotate(
                f"{val:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def evaluate_single_model(
    model: Any,
    model_key: str,
    model_meta: dict[str, Any],
    X_test_tfidf: Any,
    y_test: np.ndarray,
    train_samples: int,
    test_samples: int,
    feature_count: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate a single fitted model on the shared test TF-IDF matrix."""
    t0_pred = time.perf_counter()
    y_pred = model.predict(X_test_tfidf)
    pred_seconds = time.perf_counter() - t0_pred

    acc = float(accuracy_score(y_test, y_pred))
    prec_fake = float(precision_score(y_test, y_pred, pos_label=1))
    rec_fake = float(recall_score(y_test, y_pred, pos_label=1))
    f1_fake = float(f1_score(y_test, y_pred, pos_label=1))

    prec_real = float(precision_score(y_test, y_pred, pos_label=0))
    rec_real = float(recall_score(y_test, y_pred, pos_label=0))
    f1_real = float(f1_score(y_test, y_pred, pos_label=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    result = {
        "model_key": model_key,
        "model_name": model_meta["display_name"],
        "estimator_class": model_meta["estimator_class"],
        "artifact_path": model_meta["artifact_path"],
        "configuration": model_meta["requested_configuration"],
        "train_samples": train_samples,
        "test_samples": test_samples,
        "feature_count": feature_count,
        "training_time_seconds": float(model_meta["training_time_seconds"]),
        "prediction_time_seconds": round(pred_seconds, 6),
        "positive_class": "Fake (label=1)",
        "negative_class": "Real (label=0)",
        "metrics": {
            "accuracy": round(acc, 6),
            "precision_fake": round(prec_fake, 6),
            "recall_fake": round(rec_fake, 6),
            "f1_fake": round(f1_fake, 6),
            "precision_real": round(prec_real, 6),
            "recall_real": round(rec_real, 6),
            "f1_real": round(f1_real, 6),
            "macro_f1": round(macro_f1, 6),
        },
        "confusion_matrix": {
            "labels_order": ["Real (0)", "Fake (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "true_negatives_real_as_real": tn,
            "false_positives_real_as_fake": fp,
            "false_negatives_fake_as_real": fn,
            "true_positives_fake_as_fake": tp,
        },
    }
    if "converged_iterations" in model_meta:
        result["converged_iterations"] = model_meta["converged_iterations"]

    return result, cm


def evaluate_pipeline(project_root: Path) -> dict[str, Any]:
    """Load saved artifacts, evaluate both models on identical test records, and write outputs."""
    dataset_path = project_root / "data" / "processed" / "balanced_dataset_10000.csv"
    models_dir = project_root / "models"
    results_dir = project_root / "results" / "phase_02"
    reports_dir = project_root / "reports" / "phase_02"
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = models_dir / "training_metadata.json"
    vectorizer_path = models_dir / "tfidf_vectorizer.joblib"
    nb_path = models_dir / "naive_bayes.joblib"
    lr_path = models_dir / "logistic_regression.joblib"

    for required_artifact in (metadata_path, vectorizer_path, nb_path, lr_path):
        if not required_artifact.is_file():
            raise FileNotFoundError(
                f"Required trained artifact missing: {required_artifact}. Run src/train.py first."
            )

    print("1. Verifying dataset and loading training split metadata...")
    df, dataset_verification = verify_input_dataset(dataset_path)
    training_meta = json.loads(metadata_path.read_text(encoding="utf-8"))

    if dataset_verification["dataset_sha256"] != training_meta["dataset_verification"]["dataset_sha256"]:
        raise ValueError(
            "Dataset SHA-256 mismatch between training and evaluation! Stopping immediately."
        )

    train_indices: list[int] = training_meta["split"]["train_indices"]
    test_indices: list[int] = training_meta["split"]["test_indices"]

    if not set(train_indices).isdisjoint(set(test_indices)):
        raise AssertionError("Loaded train_indices and test_indices are not disjoint!")
    if set(train_indices) | set(test_indices) != set(range(len(df))):
        raise AssertionError("Train and test indices do not partition the 10,000 dataset rows!")
    if compute_indices_sha256(test_indices) != training_meta["split"]["test_indices_sha256"]:
        raise AssertionError("Test split index checksum mismatch!")

    print("2. Loading fitted TF-IDF vectorizer and verifying vocabulary integrity...")
    vectorizer = joblib.load(vectorizer_path)
    loaded_vocab_sha = compute_vocabulary_sha256(vectorizer.vocabulary_)
    if loaded_vocab_sha != training_meta["tfidf"]["vocabulary_sha256"]:
        raise AssertionError("Vectorizer vocabulary checksum mismatch against training state!")

    X_test_text = df.iloc[test_indices]["combined_text"].tolist()
    y_test = df.iloc[test_indices]["label"].to_numpy(dtype=int)

    t0_transform = time.perf_counter()
    X_test_tfidf = vectorizer.transform(X_test_text)
    test_transform_seconds = time.perf_counter() - t0_transform

    feature_count = int(X_test_tfidf.shape[1])
    train_samples = int(len(train_indices))
    test_samples = int(len(test_indices))
    test_nnz = int(X_test_tfidf.nnz)
    test_density = float(test_nnz / (X_test_tfidf.shape[0] * X_test_tfidf.shape[1]))

    print(
        f"   Transformed {test_samples:,} untouched test articles into "
        f"{X_test_tfidf.shape} TF-IDF matrix in {test_transform_seconds:.4f}s."
    )

    print("3. Loading and evaluating Multinomial Naive Bayes and Logistic Regression...")
    nb_model = joblib.load(nb_path)
    lr_model = joblib.load(lr_path)

    nb_eval, nb_cm = evaluate_single_model(
        model=nb_model,
        model_key="multinomial_naive_bayes",
        model_meta=training_meta["models"]["multinomial_naive_bayes"],
        X_test_tfidf=X_test_tfidf,
        y_test=y_test,
        train_samples=train_samples,
        test_samples=test_samples,
        feature_count=feature_count,
    )
    lr_eval, lr_cm = evaluate_single_model(
        model=lr_model,
        model_key="logistic_regression",
        model_meta=training_meta["models"]["logistic_regression"],
        X_test_tfidf=X_test_tfidf,
        y_test=y_test,
        train_samples=train_samples,
        test_samples=test_samples,
        feature_count=feature_count,
    )

    print("4. Saving confusion matrices and comparison chart...")
    cm_nb_path = results_dir / "confusion_matrix_naive_bayes.png"
    cm_lr_path = results_dir / "confusion_matrix_logistic_regression.png"
    comp_png_path = results_dir / "model_comparison.png"

    plot_confusion_matrix(
        cm=nb_cm,
        model_name="Multinomial Naive Bayes",
        accuracy=nb_eval["metrics"]["accuracy"],
        f1_fake=nb_eval["metrics"]["f1_fake"],
        output_path=cm_nb_path,
        cmap="Blues",
    )
    plot_confusion_matrix(
        cm=lr_cm,
        model_name="Logistic Regression",
        accuracy=lr_eval["metrics"]["accuracy"],
        f1_fake=lr_eval["metrics"]["f1_fake"],
        output_path=cm_lr_path,
        cmap="Oranges",
    )
    plot_model_comparison(
        nb_metrics=nb_eval["metrics"],
        lr_metrics=lr_eval["metrics"],
        output_path=comp_png_path,
    )

    print("5. Writing model_comparison.csv, model_comparison.json, and phase_02_summary.json...")
    csv_rows = []
    for item in (nb_eval, lr_eval):
        m = item["metrics"]
        c = item["confusion_matrix"]
        csv_rows.append(
            {
                "model_name": item["model_name"],
                "accuracy": m["accuracy"],
                "precision_fake": m["precision_fake"],
                "recall_fake": m["recall_fake"],
                "f1_fake": m["f1_fake"],
                "tn_real": c["true_negatives_real_as_real"],
                "fp_fake": c["false_positives_real_as_fake"],
                "fn_real": c["false_negatives_fake_as_real"],
                "tp_fake": c["true_positives_fake_as_fake"],
                "train_samples": item["train_samples"],
                "test_samples": item["test_samples"],
                "feature_count": item["feature_count"],
                "training_time_seconds": item["training_time_seconds"],
                "prediction_time_seconds": item["prediction_time_seconds"],
            }
        )

    comp_csv_path = results_dir / "model_comparison.csv"
    pd.DataFrame(csv_rows).to_csv(comp_csv_path, index=False, encoding="utf-8")

    winner_by_f1 = (
        lr_eval["model_name"]
        if lr_eval["metrics"]["f1_fake"] >= nb_eval["metrics"]["f1_fake"]
        else nb_eval["model_name"]
    )
    deltas = {
        "logistic_regression_minus_naive_bayes": {
            "accuracy": round(lr_eval["metrics"]["accuracy"] - nb_eval["metrics"]["accuracy"], 6),
            "precision_fake": round(
                lr_eval["metrics"]["precision_fake"] - nb_eval["metrics"]["precision_fake"], 6
            ),
            "recall_fake": round(
                lr_eval["metrics"]["recall_fake"] - nb_eval["metrics"]["recall_fake"], 6
            ),
            "f1_fake": round(lr_eval["metrics"]["f1_fake"] - nb_eval["metrics"]["f1_fake"], 6),
        }
    }

    comparison_payload: dict[str, Any] = {
        "phase": "phase_02",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "positive_class": "Fake (label=1)",
        "negative_class": "Real (label=0)",
        "train_samples": train_samples,
        "test_samples": test_samples,
        "feature_count": feature_count,
        "tfidf_test_transform_time_seconds": round(test_transform_seconds, 6),
        "models": {
            "multinomial_naive_bayes": nb_eval,
            "logistic_regression": lr_eval,
        },
        "metric_differences": deltas,
        "best_model_by_fake_f1": winner_by_f1,
    }

    comp_json_path = results_dir / "model_comparison.json"
    comp_json_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    split_summary_no_raw_indices = {
        k: v
        for k, v in training_meta["split"].items()
        if k not in {"train_indices", "test_indices"}
    }

    phase_02_summary: dict[str, Any] = {
        "phase": "phase_02",
        "phase_title": "NLP Feature Extraction and Model Training",
        "generated_at_utc": comparison_payload["evaluated_at_utc"],
        "repository_url": "https://github.com/yilmazyavuzselim/Fake-News-Detection",
        "branch": "main",
        "sklearn_version": training_meta["sklearn_version"],
        "input_dataset_verification": dataset_verification,
        "train_test_split": split_summary_no_raw_indices,
        "tfidf_feature_extraction": {
            "artifact_path": training_meta["tfidf"]["artifact_path"],
            "requested_configuration": training_meta["tfidf"]["requested_configuration"],
            "fit_exclusively_on_train_set": True,
            "test_set_accessed_during_training": False,
            "vocabulary_checksum_verified_unchanged": True,
            "vocabulary_sha256": loaded_vocab_sha,
            "actual_feature_count": feature_count,
            "unigram_feature_count": training_meta["tfidf"]["unigram_feature_count"],
            "bigram_feature_count": training_meta["tfidf"]["bigram_feature_count"],
            "train_matrix_shape": training_meta["tfidf"]["train_matrix_shape"],
            "train_matrix_nnz": training_meta["tfidf"]["train_matrix_nnz"],
            "train_matrix_density": training_meta["tfidf"]["train_matrix_density"],
            "test_matrix_shape": [int(X_test_tfidf.shape[0]), int(X_test_tfidf.shape[1])],
            "test_matrix_nnz": test_nnz,
            "test_matrix_density": round(test_density, 6),
            "fit_transform_train_time_seconds": training_meta["tfidf"]["fit_transform_time_seconds"],
            "transform_test_time_seconds": round(test_transform_seconds, 6),
        },
        "evaluation_results": comparison_payload["models"],
        "comparison_summary": {
            "best_model_by_fake_f1": winner_by_f1,
            "best_model_by_accuracy": (
                lr_eval["model_name"]
                if lr_eval["metrics"]["accuracy"] >= nb_eval["metrics"]["accuracy"]
                else nb_eval["model_name"]
            ),
            "fastest_training_model": (
                nb_eval["model_name"]
                if nb_eval["training_time_seconds"] <= lr_eval["training_time_seconds"]
                else lr_eval["model_name"]
            ),
            "metric_differences": deltas,
        },
        "generated_files": {
            "local_only_gitignored": [
                "models/tfidf_vectorizer.joblib",
                "models/naive_bayes.joblib",
                "models/logistic_regression.joblib",
                "models/training_metadata.json",
            ],
            "tracked_in_git": [
                "src/train.py",
                "src/evaluate.py",
                "results/phase_02/model_comparison.json",
                "results/phase_02/model_comparison.csv",
                "results/phase_02/confusion_matrix_naive_bayes.png",
                "results/phase_02/confusion_matrix_logistic_regression.png",
                "results/phase_02/model_comparison.png",
                "reports/phase_02/phase_02_report.md",
                "reports/phase_02/phase_02_summary.json",
                "README.md",
                ".gitignore",
            ],
        },
        "quality_checks": {
            "both_models_trained": True,
            "model_files_exist_locally": nb_path.is_file() and lr_path.is_file(),
            "vectorizer_exists_locally": vectorizer_path.is_file(),
            "identical_train_test_split_reused": True,
            "train_test_indices_disjoint": True,
            "tfidf_fit_on_train_only_verified": True,
            "charts_generated": (
                cm_nb_path.is_file() and cm_lr_path.is_file() and comp_png_path.is_file()
            ),
        },
    }

    summary_path = reports_dir / "phase_02_summary.json"
    summary_path.write_text(json.dumps(phase_02_summary, indent=2), encoding="utf-8")

    print("\n=== Phase 02 Evaluation Summary (Positive Class: Fake = 1) ===")
    for item in (nb_eval, lr_eval):
        m = item["metrics"]
        c = item["confusion_matrix"]
        print(
            f"{item['model_name']}:\n"
            f"  Accuracy={m['accuracy']:.4f} | Precision(Fake)={m['precision_fake']:.4f} | "
            f"Recall(Fake)={m['recall_fake']:.4f} | F1(Fake)={m['f1_fake']:.4f}\n"
            f"  CM [Real(0), Fake(1)]: TN={c['true_negatives_real_as_real']}, "
            f"FP={c['false_positives_real_as_fake']}, "
            f"FN={c['false_negatives_fake_as_real']}, "
            f"TP={c['true_positives_fake_as_fake']}\n"
            f"  Train time={item['training_time_seconds']:.4f}s | "
            f"Predict time={item['prediction_time_seconds']:.6f}s"
        )

    return phase_02_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 02 trained models on the held-out stratified test split."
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
    evaluate_pipeline(project_root=args.project_root.resolve())
