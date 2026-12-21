"""Phase 01: Reproducible ISOT Fake News Dataset download, cleaning, and balanced subset creation.

Usage:
    python src/prepare_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OFFICIAL_ISOT_PAGE_URL = (
    "https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/"
)
OFFICIAL_ISOT_ZIP_URL = (
    "https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip"
)

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 5_000
EXPECTED_TOTAL_SAMPLES = SAMPLES_PER_CLASS * 2

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
WHITESPACE_RE = re.compile(r"\s+")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_raw_dataset(raw_dir: Path, allow_download: bool = True) -> tuple[Path, Path]:
    """Verify Fake.csv and True.csv exist in raw_dir, downloading official UVic archive if needed."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    fake_path = raw_dir / "Fake.csv"
    true_path = raw_dir / "True.csv"

    if fake_path.is_file() and true_path.is_file():
        return fake_path, true_path

    if not allow_download:
        raise FileNotFoundError(
            f"Missing raw ISOT dataset files in '{raw_dir}'. Expected Fake.csv and True.csv."
        )

    zip_path = raw_dir / "News-_dataset.zip"
    print(f"Downloading official ISOT dataset from:\n  {OFFICIAL_ISOT_ZIP_URL}")
    urllib.request.urlretrieve(OFFICIAL_ISOT_ZIP_URL, zip_path)

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            for member in archive.infolist():
                filename = Path(member.filename).name
                if filename in {"Fake.csv", "True.csv"}:
                    target_path = raw_dir / filename
                    with archive.open(member) as src, target_path.open("wb") as dst:
                        dst.write(src.read())
    finally:
        if zip_path.exists():
            zip_path.unlink()

    if not (fake_path.is_file() and true_path.is_file()):
        raise RuntimeError(
            "Archive download succeeded, but Fake.csv and True.csv were not found after extraction."
        )

    return fake_path, true_path


def basic_clean_text(value: Any) -> str:
    """Apply lightweight text cleaning without stemming, lemmatization, or heavy NLP."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = text.lower()
    text = CONTROL_CHAR_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def clean_single_class(
    df_raw: pd.DataFrame,
    label: int,
    label_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and deduplicate a single ISOT class dataframe while recording exact step counts."""
    required_cols = {"title", "text"}
    missing_cols = required_cols - set(df_raw.columns)
    if missing_cols:
        raise ValueError(f"{label_name} dataset missing required columns: {sorted(missing_cols)}")

    original_count = int(len(df_raw))
    null_counts = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}

    work = df_raw.copy()
    raw_title_stripped = work["title"].fillna("").astype(str).str.strip()
    raw_text_stripped = work["text"].fillna("").astype(str).str.strip()

    raw_empty_title = int((raw_title_stripped == "").sum())
    raw_empty_text = int((raw_text_stripped == "").sum())
    raw_empty_mask = (raw_title_stripped == "") | (raw_text_stripped == "")
    removed_raw_empty = int(raw_empty_mask.sum())

    work = work.loc[~raw_empty_mask].copy()
    work["_title_strip"] = work["title"].astype(str).str.strip()
    work["_text_strip"] = work["text"].astype(str).str.strip()

    # Remove exact duplicate articles (matching stripped title+text or identical article body text)
    before_raw_dedup = int(len(work))
    work = work.drop_duplicates(subset=["_title_strip", "_text_strip"], keep="first")
    removed_raw_exact_pair_dups = before_raw_dedup - int(len(work))

    before_raw_text_dedup = int(len(work))
    work = work.drop_duplicates(subset=["_text_strip"], keep="first")
    removed_raw_exact_body_dups = before_raw_text_dedup - int(len(work))

    # Perform basic text cleaning
    work["title"] = work["_title_strip"].map(basic_clean_text)
    work["text"] = work["_text_strip"].map(basic_clean_text)
    work = work.drop(columns=["_title_strip", "_text_strip"])

    # Remove records that became empty after removing URLs/HTML tags
    post_clean_empty_title = int((work["title"] == "").sum())
    post_clean_empty_text = int((work["text"] == "").sum())
    post_clean_empty_mask = (work["title"] == "") | (work["text"] == "")
    removed_post_clean_empty = int(post_clean_empty_mask.sum())
    work = work.loc[~post_clean_empty_mask].copy()

    # Remove any records that became exact duplicates after normalization/cleaning
    before_clean_dedup = int(len(work))
    work = work.drop_duplicates(subset=["title", "text"], keep="first")
    work = work.drop_duplicates(subset=["text"], keep="first")
    removed_post_clean_dups = before_clean_dedup - int(len(work))

    if "subject" in work.columns:
        work["subject"] = work["subject"].fillna("").astype(str).str.strip()
    else:
        work["subject"] = ""

    if "date" in work.columns:
        work["date"] = work["date"].fillna("").astype(str).str.strip()
    else:
        work["date"] = ""

    work["combined_text"] = work["title"] + " " + work["text"]
    work["label"] = int(label)
    work["label_name"] = label_name

    ordered_cols = [
        "title",
        "text",
        "combined_text",
        "subject",
        "date",
        "label",
        "label_name",
    ]
    work = work[ordered_cols].reset_index(drop=True)

    clean_count = int(len(work))
    total_removed = original_count - clean_count

    stats = {
        "label": int(label),
        "label_name": label_name,
        "original_rows": original_count,
        "original_columns": list(df_raw.columns),
        "raw_null_counts": null_counts,
        "raw_whitespace_or_empty_title_rows": raw_empty_title,
        "raw_whitespace_or_empty_text_rows": raw_empty_text,
        "removed_raw_empty_rows": removed_raw_empty,
        "removed_raw_exact_title_text_duplicates": removed_raw_exact_pair_dups,
        "removed_raw_exact_text_duplicates": removed_raw_exact_body_dups,
        "post_clean_empty_title_rows": post_clean_empty_title,
        "post_clean_empty_text_rows": post_clean_empty_text,
        "removed_post_clean_empty_rows": removed_post_clean_empty,
        "removed_post_clean_duplicates": removed_post_clean_dups,
        "total_removed_rows": total_removed,
        "remaining_clean_unique_rows": clean_count,
    }
    return work, stats


def save_distribution_chart(
    chart_path: Path,
    fake_original: int,
    real_original: int,
    fake_clean: int,
    real_clean: int,
    fake_balanced: int,
    real_balanced: int,
) -> None:
    """Save a lightweight bar chart comparing class counts across Phase 01 stages."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    stages = ["Original Raw\nISOT Dataset", "Cleaned &\nDeduplicated Pool", "Balanced Subset\n(Seed = 42)"]
    fake_counts = [fake_original, fake_clean, fake_balanced]
    real_counts = [real_original, real_clean, real_balanced]

    x = np.arange(len(stages))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    bars_fake = ax.bar(x - width / 2, fake_counts, width, label="Fake (label = 1)", color="#d95f02")
    bars_real = ax.bar(x + width / 2, real_counts, width, label="Real (label = 0)", color="#1b9e77")

    ax.set_title("Phase 01: ISOT Dataset Class Counts Across Preparation Stages", fontsize=12, pad=12)
    ax.set_ylabel("Number of Articles")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, max(fake_counts + real_counts) * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    for bars in (bars_fake, bars_real):
        for bar in bars:
            height = int(bar.get_height())
            ax.annotate(
                f"{height:,}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(chart_path)
    plt.close(fig)


def verify_saved_dataset(output_csv: Path, samples_per_class: int) -> dict[str, Any]:
    """Re-read the generated CSV from disk and verify integrity, balance, and cleanliness."""
    if not output_csv.is_file():
        raise FileNotFoundError(f"Expected output CSV was not created: {output_csv}")

    df = pd.read_csv(output_csv)
    expected_total = samples_per_class * 2

    total_rows = int(len(df))
    fake_rows = int((df["label"] == 1).sum())
    real_rows = int((df["label"] == 0).sum())
    null_cells = int(df[["title", "text", "combined_text", "label", "label_name"]].isna().sum().sum())
    empty_titles = int((df["title"].fillna("").astype(str).str.strip() == "").sum())
    empty_texts = int((df["text"].fillna("").astype(str).str.strip() == "").sum())
    empty_combined = int((df["combined_text"].fillna("").astype(str).str.strip() == "").sum())
    duplicate_texts = int(df.duplicated(subset=["text"]).sum())
    duplicate_combined = int(df.duplicated(subset=["combined_text"]).sum())

    checks = {
        "file_exists": True,
        "total_rows_equals_10000": total_rows == expected_total,
        "fake_rows_equals_5000": fake_rows == samples_per_class,
        "real_rows_equals_5000": real_rows == samples_per_class,
        "no_null_required_fields": null_cells == 0,
        "no_empty_titles": empty_titles == 0,
        "no_empty_texts": empty_texts == 0,
        "no_empty_combined_text": empty_combined == 0,
        "no_duplicate_texts": duplicate_texts == 0,
        "no_duplicate_combined_text": duplicate_combined == 0,
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"Verification failed on checks: {failed}")

    word_counts = df["combined_text"].str.split().str.len()
    by_class_word_stats = {}
    for label_val, name in [(1, "Fake"), (0, "Real")]:
        subset_wc = word_counts[df["label"] == label_val]
        by_class_word_stats[name] = {
            "mean_words": round(float(subset_wc.mean()), 2),
            "median_words": round(float(subset_wc.median()), 2),
            "min_words": int(subset_wc.min()),
            "max_words": int(subset_wc.max()),
        }

    return {
        "verified": True,
        "output_path": str(output_csv.as_posix()),
        "file_size_bytes": int(output_csv.stat().st_size),
        "sha256": sha256_file(output_csv),
        "total_rows": total_rows,
        "columns": list(df.columns),
        "class_distribution": {
            "Fake_1": fake_rows,
            "Real_0": real_rows,
        },
        "word_count_summary_combined_text": by_class_word_stats,
        "checks": checks,
    }


def prepare_dataset(
    project_root: Path,
    samples_per_class: int = SAMPLES_PER_CLASS,
    random_seed: int = RANDOM_SEED,
    allow_download: bool = True,
    write_summary: bool = True,
) -> dict[str, Any]:
    """Run the full Phase 01 data preparation pipeline and return structured summary metadata."""
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_csv = processed_dir / "balanced_dataset_10000.csv"

    fake_path, true_path = ensure_raw_dataset(raw_dir=raw_dir, allow_download=allow_download)

    print("Loading raw ISOT CSV files...")
    fake_raw = pd.read_csv(fake_path)
    true_raw = pd.read_csv(true_path)

    print("Cleaning and deduplicating Fake.csv (label = 1)...")
    fake_clean, fake_stats = clean_single_class(fake_raw, label=1, label_name="Fake")

    print("Cleaning and deduplicating True.csv (label = 0)...")
    true_clean, true_stats = clean_single_class(true_raw, label=0, label_name="Real")

    # Remove any cross-class identical texts if present
    cross_overlap_texts = set(fake_clean["text"]).intersection(set(true_clean["text"]))
    cross_class_removed_fake = 0
    cross_class_removed_real = 0
    if cross_overlap_texts:
        before_f = len(fake_clean)
        before_r = len(true_clean)
        fake_clean = fake_clean[~fake_clean["text"].isin(cross_overlap_texts)].reset_index(drop=True)
        true_clean = true_clean[~true_clean["text"].isin(cross_overlap_texts)].reset_index(drop=True)
        cross_class_removed_fake = before_f - len(fake_clean)
        cross_class_removed_real = before_r - len(true_clean)

    if len(fake_clean) < samples_per_class or len(true_clean) < samples_per_class:
        raise ValueError(
            f"Insufficient clean records to sample {samples_per_class} per class: "
            f"Fake={len(fake_clean)}, Real={len(true_clean)}"
        )

    print(
        f"Sampling {samples_per_class} Fake and {samples_per_class} Real records "
        f"(random_seed={random_seed})..."
    )
    fake_sampled = fake_clean.sample(n=samples_per_class, random_state=random_seed)
    real_sampled = true_clean.sample(n=samples_per_class, random_state=random_seed)

    balanced_df = (
        pd.concat([fake_sampled, real_sampled], ignore_index=True)
        .sample(frac=1.0, random_state=random_seed)
        .reset_index(drop=True)
    )

    balanced_df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"Saved balanced dataset to: {output_csv}")

    verification = verify_saved_dataset(output_csv=output_csv, samples_per_class=samples_per_class)

    original_total = fake_stats["original_rows"] + true_stats["original_rows"]
    remaining_clean_total = int(len(fake_clean) + len(true_clean))
    total_removed_all = original_total - remaining_clean_total

    chart_path = project_root / "results" / "phase_01_dataset_distribution.png"
    save_distribution_chart(
        chart_path=chart_path,
        fake_original=fake_stats["original_rows"],
        real_original=true_stats["original_rows"],
        fake_clean=int(len(fake_clean)),
        real_clean=int(len(true_clean)),
        fake_balanced=verification["class_distribution"]["Fake_1"],
        real_balanced=verification["class_distribution"]["Real_0"],
    )
    print(f"Saved Phase 01 dataset distribution chart to: {chart_path}")

    summary: dict[str, Any] = {
        "phase": "phase_01",
        "phase_title": "Project Setup and Dataset Preparation",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repository_url": "https://github.com/yilmazyavuzselim/Fake-News-Detection",
        "branch": "main",
        "dataset_source": {
            "name": "ISOT Fake News Dataset (University of Victoria ISOT Research Lab)",
            "official_page_url": OFFICIAL_ISOT_PAGE_URL,
            "official_archive_url": OFFICIAL_ISOT_ZIP_URL,
            "raw_files": {
                "Fake.csv": {
                    "relative_path": "data/raw/Fake.csv",
                    "size_bytes": int(fake_path.stat().st_size),
                    "sha256": sha256_file(fake_path),
                    "original_rows": fake_stats["original_rows"],
                    "columns": fake_stats["original_columns"],
                },
                "True.csv": {
                    "relative_path": "data/raw/True.csv",
                    "size_bytes": int(true_path.stat().st_size),
                    "sha256": sha256_file(true_path),
                    "original_rows": true_stats["original_rows"],
                    "columns": true_stats["original_columns"],
                },
            },
            "original_total_rows": original_total,
        },
        "configuration": {
            "label_mapping": {"Fake": 1, "Real": 0},
            "primary_input": "title + text (combined_text)",
            "random_seed": random_seed,
            "samples_per_class": samples_per_class,
            "target_total_samples": samples_per_class * 2,
            "planned_split_for_phase_02": {
                "train_ratio": 0.8,
                "test_ratio": 0.2,
                "stratified": True,
                "random_seed": random_seed,
            },
        },
        "preprocessing_operations": [
            "Remove records where raw title or raw text is null, empty, or whitespace-only.",
            "Remove raw exact duplicate articles (matching stripped title+text or identical stripped article text).",
            "Apply basic text cleaning: strip HTML tags, remove HTTP/HTTPS/www URLs, lowercase, strip control characters, and collapse whitespace.",
            "Remove records whose title or text became empty after stripping URLs/HTML tags.",
            "Remove post-cleaning exact duplicates and check cross-class exact text overlap.",
            "Deterministically sample 5,000 Fake (label=1) and 5,000 Real (label=0) records and shuffle with random_seed=42.",
        ],
        "cleaning_statistics": {
            "Fake": fake_stats,
            "Real": true_stats,
            "cross_class_exact_text_overlap_count": len(cross_overlap_texts),
            "cross_class_removed_rows": {
                "Fake": cross_class_removed_fake,
                "Real": cross_class_removed_real,
            },
            "totals": {
                "original_rows": original_total,
                "removed_raw_empty_rows": (
                    fake_stats["removed_raw_empty_rows"] + true_stats["removed_raw_empty_rows"]
                ),
                "removed_raw_exact_duplicates": (
                    fake_stats["removed_raw_exact_title_text_duplicates"]
                    + fake_stats["removed_raw_exact_text_duplicates"]
                    + true_stats["removed_raw_exact_title_text_duplicates"]
                    + true_stats["removed_raw_exact_text_duplicates"]
                ),
                "removed_post_clean_empty_rows": (
                    fake_stats["removed_post_clean_empty_rows"]
                    + true_stats["removed_post_clean_empty_rows"]
                ),
                "removed_post_clean_duplicates": (
                    fake_stats["removed_post_clean_duplicates"]
                    + true_stats["removed_post_clean_duplicates"]
                ),
                "removed_cross_class_overlap_rows": (
                    cross_class_removed_fake + cross_class_removed_real
                ),
                "total_removed_rows": total_removed_all,
                "remaining_clean_unique_pool": remaining_clean_total,
                "remaining_clean_unique_fake": int(len(fake_clean)),
                "remaining_clean_unique_real": int(len(true_clean)),
            },
        },
        "final_balanced_dataset": {
            "relative_path": "data/processed/balanced_dataset_10000.csv",
            "total_rows": verification["total_rows"],
            "class_distribution": verification["class_distribution"],
            "columns": verification["columns"],
            "file_size_bytes": verification["file_size_bytes"],
            "sha256": verification["sha256"],
            "word_count_summary_combined_text": verification["word_count_summary_combined_text"],
        },
        "generated_files": {
            "local_only_gitignored": [
                "data/raw/Fake.csv",
                "data/raw/True.csv",
                "data/processed/balanced_dataset_10000.csv",
            ],
            "tracked_in_git": [
                "src/prepare_data.py",
                "reports/phase_01/phase_01_report.md",
                "reports/phase_01/phase_01_summary.json",
                "results/phase_01_dataset_distribution.png",
                "requirements.txt",
                "README.md",
                ".gitignore",
            ],
        },
        "verification": verification["checks"],
    }

    if write_summary:
        summary_path = project_root / "reports" / "phase_01" / "phase_01_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote Phase 01 JSON summary to: {summary_path}")

    print(
        f"Verification passed: {verification['total_rows']} total rows "
        f"(Fake={verification['class_distribution']['Fake_1']}, "
        f"Real={verification['class_distribution']['Real_0']})."
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the balanced 10,000-article ISOT Fake News dataset (Phase 01)."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the project root directory.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=SAMPLES_PER_CLASS,
        help="Number of records to sample for each class (default: 5000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for deterministic sampling and shuffling (default: 42).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download the official ISOT archive if Fake.csv/True.csv are missing.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip updating reports/phase_01/phase_01_summary.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    prepare_dataset(
        project_root=cli_args.project_root.resolve(),
        samples_per_class=cli_args.samples_per_class,
        random_seed=cli_args.seed,
        allow_download=not cli_args.no_download,
        write_summary=not cli_args.no_summary,
    )
