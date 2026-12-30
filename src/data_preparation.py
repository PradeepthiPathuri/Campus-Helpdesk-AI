"""Data loading, quality checks, exploratory data analysis, and leakage-free splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    CATEGORIES,
    DATA_PATH,
    EDA_CATEGORY_SPLIT_PNG,
    EDA_MESSAGE_LENGTH_PNG,
    OUTPUTS_DIR,
)

EXPECTED_COLUMNS = ["ticket_id", "message", "category", "split"]
EXPECTED_SPLITS = {"train", "validation", "test"}


def load_dataset(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load and validate the Student Helpdesk Tickets dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Please place Student_Helpdesk_Tickets.csv in the data/ folder."
        )

    df = pd.read_csv(path, encoding="utf-8")
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    return df


def run_data_quality_checks(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform thorough data quality and exploratory analysis without modifying records."""
    df_work = df.copy()
    df_work["message_str"] = df_work["message"].fillna("").astype(str)
    df_work["message_norm"] = df_work["message_str"].str.strip().str.lower()
    df_work["char_len"] = df_work["message_str"].str.len()
    df_work["word_count"] = df_work["message_str"].str.split().str.len()

    null_counts = df[EXPECTED_COLUMNS].isnull().sum().to_dict()
    blank_counts = {
        col: int((df[col].fillna("").astype(str).str.strip() == "").sum())
        for col in EXPECTED_COLUMNS
    }

    duplicate_rows = int(df.duplicated().sum())
    duplicate_ticket_ids = int(df["ticket_id"].duplicated().sum())
    duplicate_exact_messages = int(df["message"].duplicated().sum())
    duplicate_norm_messages = int(df_work["message_norm"].duplicated().sum())

    # Cross-split exact & case-normalized overlap checks
    split_sets = {
        split_name: set(df_work.loc[df_work["split"] == split_name, "message_norm"])
        for split_name in sorted(df_work["split"].dropna().unique())
    }
    cross_split_overlaps = {
        "train_vs_validation": len(
            split_sets.get("train", set()) & split_sets.get("validation", set())
        ),
        "train_vs_test": len(
            split_sets.get("train", set()) & split_sets.get("test", set())
        ),
        "validation_vs_test": len(
            split_sets.get("validation", set()) & split_sets.get("test", set())
        ),
    }

    category_counts = {
        str(k): int(v) for k, v in df["category"].value_counts().sort_index().items()
    }
    split_counts = {
        str(k): int(v) for k, v in df["split"].value_counts().items()
    }

    crosstab = pd.crosstab(df["split"], df["category"])
    split_by_category = {
        str(split_name): {
            str(cat): int(crosstab.loc[split_name, cat]) if cat in crosstab.columns else 0
            for cat in CATEGORIES
        }
        for split_name in ["train", "validation", "test"]
        if split_name in crosstab.index
    }

    length_overall = {
        "char_min": int(df_work["char_len"].min()),
        "char_mean": round(float(df_work["char_len"].mean()), 2),
        "char_median": round(float(df_work["char_len"].median()), 2),
        "char_max": int(df_work["char_len"].max()),
        "word_min": int(df_work["word_count"].min()),
        "word_mean": round(float(df_work["word_count"].mean()), 2),
        "word_median": round(float(df_work["word_count"].median()), 2),
        "word_max": int(df_work["word_count"].max()),
    }

    length_by_category: Dict[str, Dict[str, float | int]] = {}
    for cat in CATEGORIES:
        sub = df_work[df_work["category"] == cat]
        if not sub.empty:
            length_by_category[cat] = {
                "count": int(len(sub)),
                "char_mean": round(float(sub["char_len"].mean()), 2),
                "word_min": int(sub["word_count"].min()),
                "word_mean": round(float(sub["word_count"].mean()), 2),
                "word_median": round(float(sub["word_count"].median()), 2),
                "word_max": int(sub["word_count"].max()),
            }

    issues = []
    if any(v > 0 for v in null_counts.values()) or any(v > 0 for v in blank_counts.values()):
        issues.append("Missing or blank values detected.")
    if duplicate_rows > 0:
        issues.append(f"{duplicate_rows} exact duplicate row(s) detected.")
    if duplicate_ticket_ids > 0:
        issues.append(f"{duplicate_ticket_ids} duplicate ticket_id value(s) detected.")
    if duplicate_exact_messages > 0 or duplicate_norm_messages > 0:
        issues.append(
            f"Duplicate messages detected (exact={duplicate_exact_messages}, normalized={duplicate_norm_messages})."
        )
    if any(v > 0 for v in cross_split_overlaps.values()):
        issues.append(f"Cross-split message overlaps detected: {cross_split_overlaps}.")

    handling_strategy = (
        "No missing values, duplicate records, duplicate messages, or cross-split overlaps were found. "
        "All 240 original records and predefined splits were preserved intact."
        if not issues
        else "Issues were flagged and reported explicitly without silently deleting records."
    )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "null_counts": {str(k): int(v) for k, v in null_counts.items()},
        "blank_counts": blank_counts,
        "duplicate_rows": duplicate_rows,
        "duplicate_ticket_ids": duplicate_ticket_ids,
        "duplicate_exact_messages": duplicate_exact_messages,
        "duplicate_norm_messages": duplicate_norm_messages,
        "cross_split_overlaps": cross_split_overlaps,
        "category_counts": category_counts,
        "split_counts": split_counts,
        "split_by_category": split_by_category,
        "message_length_overall": length_overall,
        "message_length_by_category": length_by_category,
        "data_quality_issues": issues,
        "handling_strategy": handling_strategy,
    }


def generate_eda_plots(
    df: pd.DataFrame, outputs_dir: Path | str = OUTPUTS_DIR
) -> Tuple[Path, Path]:
    """Generate and save EDA charts (category/split distribution and category-wise message length)."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_plot = df.copy()
    df_plot["word_count"] = df_plot["message"].astype(str).str.split().str.len()
    df_plot["char_len"] = df_plot["message"].astype(str).str.len()

    sns.set_theme(style="whitegrid")

    # 1. Category x Split stacked/grouped bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cat_counts = df_plot["category"].value_counts().reindex(CATEGORIES)
    axes[0].bar(
        cat_counts.index,
        cat_counts.values,
        color=["#1E3A5F", "#2B5B84", "#3B82F6", "#0F766E"],
        edgecolor="#0F172A",
        linewidth=0.6,
    )
    axes[0].set_title("Records by Category (Total = 240)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Tickets")
    axes[0].set_ylim(0, max(cat_counts.values) + 12)
    for idx, val in enumerate(cat_counts.values):
        axes[0].text(idx, val + 1.5, str(val), ha="center", va="bottom", fontweight="bold")

    ct = pd.crosstab(df_plot["split"], df_plot["category"]).reindex(
        index=["train", "validation", "test"], columns=CATEGORIES
    )
    ct.plot(
        kind="bar",
        ax=axes[1],
        color=["#1E3A5F", "#2B5B84", "#3B82F6", "#0F766E"],
        edgecolor="#0F172A",
        linewidth=0.5,
    )
    axes[1].set_title("Category Balance Across Predefined Splits", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Dataset Split")
    axes[1].set_ylabel("Number of Tickets")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Category", frameon=True)

    plt.tight_layout()
    cat_split_path = out_dir / EDA_CATEGORY_SPLIT_PNG.name
    fig.savefig(cat_split_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Category-wise message length visualization (word count & character length)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.boxplot(
        data=df_plot,
        x="category",
        y="word_count",
        order=CATEGORIES,
        hue="category",
        legend=False,
        palette=["#1E3A5F", "#2B5B84", "#3B82F6", "#0F766E"],
        ax=axes[0],
    )
    axes[0].set_title("Word Count Distribution by Category", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Word Count")

    sns.boxplot(
        data=df_plot,
        x="category",
        y="char_len",
        order=CATEGORIES,
        hue="category",
        legend=False,
        palette=["#1E3A5F", "#2B5B84", "#3B82F6", "#0F766E"],
        ax=axes[1],
    )
    axes[1].set_title("Character Length Distribution by Category", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Category")
    axes[1].set_ylabel("Character Count")

    plt.tight_layout()
    msg_len_path = out_dir / EDA_MESSAGE_LENGTH_PNG.name
    fig.savefig(msg_len_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return cat_split_path, msg_len_path


def split_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Separate train, validation, and test sets strictly using the predefined `split` column."""
    observed_splits = set(df["split"].unique())
    if not EXPECTED_SPLITS.issubset(observed_splits):
        raise ValueError(
            f"Expected splits {EXPECTED_SPLITS}, but found {observed_splits}."
        )

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    return (
        train_df["message"].astype(str),
        train_df["category"].astype(str),
        val_df["message"].astype(str),
        val_df["category"].astype(str),
        test_df["message"].astype(str),
        test_df["category"].astype(str),
    )
