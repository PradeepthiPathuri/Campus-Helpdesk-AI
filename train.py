"""End-to-end training and evaluation entrypoint for Campus Helpdesk AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when run directly
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PATH, MODELS_DIR, OUTPUTS_DIR
from src.data_preparation import (
    generate_eda_plots,
    load_dataset,
    run_data_quality_checks,
    split_dataset,
)
from src.evaluation import evaluate_and_save_artifacts
from src.train_dl import train_lstm_model
from src.train_ml import train_ml_baseline


def main() -> None:
    print("=" * 68)
    print("Campus Helpdesk AI — Training & Evaluation Pipeline")
    print("=" * 68)

    # 1. Load dataset and run EDA / quality checks
    print(f"\n[1/5] Loading dataset from {DATA_PATH}...")
    df = load_dataset(DATA_PATH)
    eda_summary = run_data_quality_checks(df)
    cat_plot, len_plot = generate_eda_plots(df, OUTPUTS_DIR)
    print(f"      Loaded {eda_summary['rows']} rows x {eda_summary['columns']} columns.")
    print(f"      Splits: {eda_summary['split_counts']}")
    print(f"      Categories: {eda_summary['category_counts']}")
    print(f"      Cross-split overlaps: {eda_summary['cross_split_overlaps']}")
    print(f"      EDA charts saved: {cat_plot.name}, {len_plot.name}")

    # 2. Predefined leakage-free split
    print("\n[2/5] Separating predefined train / validation / test splits...")
    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(df)
    print(f"      Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")

    # 3. Train ML baseline
    print("\n[3/5] Training TF-IDF + Logistic Regression baseline (train split only)...")
    ml_pipeline, ml_val_metrics = train_ml_baseline(
        X_train, y_train, X_val, y_val, models_dir=MODELS_DIR
    )
    print(
        f"      Validation Accuracy: {ml_val_metrics['val_accuracy']:.4f} | "
        f"Validation Macro F1: {ml_val_metrics['val_macro_f1']:.4f}"
    )

    # 4. Train DL LSTM model
    print("\n[4/5] Training Embedding + LSTM model (train-only vocabulary, 10 epochs)...")
    dl_model, vocab_config, label_mapping, dl_val_metrics = train_lstm_model(
        X_train, y_train, X_val, y_val, models_dir=MODELS_DIR, outputs_dir=OUTPUTS_DIR
    )
    print(
        f"      Validation Accuracy: {dl_val_metrics['val_accuracy']:.4f} | "
        f"Validation Macro F1: {dl_val_metrics['val_macro_f1']:.4f}"
    )

    # 5. Model selection on validation + one-time test evaluation
    print("\n[5/5] Selecting best model on validation and evaluating both once on test...")
    metadata = evaluate_and_save_artifacts(
        ml_pipeline=ml_pipeline,
        dl_model=dl_model,
        vocab_config=vocab_config,
        label_mapping=label_mapping,
        X_test=X_test,
        y_test=y_test,
        ml_val_metrics=ml_val_metrics,
        dl_val_metrics=dl_val_metrics,
        eda_summary=eda_summary,
        models_dir=MODELS_DIR,
        outputs_dir=OUTPUTS_DIR,
    )

    print("\n" + "=" * 68)
    print(f"SELECTED MODEL: {metadata['selected_model_name']}")
    print(f"REASON: {metadata['selection_justification']}")
    print("-" * 68)
    for key in ("logistic_regression", "lstm"):
        m = metadata["models"][key]
        print(
            f"{m['model_name']:30s} | "
            f"Val Acc: {m['val_accuracy']:.4f} | Val F1: {m['val_macro_f1']:.4f} | "
            f"Test Acc: {m['test_accuracy']:.4f} | Test F1: {m['test_macro_f1']:.4f}"
        )
    print("-" * 68)
    print("Confusion Analysis:", metadata["selected_confusion_analysis"]["summary"])
    print("=" * 68)
    print("Artifacts saved in models/ and outputs/.")


if __name__ == "__main__":
    main()
