"""Model selection (strictly on validation macro F1), held-out test evaluation, and artifact reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    CATEGORIES,
    CLASSIFICATION_REPORT_TXT,
    CONFUSION_MATRIX_PNG,
    DEFAULT_MANUAL_REVIEW_THRESHOLD,
    EVALUATION_RESULTS_CSV,
    MODEL_COMPARISON_PNG,
    MODELS_DIR,
    OUTPUTS_DIR,
    SELECTED_MODEL_PATH,
)
from src.train_dl import texts_to_padded_sequences


def select_best_model(
    ml_val_metrics: Dict[str, Any], dl_val_metrics: Dict[str, Any]
) -> Tuple[str, str]:
    """Select best model strictly using validation macro F1-score (tie -> Logistic Regression)."""
    ml_f1 = float(ml_val_metrics["val_macro_f1"])
    dl_f1 = float(dl_val_metrics["val_macro_f1"])

    if abs(ml_f1 - dl_f1) < 1e-12:
        return (
            "logistic_regression",
            (
                f"Both models achieved the same validation macro F1-score ({ml_f1:.4f}). "
                "Per the selection rule, TF-IDF + Logistic Regression is preferred due to lower complexity "
                "and direct feature-level interpretability."
            ),
        )
    if ml_f1 > dl_f1:
        return (
            "logistic_regression",
            (
                f"TF-IDF + Logistic Regression achieved a higher validation macro F1-score "
                f"({ml_f1:.4f} vs {dl_f1:.4f}) on the 32-record validation split and was selected "
                "before evaluating the held-out test split."
            ),
        )
    return (
        "lstm",
        (
            f"Embedding + LSTM achieved a higher validation macro F1-score "
            f"({dl_f1:.4f} vs {ml_f1:.4f}) on the 32-record validation split and was selected "
            "before evaluating the held-out test split."
        ),
    )


def _compute_test_metrics(
    y_true: pd.Series, y_pred: List[str], probs: np.ndarray, model_key: str, model_name: str
) -> Dict[str, Any]:
    """Compute comprehensive held-out test metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    report_text = classification_report(
        y_true, y_pred, labels=CATEGORIES, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)

    return {
        "model_key": model_key,
        "model_name": model_name,
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_macro_precision": round(macro_prec, 4),
        "test_macro_recall": round(macro_rec, 4),
        "test_classification_report_text": report_text,
        "test_classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "test_predictions": [str(p) for p in y_pred],
        "test_max_probabilities": [round(float(p), 4) for p in np.max(probs, axis=1)],
    }


def analyze_confusions(
    y_true: pd.Series, y_pred: List[str], X_test: pd.Series, cm: np.ndarray
) -> Dict[str, Any]:
    """Extract genuine confused category pairs and misclassified test examples."""
    confused_pairs = []
    for i, actual_cat in enumerate(CATEGORIES):
        for j, pred_cat in enumerate(CATEGORIES):
            if i != j and int(cm[i, j]) > 0:
                confused_pairs.append(
                    {
                        "actual": actual_cat,
                        "predicted": pred_cat,
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda item: -item["count"])

    misclassified_examples = []
    for msg, actual, pred in zip(X_test, y_true, y_pred):
        if str(actual) != str(pred):
            misclassified_examples.append(
                {"message": str(msg), "actual": str(actual), "predicted": str(pred)}
            )

    if not confused_pairs:
        summary = (
            "On the 48-record held-out test set, the selected model made zero misclassifications across "
            "all four categories. Because the dataset is small and fictional, this does not guarantee "
            "perfect generalization on unseen real-world queries."
        )
    else:
        pair_desc = ", ".join(
            f"{p['actual']} -> {p['predicted']} ({p['count']})" for p in confused_pairs
        )
        summary = (
            f"On the 48-record held-out test set, {len(misclassified_examples)} message(s) were misclassified. "
            f"Observed confusions (Actual -> Predicted): {pair_desc}."
        )

    return {
        "total_errors": len(misclassified_examples),
        "confused_pairs": confused_pairs,
        "misclassified_examples": misclassified_examples,
        "summary": summary,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    output_path: Path | str = CONFUSION_MATRIX_PNG,
) -> Path:
    """Save confusion matrix heatmap for the selected model."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES,
        linewidths=0.8,
        linecolor="#E2E8F0",
        cbar_kws={"label": "Test Ticket Count"},
        ax=ax,
    )
    ax.set_title(
        f"Test Confusion Matrix — {model_name}\n(Held-out Test Split, n = {int(cm.sum())})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Category", fontsize=11)
    ax.set_ylabel("Actual Category", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(
    ml_val: Dict[str, Any],
    dl_val: Dict[str, Any],
    ml_test: Dict[str, Any],
    dl_test: Dict[str, Any],
    output_path: Path | str = MODEL_COMPARISON_PNG,
) -> Path:
    """Plot side-by-side validation and test comparison chart."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_labels = [
        "Validation\nAccuracy",
        "Validation\nMacro F1",
        "Test\nAccuracy",
        "Test\nMacro F1",
    ]
    ml_scores = [
        ml_val["val_accuracy"],
        ml_val["val_macro_f1"],
        ml_test["test_accuracy"],
        ml_test["test_macro_f1"],
    ]
    dl_scores = [
        dl_val["val_accuracy"],
        dl_val["val_macro_f1"],
        dl_test["test_accuracy"],
        dl_test["test_macro_f1"],
    ]

    x = np.arange(len(metrics_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars_ml = ax.bar(
        x - width / 2,
        ml_scores,
        width,
        label="TF-IDF + Logistic Regression",
        color="#1E3A5F",
        edgecolor="#0F172A",
        linewidth=0.6,
    )
    bars_dl = ax.bar(
        x + width / 2,
        dl_scores,
        width,
        label="Embedding + LSTM (32 units)",
        color="#0F766E",
        edgecolor="#0F172A",
        linewidth=0.6,
    )

    for bars in (bars_ml, bars_dl):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.axvline(x=1.5, color="#94A3B8", linestyle="--", linewidth=1.2)
    ax.text(0.5, 1.07, "Model Selection (Validation, n=32)", ha="center", fontsize=10, color="#334155")
    ax.text(2.5, 1.07, "Final Evaluation (Test, n=48)", ha="center", fontsize=10, color="#334155")

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_title("Model Comparison: Validation vs Held-Out Test Performance", fontsize=13, fontweight="bold", pad=14)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_and_save_artifacts(
    ml_pipeline: Any,
    dl_model: Any,
    vocab_config: Dict[str, Any],
    label_mapping: Dict[str, Any],
    X_test: pd.Series,
    y_test: pd.Series,
    ml_val_metrics: Dict[str, Any],
    dl_val_metrics: Dict[str, Any],
    eda_summary: Dict[str, Any],
    models_dir: Path | str = MODELS_DIR,
    outputs_dir: Path | str = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """Select best model on validation, evaluate both once on test, and write all output artifacts."""
    selected_key, justification = select_best_model(ml_val_metrics, dl_val_metrics)

    # Single evaluation on held-out test set for both models
    ml_test_preds = [str(p) for p in ml_pipeline.predict(X_test)]
    ml_test_probs = ml_pipeline.predict_proba(X_test)
    ml_test_metrics = _compute_test_metrics(
        y_test, ml_test_preds, ml_test_probs, "logistic_regression", "TF-IDF + Logistic Regression"
    )

    X_test_seq = texts_to_padded_sequences(
        X_test, vocab_config["vocab"], max_len=int(vocab_config["max_len"])
    )
    dl_test_probs = dl_model.predict(X_test_seq, verbose=0)
    idx_to_label = label_mapping["idx_to_label"]
    dl_test_preds = [idx_to_label[str(int(idx))] for idx in np.argmax(dl_test_probs, axis=1)]
    dl_test_metrics = _compute_test_metrics(
        y_test, dl_test_preds, dl_test_probs, "lstm", "Embedding + LSTM (32 units)"
    )

    selected_test = ml_test_metrics if selected_key == "logistic_regression" else dl_test_metrics
    selected_name = selected_test["model_name"]
    selected_cm = np.asarray(selected_test["confusion_matrix"], dtype=int)
    confusion_analysis = analyze_confusions(
        y_test, selected_test["test_predictions"], X_test, selected_cm
    )

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_dir = Path(models_dir)
    mod_dir.mkdir(parents=True, exist_ok=True)

    # 1. evaluation_results.csv
    eval_df = pd.DataFrame(
        [
            {
                "model_key": "logistic_regression",
                "model_name": "TF-IDF + Logistic Regression",
                "val_accuracy": ml_val_metrics["val_accuracy"],
                "val_macro_f1": ml_val_metrics["val_macro_f1"],
                "test_accuracy": ml_test_metrics["test_accuracy"],
                "test_macro_f1": ml_test_metrics["test_macro_f1"],
                "test_macro_precision": ml_test_metrics["test_macro_precision"],
                "test_macro_recall": ml_test_metrics["test_macro_recall"],
                "selected": selected_key == "logistic_regression",
            },
            {
                "model_key": "lstm",
                "model_name": "Embedding + LSTM (32 units)",
                "val_accuracy": dl_val_metrics["val_accuracy"],
                "val_macro_f1": dl_val_metrics["val_macro_f1"],
                "test_accuracy": dl_test_metrics["test_accuracy"],
                "test_macro_f1": dl_test_metrics["test_macro_f1"],
                "test_macro_precision": dl_test_metrics["test_macro_precision"],
                "test_macro_recall": dl_test_metrics["test_macro_recall"],
                "selected": selected_key == "lstm",
            },
        ]
    )
    eval_csv_path = out_dir / EVALUATION_RESULTS_CSV.name
    eval_df.to_csv(eval_csv_path, index=False)

    # 2. classification_report.txt
    report_lines = [
        "CAMPUS HELPDESK AI — MODEL EVALUATION REPORT",
        "=" * 64,
        f"Selected Model (strictly by Validation Macro F1): {selected_name}",
        f"Justification: {justification}",
        "",
        "--- VALIDATION SPLIT (n = 32) ---",
        f"TF-IDF + Logistic Regression | Accuracy: {ml_val_metrics['val_accuracy']:.4f} | Macro F1: {ml_val_metrics['val_macro_f1']:.4f}",
        ml_val_metrics["val_classification_report_text"],
        f"Embedding + LSTM (32 units)  | Accuracy: {dl_val_metrics['val_accuracy']:.4f} | Macro F1: {dl_val_metrics['val_macro_f1']:.4f}",
        dl_val_metrics["val_classification_report_text"],
        "--- HELD-OUT TEST SPLIT (n = 48, evaluated once after selection) ---",
        f"TF-IDF + Logistic Regression | Accuracy: {ml_test_metrics['test_accuracy']:.4f} | Macro F1: {ml_test_metrics['test_macro_f1']:.4f} | Precision: {ml_test_metrics['test_macro_precision']:.4f} | Recall: {ml_test_metrics['test_macro_recall']:.4f}",
        ml_test_metrics["test_classification_report_text"],
        f"Embedding + LSTM (32 units)  | Accuracy: {dl_test_metrics['test_accuracy']:.4f} | Macro F1: {dl_test_metrics['test_macro_f1']:.4f} | Precision: {dl_test_metrics['test_macro_precision']:.4f} | Recall: {dl_test_metrics['test_macro_recall']:.4f}",
        dl_test_metrics["test_classification_report_text"],
        f"--- CONFUSION ANALYSIS ({selected_name}) ---",
        confusion_analysis["summary"],
    ]
    if confusion_analysis["misclassified_examples"]:
        report_lines.append("")
        report_lines.append("Misclassified Test Messages:")
        for ex in confusion_analysis["misclassified_examples"]:
            report_lines.append(
                f"  - Actual: {ex['actual']} | Predicted: {ex['predicted']} | Message: {ex['message']}"
            )

    report_txt_path = out_dir / CLASSIFICATION_REPORT_TXT.name
    report_txt_path.write_text("\n".join(report_lines), encoding="utf-8")

    # 3. Plots
    cm_path = plot_confusion_matrix(
        selected_cm, selected_name, out_dir / CONFUSION_MATRIX_PNG.name
    )
    comp_path = plot_model_comparison(
        ml_val_metrics,
        dl_val_metrics,
        ml_test_metrics,
        dl_test_metrics,
        out_dir / MODEL_COMPARISON_PNG.name,
    )

    # 4. selected_model.json
    metadata = {
        "selected_model_key": selected_key,
        "selected_model_name": selected_name,
        "selection_criterion": "Validation Macro F1-score (tie-breaker: Logistic Regression)",
        "selection_justification": justification,
        "manual_review_threshold": DEFAULT_MANUAL_REVIEW_THRESHOLD,
        "categories": CATEGORIES,
        "dataset_summary": eda_summary,
        "models": {
            "logistic_regression": {
                "model_name": "TF-IDF + Logistic Regression",
                "architecture_summary": ml_val_metrics["architecture_summary"],
                "tfidf_vocabulary_size": ml_val_metrics["tfidf_vocabulary_size"],
                "val_accuracy": ml_val_metrics["val_accuracy"],
                "val_macro_f1": ml_val_metrics["val_macro_f1"],
                "val_classification_report_text": ml_val_metrics["val_classification_report_text"],
                "test_accuracy": ml_test_metrics["test_accuracy"],
                "test_macro_f1": ml_test_metrics["test_macro_f1"],
                "test_macro_precision": ml_test_metrics["test_macro_precision"],
                "test_macro_recall": ml_test_metrics["test_macro_recall"],
                "test_classification_report_text": ml_test_metrics["test_classification_report_text"],
                "confusion_matrix": ml_test_metrics["confusion_matrix"],
            },
            "lstm": {
                "model_name": "Embedding + LSTM (32 units)",
                "architecture_summary": dl_val_metrics["architecture_summary"],
                "vocab_size": dl_val_metrics["vocab_size"],
                "max_len": dl_val_metrics["max_len"],
                "val_accuracy": dl_val_metrics["val_accuracy"],
                "val_macro_f1": dl_val_metrics["val_macro_f1"],
                "final_train_accuracy": dl_val_metrics["final_train_accuracy"],
                "final_train_loss": dl_val_metrics["final_train_loss"],
                "final_val_loss": dl_val_metrics["final_val_loss"],
                "history": dl_val_metrics["history"],
                "val_classification_report_text": dl_val_metrics["val_classification_report_text"],
                "test_accuracy": dl_test_metrics["test_accuracy"],
                "test_macro_f1": dl_test_metrics["test_macro_f1"],
                "test_macro_precision": dl_test_metrics["test_macro_precision"],
                "test_macro_recall": dl_test_metrics["test_macro_recall"],
                "test_classification_report_text": dl_test_metrics["test_classification_report_text"],
                "confusion_matrix": dl_test_metrics["confusion_matrix"],
            },
        },
        "selected_confusion_analysis": confusion_analysis,
        "artifacts": {
            "evaluation_results_csv": str(eval_csv_path),
            "classification_report_txt": str(report_txt_path),
            "confusion_matrix_png": str(cm_path),
            "model_comparison_png": str(comp_path),
            "training_curves_png": dl_val_metrics["curves_path"],
        },
        "limitations": [
            "Small fictional dataset (240 total records; 160 train, 32 validation, 48 test) limits coverage of unseen slang, typos, and domain phrasing.",
            "Single-label dataset: multi-issue detection and priority assignment are transparent rule-based heuristics rather than trained classifiers.",
            "Predicted class probabilities are uncalibrated model scores; a high score does not guarantee correctness.",
            "Staff controls are demonstration workflows without role-based authentication.",
            "This application is an educational prototype designed to assist staff routing, not a production helpdesk.",
        ],
    }

    selected_path = mod_dir / SELECTED_MODEL_PATH.name
    selected_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
