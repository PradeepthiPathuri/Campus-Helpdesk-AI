"""Machine Learning baseline: TF-IDF + Logistic Regression pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.config import CATEGORIES, ML_MODEL_PATH, MODELS_DIR, RANDOM_SEED


def build_ml_pipeline() -> Pipeline:
    """Create a reproducible TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=3000,
                    token_pattern=r"(?u)\b[a-zA-Z0-9']+\b",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def train_ml_baseline(
    X_train: pd.Series,
    y_train: pd.Series,
    X_val: pd.Series,
    y_val: pd.Series,
    models_dir: Path | str = MODELS_DIR,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Fit TF-IDF + Logistic Regression strictly on training data and evaluate on validation."""
    pipeline = build_ml_pipeline()
    pipeline.fit(X_train, y_train)

    val_preds = pipeline.predict(X_val)
    val_probs = pipeline.predict_proba(X_val)

    val_acc = float(accuracy_score(y_val, val_preds))
    val_macro_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
    val_report_text = classification_report(
        y_val, val_preds, labels=CATEGORIES, digits=4, zero_division=0
    )
    val_report_dict = classification_report(
        y_val, val_preds, labels=CATEGORIES, output_dict=True, zero_division=0
    )

    save_dir = Path(models_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / ML_MODEL_PATH.name
    joblib.dump(pipeline, model_path)

    tfidf_vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)

    metrics = {
        "model_key": "logistic_regression",
        "model_name": "TF-IDF + Logistic Regression",
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_macro_f1, 4),
        "val_classification_report_text": val_report_text,
        "val_classification_report": val_report_dict,
        "val_predictions": [str(p) for p in val_preds],
        "val_max_probabilities": [round(float(p), 4) for p in np.max(val_probs, axis=1)],
        "tfidf_vocabulary_size": int(tfidf_vocab_size),
        "classes": [str(c) for c in pipeline.classes_],
        "artifact_path": str(model_path),
        "architecture_summary": (
            f"Scikit-learn Pipeline: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, "
            f"vocab_size={tfidf_vocab_size} fitted on train only) -> "
            f"LogisticRegression(C=2.0, solver='lbfgs', max_iter=1000, random_state={RANDOM_SEED})"
        ),
    }

    return pipeline, metrics
