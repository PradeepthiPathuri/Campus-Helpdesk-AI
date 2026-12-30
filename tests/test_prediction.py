"""Automated tests for data preparation, model artifacts, and the Smart Prediction Engine."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CATEGORIES, CATEGORY_TO_DEPARTMENT, DATA_PATH, MODELS_DIR, TEST_RESULTS_CSV
from src.data_preparation import load_dataset, run_data_quality_checks, split_dataset
from src.prediction import PredictionEngine

REQUIRED_QUERIES = [
    ("Technical", "My Python notebook keeps crashing whenever I run my code."),
    ("Attendance", "I attended yesterday's lecture but my attendance is showing absent."),
    ("Assessment", "Can I get an extension for submitting my assignment?"),
    ("Schedule", "What time is our next machine learning session?"),
    ("Mixed", "My notebook is not working and my assignment submission is tomorrow."),
    ("Very Short", "quiz"),
    ("Long Query", " ".join(["My Python notebook keeps crashing during lab execution and the kernel disconnects."] * 8)),
    ("Unknown Vocab", "xyzzyx quux blargle zorpflax"),
]


@pytest.fixture(scope="module")
def engine() -> PredictionEngine:
    return PredictionEngine(models_dir=MODELS_DIR)


def test_dataset_integrity_and_predefined_splits() -> None:
    df = load_dataset(DATA_PATH)
    report = run_data_quality_checks(df)
    assert report["rows"] == 240
    assert report["columns"] == 4
    assert sum(report["null_counts"].values()) == 0
    assert report["duplicate_rows"] == 0
    assert report["duplicate_exact_messages"] == 0
    assert sum(report["cross_split_overlaps"].values()) == 0

    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(df)
    assert len(X_train) == 160
    assert len(X_val) == 32
    assert len(X_test) == 48
    assert set(y_train.unique()) == set(CATEGORIES)


def test_missing_artifacts_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="python train.py"):
        PredictionEngine(models_dir=tmp_path)


def test_empty_and_whitespace_inputs_rejected(engine: PredictionEngine) -> None:
    with pytest.raises(ValueError):
        engine.predict("")
    with pytest.raises(ValueError):
        engine.predict("    \t\n   ")
    with pytest.raises(ValueError):
        engine.predict(None)  # type: ignore[arg-type]


def test_required_queries_and_record_actual_outputs(engine: PredictionEngine) -> None:
    """Run all required queries and record genuine model outputs without forcing labels."""
    rows = []
    for label, query in REQUIRED_QUERIES:
        res = engine.predict(query)
        assert res["predicted_category"] in CATEGORIES
        assert res["suggested_department"] == CATEGORY_TO_DEPARTMENT[res["predicted_category"]]
        assert 0.0 <= res["max_probability"] <= 1.0
        assert abs(sum(res["probabilities"].values()) - 1.0) < 0.02
        assert res["priority"] in {"Low", "Medium", "High", "Urgent"}
        assert "not calibrated" in res["probability_disclaimer"].lower()
        assert len(res["resolution_suggestions"]) >= 1
        assert res["explanation"]["method"]

        rows.append(
            {
                "test_case": label,
                "query": query,
                "selected_model": res["selected_model_name"],
                "predicted_category": res["predicted_category"],
                "suggested_department": res["suggested_department"],
                "max_probability": res["max_probability"],
                "manual_review_required": res["manual_review_required"],
                "possible_secondary_category": res["possible_secondary_category"] or "",
                "priority": res["priority"],
                "manual_review_reason": res["manual_review_reason"],
            }
        )

    # Also record empty & whitespace rejection test rows
    for label, bad_q in [("Empty Input", ""), ("Whitespace Input", "   ")]:
        rejected = False
        err_msg = ""
        try:
            engine.predict(bad_q)
        except ValueError as exc:
            rejected = True
            err_msg = str(exc)
        assert rejected
        rows.append(
            {
                "test_case": label,
                "query": repr(bad_q),
                "selected_model": engine.selected_model_name,
                "predicted_category": "REJECTED",
                "suggested_department": "N/A",
                "max_probability": 0.0,
                "manual_review_required": False,
                "possible_secondary_category": "",
                "priority": "N/A",
                "manual_review_reason": err_msg,
            }
        )

    TEST_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_RESULTS_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_mixed_query_detects_secondary_category_and_manual_review(engine: PredictionEngine) -> None:
    res = engine.predict("My notebook is not working and my assignment submission is tomorrow.")
    assert res["possible_secondary_category"] is not None
    assert res["manual_review_required"] is True


def test_unknown_vocabulary_handled_gracefully(engine: PredictionEngine) -> None:
    res = engine.predict("xyzzyx quux blargle zorpflax")
    assert res["predicted_category"] in CATEGORIES
    assert res["manual_review_required"] is True
    assert res["max_probability"] < 0.60


def test_configurable_manual_review_threshold(engine: PredictionEngine) -> None:
    q = "My Python notebook keeps crashing whenever I run my code."
    res_high_thresh = engine.predict(q, manual_review_threshold=0.99)
    assert res_high_thresh["manual_review_required"] is True
