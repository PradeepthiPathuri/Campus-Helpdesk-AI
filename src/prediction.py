"""Smart Prediction Engine: inference, priority heuristics, multi-issue detection, duplicate search, and XAI."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    CATEGORIES,
    CATEGORY_TO_DEPARTMENT,
    DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    DEFAULT_MANUAL_REVIEW_THRESHOLD,
    DL_MODEL_PATH,
    LABEL_MAPPING_PATH,
    ML_MODEL_PATH,
    MODELS_DIR,
    PROBABILITY_DISCLAIMER,
    RESOLUTION_DISCLAIMER,
    RESOLUTION_SUGGESTIONS,
    SELECTED_MODEL_PATH,
    VOCAB_PATH,
)
from src.train_dl import OOV_TOKEN, PAD_TOKEN, texts_to_padded_sequences, tokenize_text

# Transparent rule-based keyword groups for priority & multi-issue heuristics
URGENT_PATTERNS = [
    (r"\b(urgent|asap|immediately|emergency|right now)\b", "Explicit urgency keyword"),
    (r"\b(locked out|cannot login|can't login|unable to login|cannot sign in|can't sign in)\b", "Account access blocked"),
    (r"\b(due today|deadline today|closes today|submission today|exam today|quiz today)\b", "Same-day academic deadline"),
    (r"\b(does not start|not switching on|won't turn on|system crashed during)\b", "Critical hardware/exam blocker"),
]

HIGH_PATTERNS = [
    (r"\b(tomorrow|deadline|due date|extension|overdue|submit|submission)\b", "Deadline or submission constraint"),
    (r"\b(crash|crashing|not working|not responding|disconnects|not loading|error|failed|cannot access|can't access|missing audio|microphone)\b", "Blocked technical/learning activity"),
    (r"\b(marked absent|showing absent|wrong attendance|zero marks|incorrect marks|missed the quiz)\b", "Academic record or grading discrepancy"),
]

MEDIUM_PATTERNS = [
    (r"\b(attendance|leave|late|absent|present|register)\b", "Attendance adjustment or verification"),
    (r"\b(assignment|quiz|project|assessment|grade|graded|marks|evaluation|rubric)\b", "Assessment inquiry"),
    (r"\b(schedule|timetable|reschedule|replacement|timing|venue|session|class|workshop|batch)\b", "Schedule coordination request"),
    (r"\b(portal|lms|jupyter|notebook|python|pip|laptop|desktop|video|wifi|network|login)\b", "Technical support inquiry"),
]

CATEGORY_KEYWORDS = {
    "Technical": {
        "notebook", "python", "jupyter", "kernel", "crash", "crashing", "error", "lms",
        "portal", "login", "password", "credentials", "pip", "install", "installation",
        "desktop", "computer", "laptop", "disk", "storage", "microphone", "audio",
        "video", "playback", "wifi", "internet", "network", "loading", "responding",
        "code", "environment", "disconnects", "working", "screen", "software", "app",
    },
    "Attendance": {
        "attendance", "absent", "present", "presence", "leave", "late", "arrival",
        "register", "attended", "miss", "missed", "medical", "family", "percentage",
        "excused", "excuse", "roll",
    },
    "Assessment": {
        "assignment", "assessment", "quiz", "exam", "test", "marks", "grade", "graded",
        "grading", "extension", "deadline", "due", "submission", "submit", "submitting",
        "evaluation", "evaluated", "rubric", "project", "score", "attempt", "solution",
        "upload", "uploaded", "result", "recheck",
    },
    "Schedule": {
        "schedule", "scheduled", "timetable", "time", "timing", "timings", "date",
        "venue", "room", "location", "slot", "next", "tomorrow", "holiday", "reschedule",
        "replacement", "moving", "virtual", "virtually", "campus", "mode", "trainer",
        "workshop", "batch", "session", "calendar",
    },
}


def detect_priority(message: str) -> Tuple[str, str]:
    """Transparent rule-based priority detection (not a trained model)."""
    text = message.lower()

    urgent_hits = [reason for pat, reason in URGENT_PATTERNS if re.search(pat, text)]
    if urgent_hits:
        return (
            "Urgent",
            f"Rule-based heuristic (not trained): {', '.join(dict.fromkeys(urgent_hits))}.",
        )

    high_hits = [reason for pat, reason in HIGH_PATTERNS if re.search(pat, text)]
    if len(high_hits) >= 2:
        return (
            "Urgent",
            f"Rule-based heuristic (not trained): multiple high-impact signals ({', '.join(dict.fromkeys(high_hits))}).",
        )
    if high_hits:
        return (
            "High",
            f"Rule-based heuristic (not trained): {', '.join(dict.fromkeys(high_hits))}.",
        )

    med_hits = [reason for pat, reason in MEDIUM_PATTERNS if re.search(pat, text)]
    if med_hits:
        return (
            "Medium",
            f"Rule-based heuristic (not trained): {', '.join(dict.fromkeys(med_hits))}.",
        )

    return (
        "Low",
        "Rule-based heuristic (not trained): general inquiry with no explicit urgency, deadline, or blocker keywords.",
    )


def detect_multi_issue(
    message: str, probabilities: Dict[str, float]
) -> Dict[str, Any]:
    """Heuristic multi-issue / mixed-category detector (not a trained multilabel classifier)."""
    tokens = set(tokenize_text(message))
    keyword_hits: Dict[str, List[str]] = {}
    for cat, kw_set in CATEGORY_KEYWORDS.items():
        matched = sorted(tokens & kw_set)
        if matched:
            keyword_hits[cat] = matched

    sorted_probs = sorted(probabilities.items(), key=lambda kv: -kv[1])
    top1_cat, top1_prob = sorted_probs[0]
    top2_cat, top2_prob = sorted_probs[1]
    prob_margin = round(float(top1_prob - top2_prob), 4)

    # Secondary category candidates with keyword evidence outside top1
    other_kw_cats = [
        (cat, hits)
        for cat, hits in keyword_hits.items()
        if cat != top1_cat and len(hits) >= 1
    ]
    # Sort other keyword categories by model probability descending, then keyword count
    other_kw_cats.sort(
        key=lambda item: (probabilities.get(item[0], 0.0), len(item[1])), reverse=True
    )

    secondary_category: Optional[str] = None
    is_ambiguous = False
    reasons: List[str] = []

    # Case 1: Strong mixed-category keyword evidence (at least 2 distinct categories present)
    if other_kw_cats:
        best_other_cat, best_other_hits = other_kw_cats[0]
        other_prob = probabilities.get(best_other_cat, 0.0)
        top1_has_kw = len(keyword_hits.get(top1_cat, [])) >= 1
        # Flag if the secondary category has clear keywords + either >=2 keywords or non-trivial model probability
        if (top1_has_kw and (len(best_other_hits) >= 2 or other_prob >= 0.12)) or (
            other_prob >= 0.18
        ):
            secondary_category = best_other_cat
            reasons.append(
                f"Keyword evidence for {best_other_cat} ({', '.join(best_other_hits[:4])}) "
                f"with model probability {other_prob:.2f}"
            )
            if other_prob >= 0.20 or prob_margin <= 0.35 or (top1_has_kw and len(best_other_hits) >= 2):
                is_ambiguous = True

    # Case 2: Close top-two model probabilities even without explicit secondary keywords
    if secondary_category is None and top2_prob >= 0.25 and prob_margin <= 0.25:
        secondary_category = top2_cat
        is_ambiguous = True
        reasons.append(
            f"Close top-two probabilities ({top1_cat}: {top1_prob:.2f} vs {top2_cat}: {top2_prob:.2f}, margin={prob_margin:.2f})"
        )

    # Also mark ambiguous if margin is very narrow
    if prob_margin < 0.15:
        is_ambiguous = True
        if not any("Close top-two" in r for r in reasons):
            reasons.append(f"Narrow top-two probability margin ({prob_margin:.2f})")

    return {
        "possible_secondary_category": secondary_category,
        "is_ambiguous": is_ambiguous,
        "probability_margin": prob_margin,
        "keyword_evidence": keyword_hits,
        "heuristic_note": (
            "Heuristic multi-issue check (not a trained multilabel classifier): "
            + ("; ".join(reasons) if reasons else "No strong secondary category detected.")
        ),
    }


def find_similar_tickets(
    query: str,
    existing_tickets: List[Dict[str, Any]],
    similarity_threshold: float = DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Compare a new query against previously submitted tickets using TF-IDF cosine similarity."""
    if not existing_tickets:
        return {
            "has_warning": False,
            "matches": [],
            "message": "No previously submitted tickets to compare against.",
        }

    corpus = [str(t.get("message", "")) for t in existing_tickets]
    try:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z0-9']+\b",
        )
        tfidf_matrix = vectorizer.fit_transform(corpus + [query])
        query_vec = tfidf_matrix[-1]
        ticket_vecs = tfidf_matrix[:-1]
        sims = cosine_similarity(query_vec, ticket_vecs).flatten()
    except ValueError:
        return {
            "has_warning": False,
            "matches": [],
            "message": "Query contains no comparable lexical tokens for similarity matching.",
        }

    scored = sorted(
        enumerate(sims), key=lambda pair: float(pair[1]), reverse=True
    )
    matches = []
    for idx, score in scored[:top_k]:
        score_f = round(float(score), 4)
        if score_f >= similarity_threshold:
            t = existing_tickets[idx]
            matches.append(
                {
                    "ticket_id": t["ticket_id"],
                    "similarity_score": score_f,
                    "status": t["status"],
                    "final_category": t["final_category"],
                    "message": t["message"],
                }
            )

    if matches:
        top = matches[0]
        warning_text = (
            f"Potential duplicate detected: similar to {top['ticket_id']} "
            f"(cosine similarity: {top['similarity_score']:.2f}, status: {top['status']}). "
            "Tickets are not automatically merged or deleted."
        )
        return {
            "has_warning": True,
            "matches": matches,
            "message": warning_text,
        }

    return {
        "has_warning": False,
        "matches": [],
        "message": f"No similar existing tickets found above similarity threshold {similarity_threshold:.2f}.",
    }


class PredictionEngine:
    """Loads saved ML/DL artifacts and provides end-to-end ticket analysis."""

    def __init__(self, models_dir: Path | str = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.metadata: Dict[str, Any] = {}
        self.selected_model_key: str = ""
        self.selected_model_name: str = ""
        self.ml_pipeline: Any = None
        self.dl_model: Any = None
        self.vocab_config: Dict[str, Any] = {}
        self.label_mapping: Dict[str, Any] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        selected_path = self.models_dir / SELECTED_MODEL_PATH.name
        if not selected_path.exists():
            raise RuntimeError(
                f"Required model artifact missing: {selected_path}. "
                "Please run `python train.py` first to train and save the models."
            )

        self.metadata = json.loads(selected_path.read_text(encoding="utf-8"))
        self.selected_model_key = self.metadata["selected_model_key"]
        self.selected_model_name = self.metadata["selected_model_name"]

        if self.selected_model_key == "logistic_regression":
            ml_path = self.models_dir / ML_MODEL_PATH.name
            if not ml_path.exists():
                raise RuntimeError(
                    f"Missing ML pipeline artifact: {ml_path}. Run `python train.py` to generate it."
                )
            self.ml_pipeline = joblib.load(ml_path)
        elif self.selected_model_key == "lstm":
            dl_path = self.models_dir / DL_MODEL_PATH.name
            vocab_path = self.models_dir / VOCAB_PATH.name
            label_path = self.models_dir / LABEL_MAPPING_PATH.name
            for req in (dl_path, vocab_path, label_path):
                if not req.exists():
                    raise RuntimeError(
                        f"Missing LSTM artifact: {req}. Run `python train.py` to generate it."
                    )
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            import tempfile
            os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "campus_helpdesk_keras"))
            import tensorflow as tf

            self.dl_model = tf.keras.models.load_model(dl_path)
            self.vocab_config = json.loads(vocab_path.read_text(encoding="utf-8"))
            self.label_mapping = json.loads(label_path.read_text(encoding="utf-8"))
        else:
            raise RuntimeError(
                f"Unknown selected_model_key '{self.selected_model_key}' in {selected_path}."
            )

    def _predict_probabilities(self, message: str) -> Tuple[str, Dict[str, float]]:
        if self.selected_model_key == "logistic_regression":
            probs_arr = self.ml_pipeline.predict_proba([message])[0]
            classes = [str(c) for c in self.ml_pipeline.classes_]
            probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs_arr)}
        else:
            seq = texts_to_padded_sequences(
                [message],
                self.vocab_config["vocab"],
                max_len=int(self.vocab_config["max_len"]),
            )
            probs_arr = self.dl_model.predict(seq, verbose=0)[0]
            idx_to_label = self.label_mapping["idx_to_label"]
            probs = {
                idx_to_label[str(idx)]: round(float(p), 4)
                for idx, p in enumerate(probs_arr)
            }

        # Ensure deterministic key order across all four categories
        ordered_probs = {cat: probs.get(cat, 0.0) for cat in CATEGORIES}
        predicted_category = max(ordered_probs.items(), key=lambda kv: kv[1])[0]
        return predicted_category, ordered_probs

    def _explain_prediction(
        self, message: str, predicted_category: str
    ) -> Dict[str, Any]:
        """Generate model-faithful explanation (LR coefficients OR LSTM token masking sensitivity)."""
        if self.selected_model_key == "logistic_regression":
            vectorizer = self.ml_pipeline.named_steps["tfidf"]
            clf = self.ml_pipeline.named_steps["clf"]
            classes = [str(c) for c in clf.classes_]
            class_idx = classes.index(predicted_category)

            vec = vectorizer.transform([message])
            feature_names = vectorizer.get_feature_names_out()
            coefs = clf.coef_[class_idx]

            contributions = []
            for col_idx, tfidf_val in zip(vec.indices, vec.data):
                contrib = float(tfidf_val * coefs[col_idx])
                if contrib > 0:
                    contributions.append(
                        {
                            "feature": str(feature_names[col_idx]),
                            "contribution": round(contrib, 4),
                            "tfidf": round(float(tfidf_val), 4),
                            "weight": round(float(coefs[col_idx]), 4),
                        }
                    )
            contributions.sort(key=lambda item: -item["contribution"])
            top_features = contributions[:6]

            if top_features:
                feat_str = ", ".join(
                    f"'{f['feature']}' (+{f['contribution']:.3f})" for f in top_features
                )
                summary = (
                    f"Top positive TF-IDF + Logistic Regression feature contributions toward "
                    f"{predicted_category}: {feat_str}."
                )
            else:
                summary = (
                    "No positively weighted training vocabulary terms were matched in this query "
                    "(possible out-of-vocabulary wording); prediction relies primarily on class intercept."
                )

            return {
                "method": "TF-IDF x Logistic Regression Class Coefficients",
                "top_features": top_features,
                "summary": summary,
            }

        # LSTM: input-token masking sensitivity (never use LR explanation for LSTM!)
        vocab = self.vocab_config["vocab"]
        max_len = int(self.vocab_config["max_len"])
        oov_id = vocab.get(OOV_TOKEN, 1)
        pad_id = vocab.get(PAD_TOKEN, 0)
        label_to_idx = self.label_mapping["label_to_idx"]
        target_idx = int(label_to_idx[predicted_category])

        tokens = tokenize_text(message)[:max_len]
        base_seq = texts_to_padded_sequences([message], vocab, max_len=max_len)
        base_prob = float(self.dl_model.predict(base_seq, verbose=0)[0][target_idx])

        unique_tokens = list(dict.fromkeys(tokens))
        sensitivities = []
        if unique_tokens:
            masked_batch = []
            for tok in unique_tokens:
                masked_ids = [
                    oov_id if t == tok else vocab.get(t, oov_id) for t in tokens
                ]
                if len(masked_ids) < max_len:
                    masked_ids.extend([pad_id] * (max_len - len(masked_ids)))
                masked_batch.append(masked_ids)

            masked_probs = self.dl_model.predict(
                np.asarray(masked_batch, dtype=np.int32), verbose=0
            )
            for tok, m_prob in zip(unique_tokens, masked_probs):
                drop = float(base_prob - m_prob[target_idx])
                if drop > 0:
                    sensitivities.append(
                        {"feature": tok, "contribution": round(drop, 4)}
                    )

        sensitivities.sort(key=lambda item: -item["contribution"])
        top_tokens = sensitivities[:6]
        if top_tokens:
            tok_str = ", ".join(
                f"'{t['feature']}' (Δp={t['contribution']:+.3f})" for t in top_tokens
            )
            summary = (
                f"LSTM input-token masking sensitivity (probability drop when masked to <OOV>) "
                f"for {predicted_category}: {tok_str}."
            )
        else:
            summary = (
                "No individual token produced a positive probability drop when masked "
                "(query may consist mainly of out-of-vocabulary words)."
            )

        return {
            "method": "LSTM Input-Token Masking Sensitivity",
            "top_features": top_tokens,
            "summary": summary,
        }

    def predict(
        self,
        message: str,
        manual_review_threshold: float = DEFAULT_MANUAL_REVIEW_THRESHOLD,
        existing_tickets: Optional[List[Dict[str, Any]]] = None,
        duplicate_threshold: float = DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    ) -> Dict[str, Any]:
        """Validate and analyze a natural-language student query."""
        if message is None or not isinstance(message, str) or not message.strip():
            raise ValueError(
                "Empty or whitespace-only query is not allowed. Please enter a student message."
            )

        cleaned_input = message.strip()
        predicted_category, probabilities = self._predict_probabilities(cleaned_input)
        max_prob = float(probabilities[predicted_category])
        suggested_department = CATEGORY_TO_DEPARTMENT[predicted_category]

        priority, priority_reason = detect_priority(cleaned_input)
        multi_issue = detect_multi_issue(cleaned_input, probabilities)
        explanation = self._explain_prediction(cleaned_input, predicted_category)
        duplicate_check = find_similar_tickets(
            cleaned_input,
            existing_tickets or [],
            similarity_threshold=duplicate_threshold,
        )

        # Manual review logic: low max probability OR ambiguous multi-issue ticket
        review_reasons: List[str] = []
        if max_prob < manual_review_threshold:
            review_reasons.append(
                f"Maximum model probability ({max_prob:.2f}) is below manual-review threshold ({manual_review_threshold:.2f})."
            )
        if multi_issue["is_ambiguous"]:
            sec = multi_issue["possible_secondary_category"]
            if sec:
                review_reasons.append(
                    f"Possible mixed-category query ({predicted_category} + {sec}); staff verification recommended."
                )
            else:
                review_reasons.append(
                    f"Close top-two probabilities (margin {multi_issue['probability_margin']:.2f}); staff verification recommended."
                )

        manual_review_required = len(review_reasons) > 0
        manual_review_reason = (
            " ".join(review_reasons)
            if manual_review_required
            else f"Max score ({max_prob:.2f}) meets threshold (>= {manual_review_threshold:.2f}) with no ambiguity flags."
        )

        suggestions = list(RESOLUTION_SUGGESTIONS.get(predicted_category, []))
        sec_cat = multi_issue["possible_secondary_category"]
        secondary_suggestions = (
            list(RESOLUTION_SUGGESTIONS.get(sec_cat, [])) if sec_cat else []
        )

        return {
            "normalized_input": cleaned_input,
            "predicted_category": predicted_category,
            "suggested_department": suggested_department,
            "max_probability": round(max_prob, 4),
            "probabilities": probabilities,
            "selected_model_key": self.selected_model_key,
            "selected_model_name": self.selected_model_name,
            "priority": priority,
            "priority_reason": priority_reason,
            "manual_review_required": manual_review_required,
            "manual_review_threshold": round(float(manual_review_threshold), 2),
            "manual_review_reason": manual_review_reason,
            "possible_secondary_category": sec_cat,
            "multi_issue_details": multi_issue,
            "explanation": explanation,
            "resolution_suggestions": suggestions,
            "secondary_resolution_suggestions": secondary_suggestions,
            "resolution_disclaimer": RESOLUTION_DISCLAIMER,
            "probability_disclaimer": PROBABILITY_DISCLAIMER,
            "duplicate_check": duplicate_check,
        }
