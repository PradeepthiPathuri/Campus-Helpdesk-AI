"""Deep Learning model: Embedding + LSTM multiclass text classifier with training-only vocabulary."""

from __future__ import annotations

import json
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "campus_helpdesk_keras"))

from src.config import (
    CATEGORIES,
    DL_MODEL_PATH,
    LABEL_MAPPING_PATH,
    LSTM_BATCH_SIZE,
    LSTM_EMBEDDING_DIM,
    LSTM_EPOCHS,
    LSTM_MAX_LEN,
    LSTM_UNITS,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TRAINING_CURVES_PNG,
    VOCAB_PATH,
)

PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"
TOKEN_REGEX = re.compile(r"[a-z0-9']+")


def set_reproducible_seeds(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and TensorFlow random seeds."""
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def tokenize_text(text: str) -> List[str]:
    """Deterministically tokenize a student message into lowercase word tokens."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return TOKEN_REGEX.findall(text.lower())


def build_training_vocabulary(train_texts: Iterable[str]) -> Dict[str, int]:
    """Build a word-to-index vocabulary strictly from training messages."""
    word_counts: Dict[str, int] = {}
    for text in train_texts:
        for token in tokenize_text(text):
            word_counts[token] = word_counts.get(token, 0) + 1

    # Deterministic ordering: descending frequency, then alphabetical
    sorted_words = sorted(word_counts.items(), key=lambda item: (-item[1], item[0]))
    vocab: Dict[str, int] = {PAD_TOKEN: 0, OOV_TOKEN: 1}
    for idx, (word, _) in enumerate(sorted_words, start=2):
        vocab[word] = idx
    return vocab


def texts_to_padded_sequences(
    texts: Iterable[str],
    vocab: Dict[str, int],
    max_len: int = LSTM_MAX_LEN,
) -> np.ndarray:
    """Convert texts to integer sequences using training vocabulary, padded/truncated to max_len."""
    pad_id = vocab.get(PAD_TOKEN, 0)
    oov_id = vocab.get(OOV_TOKEN, 1)
    sequences = np.full((0, max_len), pad_id, dtype=np.int32)
    rows: List[List[int]] = []

    for text in texts:
        tokens = tokenize_text(text)
        ids = [vocab.get(tok, oov_id) for tok in tokens[:max_len]]
        if len(ids) < max_len:
            ids.extend([pad_id] * (max_len - len(ids)))
        rows.append(ids)

    if rows:
        sequences = np.asarray(rows, dtype=np.int32)
    return sequences


def create_label_mapping(categories: List[str] = CATEGORIES) -> Dict[str, Any]:
    """Create deterministic integer label mapping."""
    sorted_cats = sorted(categories)
    label_to_idx = {label: idx for idx, label in enumerate(sorted_cats)}
    idx_to_label = {str(idx): label for idx, label in enumerate(sorted_cats)}
    return {
        "categories": sorted_cats,
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
    }


def build_lstm_model(
    vocab_size: int,
    num_classes: int = len(CATEGORIES),
    max_len: int = LSTM_MAX_LEN,
    embedding_dim: int = LSTM_EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
) -> Any:
    """Build Embedding(32) -> LSTM(32) -> Dense(4, softmax) classifier."""
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(max_len,), dtype="int32", name="token_ids"),
            tf.keras.layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                mask_zero=True,
                name="embedding",
            ),
            tf.keras.layers.LSTM(units=lstm_units, name="lstm"),
            tf.keras.layers.Dense(units=num_classes, activation="softmax", name="output"),
        ],
        name="campus_helpdesk_lstm",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_curves(
    history_dict: Dict[str, List[float]],
    output_path: Path | str = TRAINING_CURVES_PNG,
) -> Path:
    """Generate and save training vs validation accuracy and loss curves."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history_dict["loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].plot(
        epochs,
        history_dict["accuracy"],
        marker="o",
        linewidth=2,
        color="#1E3A5F",
        label="Training Accuracy",
    )
    axes[0].plot(
        epochs,
        history_dict["val_accuracy"],
        marker="s",
        linewidth=2,
        color="#0F766E",
        label="Validation Accuracy",
    )
    axes[0].set_title("LSTM Training vs Validation Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xticks(epochs)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(frameon=True)

    axes[1].plot(
        epochs,
        history_dict["loss"],
        marker="o",
        linewidth=2,
        color="#1E3A5F",
        label="Training Loss",
    )
    axes[1].plot(
        epochs,
        history_dict["val_loss"],
        marker="s",
        linewidth=2,
        color="#DC2626",
        label="Validation Loss",
    )
    axes[1].set_title("LSTM Training vs Validation Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Cross-Entropy")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def train_lstm_model(
    X_train: pd.Series,
    y_train: pd.Series,
    X_val: pd.Series,
    y_val: pd.Series,
    models_dir: Path | str = MODELS_DIR,
    outputs_dir: Path | str = OUTPUTS_DIR,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Train the LSTM classifier using training-only vocabulary and predefined validation split."""
    set_reproducible_seeds(RANDOM_SEED)

    label_mapping = create_label_mapping(CATEGORIES)
    label_to_idx = label_mapping["label_to_idx"]
    idx_to_label = label_mapping["idx_to_label"]

    vocab = build_training_vocabulary(X_train)
    X_train_seq = texts_to_padded_sequences(X_train, vocab, max_len=LSTM_MAX_LEN)
    X_val_seq = texts_to_padded_sequences(X_val, vocab, max_len=LSTM_MAX_LEN)

    y_train_enc = np.asarray([label_to_idx[str(lbl)] for lbl in y_train], dtype=np.int32)
    y_val_enc = np.asarray([label_to_idx[str(lbl)] for lbl in y_val], dtype=np.int32)

    model = build_lstm_model(
        vocab_size=len(vocab),
        num_classes=len(CATEGORIES),
        max_len=LSTM_MAX_LEN,
        embedding_dim=LSTM_EMBEDDING_DIM,
        lstm_units=LSTM_UNITS,
    )

    history = model.fit(
        X_train_seq,
        y_train_enc,
        validation_data=(X_val_seq, y_val_enc),
        batch_size=LSTM_BATCH_SIZE,
        epochs=LSTM_EPOCHS,
        shuffle=True,
        verbose=1,
    )

    history_dict = {
        "accuracy": [round(float(v), 4) for v in history.history["accuracy"]],
        "val_accuracy": [round(float(v), 4) for v in history.history["val_accuracy"]],
        "loss": [round(float(v), 4) for v in history.history["loss"]],
        "val_loss": [round(float(v), 4) for v in history.history["val_loss"]],
    }

    val_probs = model.predict(X_val_seq, verbose=0)
    val_pred_ids = np.argmax(val_probs, axis=1)
    val_preds = [idx_to_label[str(int(idx))] for idx in val_pred_ids]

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
    model_path = save_dir / DL_MODEL_PATH.name
    vocab_path = save_dir / VOCAB_PATH.name
    label_path = save_dir / LABEL_MAPPING_PATH.name

    model.save(model_path)

    vocab_config = {
        "vocab": vocab,
        "vocab_size": len(vocab),
        "max_len": LSTM_MAX_LEN,
        "pad_token": PAD_TOKEN,
        "oov_token": OOV_TOKEN,
        "token_pattern": TOKEN_REGEX.pattern,
    }
    vocab_path.write_text(json.dumps(vocab_config, indent=2), encoding="utf-8")
    label_path.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")

    curves_path = plot_training_curves(
        history_dict, Path(outputs_dir) / TRAINING_CURVES_PNG.name
    )

    metrics = {
        "model_key": "lstm",
        "model_name": "Embedding + LSTM (32 units)",
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_macro_f1, 4),
        "final_train_accuracy": history_dict["accuracy"][-1],
        "final_train_loss": history_dict["loss"][-1],
        "final_val_loss": history_dict["val_loss"][-1],
        "history": history_dict,
        "val_classification_report_text": val_report_text,
        "val_classification_report": val_report_dict,
        "val_predictions": val_preds,
        "val_max_probabilities": [round(float(p), 4) for p in np.max(val_probs, axis=1)],
        "vocab_size": len(vocab),
        "max_len": LSTM_MAX_LEN,
        "artifact_path": str(model_path),
        "curves_path": str(curves_path),
        "architecture_summary": (
            f"Keras Sequential: Input(40) -> Embedding(vocab_size={len(vocab)}, output_dim={LSTM_EMBEDDING_DIM}, "
            f"mask_zero=True) -> LSTM({LSTM_UNITS}) -> Dense(4, activation='softmax') | "
            f"Adam, SparseCategoricalCrossentropy, batch_size={LSTM_BATCH_SIZE}, epochs={LSTM_EPOCHS}"
        ),
    }

    return model, vocab_config, label_mapping, metrics
