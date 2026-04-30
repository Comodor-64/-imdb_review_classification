# -*- coding: utf-8 -*-
"""Bilingual Streamlit interface for the trained IMDB sentiment models."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pickle
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "saved_models"
PICKLE_DIR = BASE_DIR / "tokenized_data"
PLOT_DIR = BASE_DIR / "plots"

MAX_FEATURES = 20_000
IMDB_MAXLEN = 150
HARRIER_MAXLEN = 128
HARRIER_MODEL = "microsoft/harrier-oss-v1-0.6b"

MODEL_FILES = {
    "bilstm": SAVE_DIR / "bilstm_attention_best.keras",
    "harrier_bilstm": SAVE_DIR / "harrier_bilstm_best.keras",
    "lgbm": SAVE_DIR / "harrier_lgbm_best.pkl",
}

PICKLE_FILES = {
    "harrier_test_tokens": PICKLE_DIR / "harrier_test_tokens.pkl",
    "harrier_test_embeddings": PICKLE_DIR / "harrier_test_embeddings.pkl",
}

MODEL_NAMES = {
    "bilstm": "BiLSTM + Attention",
    "harrier_bilstm": "Harrier BiLSTM",
    "lgbm": "Harrier + LightGBM",
}

COLAB_RESULTS = {
    "bilstm": {"test_accuracy": 0.8695, "test_loss": 0.3169, "best_epoch": 2},
    "harrier_bilstm": {"test_accuracy": 0.8060, "test_loss": 0.4791, "best_epoch": 4},
    "lgbm": {"test_accuracy": 0.8890, "val_accuracy": 0.9020, "best_trial": 17},
}

PALETTE = {
    "ink": "#E5E7EB",
    "muted": "#9CA3AF",
    "line": "#263244",
    "panel": "#111827",
    "panel_soft": "#172033",
    "canvas": "#080D18",
    "teal": "#2DD4BF",
    "indigo": "#818CF8",
    "coral": "#FB7185",
    "amber": "#FBBF24",
    "green": "#34D399",
    "red": "#F87171",
}

st.set_page_config(
    page_title="IMDB Sentiment Models",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def t(tr: str, en: str) -> str:
    return tr if st.session_state.get("lang", "tr") == "tr" else en


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def metric_text(value: float) -> str:
    return "N/A" if pd.isna(value) else f"{value:.4f}"


def label_from_prob(probability: float) -> str:
    return t("Pozitif", "Positive") if probability >= 0.5 else t("Negatif", "Negative")


def confidence_from_prob(probability: float) -> float:
    return probability if probability >= 0.5 else 1.0 - probability


def file_status(path: Path) -> str:
    if not path.exists():
        return t("Eksik", "Missing")
    size_mb = path.stat().st_size / (1024 * 1024)
    return t(f"Var ({size_mb:.1f} MB)", f"Found ({size_mb:.1f} MB)")


def apply_page_style() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {PALETTE["canvas"]};
            color: {PALETTE["ink"]};
        }}
        .block-container {{
            max-width: 1280px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }}
        section[data-testid="stSidebar"] {{
            background: #0B1220;
            border-right: 1px solid {PALETTE["line"]};
        }}
        [data-testid="stHeader"] {{
            background: rgba(8, 13, 24, 0.88);
        }}
        h1, h2, h3 {{
            color: {PALETTE["ink"]};
            letter-spacing: 0;
        }}
        p, label, span, div {{
            color: inherit;
        }}
        div[data-testid="stMetric"] {{
            background: {PALETTE["panel"]};
            border: 1px solid {PALETTE["line"]};
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }}
        .model-card {{
            background: {PALETTE["panel"]};
            border: 1px solid {PALETTE["line"]};
            border-radius: 8px;
            padding: 1rem;
            min-height: 156px;
        }}
        .model-card h3 {{
            font-size: 1.05rem;
            margin: 0 0 .55rem 0;
        }}
        .model-card p {{
            color: {PALETTE["muted"]};
            font-size: .92rem;
            line-height: 1.45;
            margin: .35rem 0 0 0;
        }}
        .status-pill {{
            display: inline-block;
            border-radius: 999px;
            padding: .18rem .58rem;
            font-size: .78rem;
            font-weight: 650;
            border: 1px solid {PALETTE["line"]};
            background: {PALETTE["panel_soft"]};
            color: {PALETTE["muted"]};
        }}
        .verdict {{
            display: inline-block;
            border-radius: 999px;
            padding: .2rem .7rem;
            font-size: .82rem;
            font-weight: 700;
        }}
        .verdict-pos {{
            background: rgba(52, 211, 153, .14);
            color: {PALETTE["green"]};
        }}
        .verdict-neg {{
            background: rgba(248, 113, 113, .14);
            color: {PALETTE["red"]};
        }}
        .small-note {{
            color: {PALETTE["muted"]};
            font-size: .9rem;
            line-height: 1.55;
        }}
        .section-band {{
            background: {PALETTE["panel"]};
            border: 1px solid {PALETTE["line"]};
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
        }}
        .score-card {{
            background: {PALETTE["panel"]};
            border: 1px solid {PALETTE["line"]};
            border-radius: 8px;
            padding: .85rem 1rem;
            min-height: 92px;
            overflow-wrap: anywhere;
        }}
        .score-label {{
            color: {PALETTE["muted"]};
            font-size: .78rem;
            margin-bottom: .25rem;
        }}
        .score-value {{
            color: {PALETTE["ink"]};
            font-size: 1.18rem;
            font-weight: 750;
            line-height: 1.25;
        }}
        .stButton > button {{
            border-radius: 8px;
            font-weight: 700;
        }}
        .stDataFrame {{
            border: 1px solid {PALETTE["line"]};
            border-radius: 8px;
        }}
        input, textarea, [data-baseweb="select"] > div {{
            background-color: {PALETTE["panel"]} !important;
            color: {PALETTE["ink"]} !important;
            border-color: {PALETTE["line"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def attention_class():
    import tensorflow as tf
    from keras.layers import Dense, Layer

    class BahdanauAttention(Layer):
        def __init__(self, units: int = 32, **kwargs):
            super().__init__(**kwargs)
            self.units = units
            self.W = Dense(units)
            self.V = Dense(1)

        def call(self, enc_out):
            score = self.V(tf.nn.tanh(self.W(enc_out)))
            weights = tf.nn.softmax(score, axis=1)
            return tf.reduce_sum(weights * enc_out, axis=1)

        def get_config(self):
            config = super().get_config()
            config.update({"units": self.units})
            return config

    return BahdanauAttention


@st.cache_resource(show_spinner=False)
def load_keras_model(path: str):
    from keras.models import load_model

    return load_model(
        path,
        custom_objects={"BahdanauAttention": attention_class()},
        compile=False,
    )


@st.cache_resource(show_spinner=False)
def load_lgbm_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_imdb_word_index() -> Dict[str, int]:
    from keras.datasets import imdb

    return imdb.get_word_index()


@st.cache_resource(show_spinner=False)
def load_harrier_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(HARRIER_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@st.cache_resource(show_spinner=True)
def load_harrier_encoder_cpu():
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(HARRIER_MODEL, torch_dtype=torch.float32)
    model.to("cpu")
    model.eval()
    return model


@st.cache_data(show_spinner=False)
def load_imdb_test_sequences() -> Tuple[np.ndarray, np.ndarray]:
    from keras.datasets import imdb
    from keras.utils import pad_sequences

    (_, _), (x_test_raw, y_test) = imdb.load_data(num_words=MAX_FEATURES)
    x_test = pad_sequences(
        x_test_raw,
        maxlen=IMDB_MAXLEN,
        padding="pre",
        truncating="pre",
    )
    return np.asarray(x_test, dtype=np.int32), np.asarray(y_test, dtype=np.int32)


@st.cache_data(show_spinner=False)
def load_pickle_array(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def tokenize_for_imdb_model(text: str) -> np.ndarray:
    from keras.utils import pad_sequences

    word_index = load_imdb_word_index()
    words = re.findall(r"[a-zA-Z0-9']+", text.lower())
    sequence: List[int] = [1]
    for word in words:
        raw_id = word_index.get(word)
        if raw_id is None:
            sequence.append(2)
            continue
        shifted_id = raw_id + 3
        sequence.append(shifted_id if shifted_id < MAX_FEATURES else 2)

    if len(sequence) == 1:
        sequence.append(2)

    return pad_sequences(
        [sequence],
        maxlen=IMDB_MAXLEN,
        padding="pre",
        truncating="pre",
    )


def tokenize_for_harrier_bilstm(texts: Iterable[str]) -> np.ndarray:
    tokenizer = load_harrier_tokenizer()
    encoded = tokenizer(
        list(texts),
        max_length=HARRIER_MAXLEN,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    return encoded["input_ids"]


def keras_embedding_input_dim(model) -> int | None:
    for layer in model.layers:
        if layer.__class__.__name__ == "Embedding":
            input_dim = getattr(layer, "input_dim", None)
            if input_dim is not None:
                return int(input_dim)
            weights = layer.get_weights()
            if weights:
                return int(weights[0].shape[0])
    return None


def sanitize_token_ids_for_embedding(input_ids: np.ndarray, model) -> np.ndarray:
    """Keep tokenizer IDs inside the saved Keras embedding table range."""
    input_dim = keras_embedding_input_dim(model)
    tokens = np.asarray(input_ids, dtype=np.int32)
    if input_dim is None:
        return tokens

    if tokens.size == 0:
        return tokens

    max_valid_id = input_dim - 1
    if tokens.min() >= 0 and tokens.max() <= max_valid_id:
        return tokens

    clipped = tokens.copy()
    np.clip(clipped, 0, max_valid_id, out=clipped)
    return clipped


def extract_harrier_embedding_cpu(text: str) -> np.ndarray:
    import torch

    tokenizer = load_harrier_tokenizer()
    encoder = load_harrier_encoder_cpu()
    encoded = tokenizer(
        [text],
        max_length=HARRIER_MAXLEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to("cpu")
    attention_mask = encoded["attention_mask"].to("cpu")

    with torch.inference_mode():
        output = encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    return pooled.cpu().numpy().astype(np.float32)


def positive_probability_lgbm(model, features: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(features)
    classes = getattr(model, "classes_", np.array([0, 1]))
    if 1 in classes:
        positive_index = int(np.where(classes == 1)[0][0])
    else:
        positive_index = 1
    return np.asarray(probabilities[:, positive_index], dtype=np.float32)


def metric_bundle(y_true: np.ndarray, probabilities: np.ndarray) -> Dict[str, object]:
    predictions = (probabilities >= 0.5).astype(np.int32)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        average="binary",
        zero_division=0,
    )
    try:
        auc = roc_auc_score(y_true, probabilities)
    except ValueError:
        auc = np.nan

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "cm": confusion_matrix(y_true, predictions, labels=[0, 1]),
        "predictions": predictions,
        "sample_size": int(len(y_true)),
        "actual_positive": int(np.sum(y_true == 1)),
        "predicted_positive": int(np.sum(predictions == 1)),
    }


def balanced_sample_indices(labels: np.ndarray, sample_size: int) -> np.ndarray:
    labels = np.asarray(labels)
    n = min(int(sample_size), len(labels))
    if n >= len(labels):
        return np.arange(len(labels), dtype=np.int32)

    negative = np.where(labels == 0)[0]
    positive = np.where(labels == 1)[0]
    if len(negative) == 0 or len(positive) == 0:
        return np.arange(n, dtype=np.int32)

    neg_count = min(len(negative), n // 2 + n % 2)
    pos_count = min(len(positive), n - neg_count)

    if neg_count + pos_count < n:
        remaining_pool = positive if pos_count < len(positive) else negative
        extra = remaining_pool[: n - (neg_count + pos_count)]
    else:
        extra = np.array([], dtype=np.int32)

    selected: List[int] = []
    for i in range(max(neg_count, pos_count)):
        if i < neg_count:
            selected.append(int(negative[i]))
        if i < pos_count:
            selected.append(int(positive[i]))

    if extra.size:
        selected.extend(int(x) for x in extra)

    return np.asarray(selected[:n], dtype=np.int32)


@st.cache_data(show_spinner=False)
def compute_test_predictions(sample_size: int) -> Dict[str, Dict[str, object]]:
    results: Dict[str, Dict[str, object]] = {}

    x_imdb, y_imdb = load_imdb_test_sequences()
    harrier_tokens_pack = load_pickle_array(str(PICKLE_FILES["harrier_test_tokens"]))
    x_harrier = np.asarray(harrier_tokens_pack["input_ids"], dtype=np.int32)
    y_harrier = np.asarray(harrier_tokens_pack["labels"], dtype=np.int32)
    harrier_embeddings = np.asarray(
        load_pickle_array(str(PICKLE_FILES["harrier_test_embeddings"])),
        dtype=np.float32,
    )

    n = min(sample_size, len(y_imdb), len(y_harrier), len(harrier_embeddings))
    idx_imdb = balanced_sample_indices(y_imdb, n)
    idx_harrier = balanced_sample_indices(y_harrier, n)

    bilstm = load_keras_model(str(MODEL_FILES["bilstm"]))
    p_bilstm = bilstm.predict(x_imdb[idx_imdb], batch_size=512, verbose=0).reshape(-1)
    results["bilstm"] = {
        "indices": idx_imdb,
        "labels": y_imdb[idx_imdb],
        "probabilities": p_bilstm,
        "metrics": metric_bundle(y_imdb[idx_imdb], p_bilstm),
    }

    harrier_bilstm = load_keras_model(str(MODEL_FILES["harrier_bilstm"]))
    x_harrier_safe = sanitize_token_ids_for_embedding(x_harrier[idx_harrier], harrier_bilstm)
    p_harrier = harrier_bilstm.predict(x_harrier_safe, batch_size=512, verbose=0).reshape(-1)
    results["harrier_bilstm"] = {
        "indices": idx_harrier,
        "labels": y_harrier[idx_harrier],
        "probabilities": p_harrier,
        "metrics": metric_bundle(y_harrier[idx_harrier], p_harrier),
    }

    lgbm = load_lgbm_model(str(MODEL_FILES["lgbm"]))
    p_lgbm = positive_probability_lgbm(lgbm, harrier_embeddings[idx_harrier])
    results["lgbm"] = {
        "indices": idx_harrier,
        "labels": y_harrier[idx_harrier],
        "probabilities": p_lgbm,
        "metrics": metric_bundle(y_harrier[idx_harrier], p_lgbm),
    }

    return results


def predict_single_review(text: str) -> Tuple[pd.DataFrame, List[str]]:
    rows: List[Dict[str, object]] = []
    errors: List[str] = []

    try:
        model = load_keras_model(str(MODEL_FILES["bilstm"]))
        tokens = tokenize_for_imdb_model(text)
        probability = float(model.predict(tokens, verbose=0)[0][0])
        rows.append({"model": MODEL_NAMES["bilstm"], "probability": probability})
    except Exception as exc:
        errors.append(f"{MODEL_NAMES['bilstm']}: {exc}")

    try:
        model = load_keras_model(str(MODEL_FILES["harrier_bilstm"]))
        tokens = tokenize_for_harrier_bilstm([text])
        tokens = sanitize_token_ids_for_embedding(tokens, model)
        probability = float(model.predict(tokens, verbose=0)[0][0])
        rows.append({"model": MODEL_NAMES["harrier_bilstm"], "probability": probability})
    except Exception as exc:
        errors.append(f"{MODEL_NAMES['harrier_bilstm']}: {exc}")

    try:
        model = load_lgbm_model(str(MODEL_FILES["lgbm"]))
        embedding = extract_harrier_embedding_cpu(text)
        probability = float(positive_probability_lgbm(model, embedding)[0])
        rows.append({"model": MODEL_NAMES["lgbm"], "probability": probability})
    except Exception as exc:
        errors.append(f"{MODEL_NAMES['lgbm']}: {exc}")

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["label"] = frame["probability"].apply(label_from_prob)
        frame["confidence"] = frame["probability"].apply(confidence_from_prob)
    return frame, errors


def plot_confusion(cm: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(3.7, 3.2))
    fig.patch.set_facecolor(PALETTE["panel"])
    ax.set_facecolor(PALETTE["panel_soft"])
    ax.imshow(cm, cmap="viridis")
    ax.set_title(title, fontsize=10, color=PALETTE["ink"])
    ax.set_xlabel(t("Tahmin", "Prediction"), color=PALETTE["ink"])
    ax.set_ylabel(t("Gerçek", "Actual"), color=PALETTE["ink"])
    ax.set_xticks([0, 1], [t("Negatif", "Negative"), t("Pozitif", "Positive")])
    ax.set_yticks([0, 1], [t("Negatif", "Negative"), t("Pozitif", "Positive")])
    ax.tick_params(colors=PALETTE["muted"])
    max_value = max(int(cm.max()), 1)
    for row in range(2):
        for col in range(2):
            color = "#050816" if cm[row, col] > max_value * 0.62 else "#F9FAFB"
            ax.text(col, row, int(cm[row, col]), ha="center", va="center", color=color, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color(PALETTE["line"])
    plt.tight_layout()
    return fig


def plot_probability_bars(frame: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    fig.patch.set_facecolor(PALETTE["panel"])
    ax.set_facecolor(PALETTE["panel_soft"])
    colors = [PALETTE["green"] if p >= 0.5 else PALETTE["red"] for p in frame["probability"]]
    ax.barh(frame["model"], frame["probability"], color=colors, height=0.42)
    ax.axvline(0.5, color=PALETTE["amber"], linestyle="--", linewidth=1.4)
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(positive)", color=PALETTE["ink"])
    ax.set_title(title, color=PALETTE["ink"], fontsize=11)
    ax.grid(axis="x", color=PALETTE["line"], linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=PALETTE["muted"])
    ax.tick_params(axis="y", colors=PALETTE["ink"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for index, probability in enumerate(frame["probability"]):
        ax.text(min(probability + 0.02, 0.96), index, f"{probability:.4f}", va="center", color=PALETTE["ink"])
    plt.tight_layout()
    return fig


def model_result_card(name: str, probability: float) -> None:
    positive = probability >= 0.5
    css_class = "verdict-pos" if positive else "verdict-neg"
    confidence = confidence_from_prob(probability)
    st.markdown(
        f"""
        <div class="model-card">
            <h3>{name}</h3>
            <span class="verdict {css_class}">{label_from_prob(probability)}</span>
            <p><strong>{t("Pozitif olasılığı", "Positive probability")}:</strong> {probability:.4f}</p>
            <p><strong>{t("Karar güveni", "Decision confidence")}:</strong> {confidence:.2%}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def overview_page() -> None:
    st.title(t("🎬 IMDB Duygu Analizi", "🎬 IMDB Sentiment Analysis"))
    st.caption(
        t(
            "Kaydedilmiş üç model için yerel CPU tahmini, test seti ölçümü ve yorum analizi.",
            "Local CPU inference, test-set scoring, and review analysis for three saved models.",
        )
    )

    cols = st.columns(3)
    cards = [
        (
            "bilstm",
            t(
                "Keras IMDB tokenleriyle eğitilmiş BiLSTM ve Bahdanau attention.",
                "BiLSTM with Bahdanau attention trained on Keras IMDB token IDs.",
            ),
        ),
        (
            "harrier_bilstm",
            t(
                "Harrier tokenizer ID'leri üzerinde hafif BiLSTM.",
                "Light BiLSTM trained directly on Harrier tokenizer IDs.",
            ),
        ),
        (
            "lgbm",
            t(
                "Harrier hidden-state ortalama havuzlama çıktıları ile LightGBM.",
                "LightGBM on mean-pooled Harrier hidden-state embeddings.",
            ),
        ),
    ]
    for col, (key, description) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="model-card">
                    <h3>{MODEL_NAMES[key]}</h3>
                    <span class="status-pill">{t("Colab test doğruluğu", "Colab test accuracy")}: {pct(COLAB_RESULTS[key]["test_accuracy"])}</span>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader(t("Yerel Dosya Durumu", "Local Artifact Status"))
    status_rows = [
        {"artifact": MODEL_NAMES["bilstm"], "path": str(MODEL_FILES["bilstm"].relative_to(BASE_DIR)), "status": file_status(MODEL_FILES["bilstm"])},
        {"artifact": MODEL_NAMES["harrier_bilstm"], "path": str(MODEL_FILES["harrier_bilstm"].relative_to(BASE_DIR)), "status": file_status(MODEL_FILES["harrier_bilstm"])},
        {"artifact": MODEL_NAMES["lgbm"], "path": str(MODEL_FILES["lgbm"].relative_to(BASE_DIR)), "status": file_status(MODEL_FILES["lgbm"])},
        {"artifact": "Harrier test tokens", "path": str(PICKLE_FILES["harrier_test_tokens"].relative_to(BASE_DIR)), "status": file_status(PICKLE_FILES["harrier_test_tokens"])},
        {"artifact": "Harrier test embeddings", "path": str(PICKLE_FILES["harrier_test_embeddings"].relative_to(BASE_DIR)), "status": file_status(PICKLE_FILES["harrier_test_embeddings"])},
    ]
    st.dataframe(pd.DataFrame(status_rows), width='stretch', hide_index=True)

    st.subheader(t("Eğitim Çıktıları", "Training Outputs"))
    plot_cols = st.columns(2)
    plot_paths = [
        PLOT_DIR / "part1_bilstm_attention.png",
        PLOT_DIR / "part2_harrier_bilstm.png",
        PLOT_DIR / "lgbm_feature_importance.png",
        PLOT_DIR / "optuna_param_importances.png",
    ]
    for idx, path in enumerate(plot_paths):
        if path.exists():
            with plot_cols[idx % 2]:
                st.image(str(path), caption=path.name, width='stretch')


def test_set_page() -> None:
    st.title(t("Test Seti Tahminleri", "Test-Set Predictions"))
    st.caption(
        t(
            "Bu sayfa kaydedilmiş modelleri CPU üzerinde çalıştırır ve IMDB test seti için canlı metrik üretir.",
            "This page runs the saved models on CPU and computes live metrics for the IMDB test set.",
        )
    )

    sample_options = {
        t("Tüm test seti (25.000)", "Full test set (25,000)"): 25_000,
        "10.000": 10_000,
        "5.000": 5_000,
        "1.000": 1_000,
    }
    selected_label = st.selectbox(
        t("Değerlendirilecek örnek sayısı", "Number of examples to evaluate"),
        list(sample_options.keys()),
        index=0,
    )
    sample_size = sample_options[selected_label]

    run = st.button(t("Test setini predict et", "Predict the test set"), type="primary")
    if run:
        with st.spinner(t("Modeller CPU üzerinde çalışıyor. İlk çalıştırma biraz sürebilir.", "Running models on CPU. The first run may take a while.")):
            st.session_state["test_results"] = compute_test_predictions(sample_size)
            st.session_state["test_sample_size"] = sample_size

    if "test_results" not in st.session_state:
        st.info(
            t(
                "Tahminleri hesaplamak için düğmeye basın. Sonuçlar oturum içinde önbelleğe alınır.",
                "Press the button to compute predictions. Results are cached in this session.",
            )
        )
        return

    results = st.session_state["test_results"]
    sample_count = st.session_state.get("test_sample_size", sample_size)
    st.success(t(f"{sample_count:,} örnek değerlendirildi.", f"{sample_count:,} examples evaluated."))

    metric_rows = []
    for key, payload in results.items():
        metrics = payload["metrics"]
        metric_rows.append(
            {
                t("Model", "Model"): MODEL_NAMES[key],
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "AUC": metrics["auc"],
                t("Gerçek +", "Actual +"): metrics["actual_positive"],
                t("Tahmin +", "Pred +"): metrics["predicted_positive"],
            }
        )
    metric_df = pd.DataFrame(metric_rows)
    float_cols = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    st.dataframe(
        metric_df.style.format({col: "{:.4f}" for col in float_cols}, na_rep="N/A"),
        width='stretch',
        hide_index=True,
    )

    best_row = metric_df.iloc[int(metric_df["Accuracy"].argmax())]
    cols = st.columns([1.7, 1, 1, 1])
    with cols[0]:
        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-label">{t("En iyi model", "Best model")}</div>
                <div class="score-value">{best_row[t("Model", "Model")]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    cols[1].metric("Accuracy", metric_text(best_row["Accuracy"]))
    cols[2].metric("F1", metric_text(best_row["F1"]))
    cols[3].metric("AUC", metric_text(best_row["AUC"]))

    st.caption(
        t(
            "Not: Alt örneklem seçildiğinde her veri kaynağından dengeli negatif/pozitif satırlar alınır. Keras IMDB ve HuggingFace IMDB test sıraları aynı olmadığı için örnek tablolar ayrı gösterilir.",
            "Note: For smaller samples, each data source is sampled with balanced negative/positive rows. Keras IMDB and HuggingFace IMDB have different test ordering, so preview tables are shown separately.",
        )
    )

    st.subheader(t("Confusion Matrix", "Confusion Matrix"))
    cm_cols = st.columns(3)
    for col, (key, payload) in zip(cm_cols, results.items()):
        with col:
            fig = plot_confusion(payload["metrics"]["cm"], MODEL_NAMES[key])
            st.pyplot(fig, width='stretch')
            plt.close(fig)

    st.subheader(t("Örnek Tahmin Tabloları", "Sample Prediction Tables"))
    preview_count = st.slider(t("Tabloda gösterilecek satır", "Rows to show"), 10, 200, 40, step=10)

    bilstm_payload = results["bilstm"]
    bilstm_table = pd.DataFrame(
        {
            t("Keras test index", "Keras test index"): bilstm_payload["indices"],
            t("Gerçek etiket", "Actual label"): [
                t("Pozitif", "Positive") if x == 1 else t("Negatif", "Negative")
                for x in bilstm_payload["labels"]
            ],
            f"{MODEL_NAMES['bilstm']} P(pos)": bilstm_payload["probabilities"],
            f"{MODEL_NAMES['bilstm']} {t('tahmin', 'prediction')}": [
                t("Pozitif", "Positive") if x == 1 else t("Negatif", "Negative")
                for x in bilstm_payload["metrics"]["predictions"]
            ],
        }
    )

    harrier_payload = results["harrier_bilstm"]
    lgbm_payload = results["lgbm"]
    harrier_table = pd.DataFrame(
        {
            t("HF test index", "HF test index"): harrier_payload["indices"],
            t("Gerçek etiket", "Actual label"): [
                t("Pozitif", "Positive") if x == 1 else t("Negatif", "Negative")
                for x in harrier_payload["labels"]
            ],
            f"{MODEL_NAMES['harrier_bilstm']} P(pos)": harrier_payload["probabilities"],
            f"{MODEL_NAMES['harrier_bilstm']} {t('tahmin', 'prediction')}": [
                t("Pozitif", "Positive") if x == 1 else t("Negatif", "Negative")
                for x in harrier_payload["metrics"]["predictions"]
            ],
            f"{MODEL_NAMES['lgbm']} P(pos)": lgbm_payload["probabilities"],
            f"{MODEL_NAMES['lgbm']} {t('tahmin', 'prediction')}": [
                t("Pozitif", "Positive") if x == 1 else t("Negatif", "Negative")
                for x in lgbm_payload["metrics"]["predictions"]
            ],
        }
    )

    tab_keras, tab_harrier = st.tabs(["Keras IMDB / BiLSTM", "HuggingFace IMDB / Harrier"])
    with tab_keras:
        st.dataframe(bilstm_table.head(preview_count), width='stretch', hide_index=True)
        st.download_button(
            t("BiLSTM CSV indir", "Download BiLSTM CSV"),
            data=bilstm_table.to_csv(index=False).encode("utf-8"),
            file_name="imdb_keras_bilstm_predictions.csv",
            mime="text/csv",
        )
    with tab_harrier:
        st.dataframe(harrier_table.head(preview_count), width='stretch', hide_index=True)
        st.download_button(
            t("Harrier CSV indir", "Download Harrier CSV"),
            data=harrier_table.to_csv(index=False).encode("utf-8"),
            file_name="imdb_hf_harrier_predictions.csv",
            mime="text/csv",
        )


def single_review_page() -> None:
    st.title(t("Yorum Tahmini", "Single Review Prediction"))
    st.caption(
        t(
            "Bir film yorumu girin; üç model aynı metin için pozitiflik olasılığı üretir.",
            "Enter a movie review; all three models return the positive-class probability.",
        )
    )

    st.warning(
        t(
            "Modeller İngilizce IMDB yorumlarıyla eğitildi. En güvenilir sonuç için İngilizce yorum girin.",
            "The models were trained on English IMDB reviews. English input gives the most reliable result.",
        )
    )

    examples = {
        t("Pozitif örnek", "Positive sample"): "A warm, confident film with excellent performances and a story that stays with you after the credits.",
        t("Negatif örnek", "Negative sample"): "The plot is messy, the acting feels flat, and almost every scene goes on longer than it should.",
        t("Karışık örnek", "Mixed sample"): "The idea is interesting and a few scenes work well, but the pacing is uneven and the ending feels rushed.",
    }
    cols = st.columns(3)
    for col, (label, text) in zip(cols, examples.items()):
        if col.button(label):
            st.session_state["review_text"] = text

    review = st.text_area(
        t("Film yorumu", "Movie review"),
        value=st.session_state.get("review_text", ""),
        height=170,
        placeholder=t(
            "Örn: This movie was beautifully acted and emotionally satisfying...",
            "Example: This movie was beautifully acted and emotionally satisfying...",
        ),
    )

    if st.button(t("Yorumu analiz et", "Analyze review"), type="primary"):
        if not review.strip():
            st.error(t("Lütfen bir yorum girin.", "Please enter a review."))
            return
        with st.spinner(
            t(
                "Tahminler alınıyor. LightGBM için Harrier encoder ilk seferde CPU'da yavaş açılabilir.",
                "Running predictions. The Harrier encoder for LightGBM can be slow on CPU the first time.",
            )
        ):
            frame, errors = predict_single_review(review)
        st.session_state["single_prediction"] = frame
        st.session_state["single_errors"] = errors

    frame = st.session_state.get("single_prediction")
    if frame is None:
        return

    if not frame.empty:
        st.subheader(t("Model Sonuçları", "Model Results"))
        result_cols = st.columns(len(frame))
        for col, (_, row) in zip(result_cols, frame.iterrows()):
            with col:
                model_result_card(str(row["model"]), float(row["probability"]))

        fig = plot_probability_bars(
            frame,
            t("Pozitif sınıf olasılıkları", "Positive-class probabilities"),
        )
        st.pyplot(fig, width='stretch')
        plt.close(fig)

        labels = list(frame["label"])
        majority_label = max(set(labels), key=labels.count)
        agreement = labels.count(majority_label)
        st.markdown(
            f"""
            <div class="section-band">
            <strong>{t("Topluluk yorumu", "Ensemble reading")}:</strong>
            {agreement}/{len(labels)} {t("model aynı kararda", "models agree on")}
            <strong>{majority_label}</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    errors = st.session_state.get("single_errors", [])
    if errors:
        with st.expander(t("Çalışmayan model ayrıntıları", "Unavailable model details")):
            for error in errors:
                st.write(error)


def interpretation_page() -> None:
    st.title(t("Model Yorumu", "Model Interpretation"))
    st.caption(
        t(
            "Eğitim loglarına ve yerel tahmin davranışına göre modellerin kısa yorumu.",
            "A compact interpretation of the models based on the training logs and local prediction behavior.",
        )
    )

    tab1, tab2, tab3 = st.tabs(
        [
            MODEL_NAMES["bilstm"],
            MODEL_NAMES["harrier_bilstm"],
            MODEL_NAMES["lgbm"],
        ]
    )

    with tab1:
        st.metric(t("Colab test accuracy", "Colab test accuracy"), pct(COLAB_RESULTS["bilstm"]["test_accuracy"]))
        st.markdown(
            t(
                """
                - Geleneksel Keras IMDB tokenizasyonunu kullanan bu model, 
                İngilizce verilerde tutarlı ve tatmin edici bir başarı (%86.95) yakalamasına rağmen, 
                farklı dillere veya bilinmeyen kelimelere karşı tamamen savunmasızdır.

                - Bunu sebebi mimari, sabit bir kelime dağarcığına (en sık kullanılan 20.000 kelime) dayanmaktadır.
                Model, Çince bir karakter veya Türkçe bir kelime gördüğünde bunu doğrudan <OOV> (Out-of-Vocabulary / Bilinmeyen Kelime) token'ına dönüştürür. 
                Girdi vektörü tamamen bilgi yitimine uğradığı ve model sadece İngilizce kelimelerin ağırlıklarını (embedding weights) öğrendiği için, 
                bu tür verilerde rastgele tahminler yapar veya veri setindeki baskın sınıfa kayar.
                """,
                """
                - This model, which uses traditional Keras IMDB tokenization, 
                achieves consistent and satisfactory success (86.95%) on English data, 
                but is completely vulnerable to different languages or unknown words.

                - The reason for this is that the architecture relies on a fixed vocabulary (the 20,000 most frequently used words).
                When the model encounters a Chinese character or a Turkish word, it directly converts it into the <OOV> (Out-of-Vocabulary / Unknown Word) token.
                Since the input vector completely loses information and the model has only learned the weights (embedding weights) of English words,
                it makes random predictions on such data or shifts toward the dominant class in the dataset.
                """
            )
        )

    with tab2:
        st.metric(t("Colab test accuracy", "Colab test accuracy"), pct(COLAB_RESULTS["harrier_bilstm"]["test_accuracy"]))
        st.markdown(
            t(
                """
                - Bu model, her türlü girdiye "Pozitif" ağırlıklı yanıt verme eğilimindedir 
                ve eğitim grafikleri incelendiğinde ciddi bir aşırı öğrenme (overfitting) problemi yaşadığı açıkça görülmektedir. 
                Eğitim doğruluğu artarken doğrulama (validation) doğruluğunun çökmesi ve kaybın (loss) dramatik şekilde artması bu durumun kanıtıdır.

                - Bu problem bir "mimari uyumsuzluktan" kaynaklanmaktadır. 
                Gelişmiş, alt-kelime (subword) tabanlı çalışan Harrier tokenizer'ının ürettiği devasa boyutlardaki karmaşık Token ID'leri, 
                hiçbir ön eğitime sahip olmayan ve sıfırdan eğitilen (randomly initialized) dar bir gömülü katmana (Embedding(vocab_size, 32)) beslenmiştir. 
                Model, bu kadar geniş bir token havuzunu küçük bir veri setiyle sıfırdan vektör uzayına yerleştiremediği için veriyi ezberlemiş (memorization) ve 
                genelleme yeteneğini (generalization) tamamen kaybetmiştir. 
                Sonuç olarak, bilmediği herhangi bir veriyle karşılaştığında ağırlıklar dengesizleşmekte ve hatalı/yanlı (biased) pozitif çıktılar üretmektedir.
                """,
                """
                - This model exhibits a strong bias towards predicting "Positive" for almost any given input. 
                The training history plots reveal severe overfitting: while training accuracy continuously rises, 
                validation accuracy collapses, and validation loss spikes dramatically.

                - This failure is a classic case of architectural mismatch. 
                The highly complex, subword-level Token IDs generated by the advanced Harrier tokenizer are fed into a small, 
                randomly initialized embedding layer (Embedding(vocab_size, 32)). 
                The model attempts to learn vector representations for a massive token vocabulary from scratch using a relatively small dataset. 
                Consequently, it memorizes the training data (losing all generalization capability). 
                When faced with novel or unseen data, the network's weights become unstable, leading to a collapsed, biased positive output distribution.
                """,
            )
        )

    with tab3:
        st.metric(t("Colab test accuracy", "Colab test accuracy"), pct(COLAB_RESULTS["lgbm"]["test_accuracy"]))
        st.metric(t("Optuna validation accuracy", "Optuna validation accuracy"), pct(COLAB_RESULTS["lgbm"]["val_accuracy"]))
        st.markdown(
            t(
                """
                - Bu model, test setinde ve özellikle diller arası (cross-lingual) zorlu testlerde en yüksek performansı ve dayanıklılığı (robustness) göstermiştir. 
                Türkçe argo/küfür veya Çince(örn. "這部電影很糟糕" - Bu film çok kötü) negatif bir yorum verildiğinde doğru sınıflandırma yapabilen tek modeldir.

                - Model, metni basit sayılara çevirmek yerine microsoft/harrier-oss-v1-0.6b gibi büyük bir dil modelinin gizli durumlarını (hidden state embeddings) kullanır. 
                Bu gömülü vektörler, kelimelerin sadece sözlük anlamını değil, bağlamsal ve anlamsal (semantik) uzaydaki yerini temsil eder. 
                Harrier modeli, çok dilli (multilingual) ön eğitiminden dolayı farklı dillerdeki negatif ifadelerin vektörel karşılığını zaten bilmektedir. 
                LightGBM ise bu zengin ve yüksek boyutlu öznitelik uzayında yalnızca bir sınıflandırıcı (classifier) olarak çalışır.
                """,
                """
                - This model demonstrated the highest performance and robustness, 
                particularly during cross-lingual stress tests. 
                It was the only model capable of accurately classifying negative sentiment when presented with Turkish profanity or Chinese text(e.g., "這部電影很糟糕" - This movie is terrible).

                - Instead of relying on static token IDs, 
                this architecture extracts hidden state embeddings from a large pre-trained language model (microsoft/harrier-oss-v1-0.6b). 
                These embeddings capture deep contextual and semantic meaning. Due to the foundational model's multilingual pre-training, 
                it maps concepts like negativity in Chinese or Turkish to similar vector spaces as English. 
                LightGBM effectively acts as a robust binary classifier operating on this highly informative feature space.
                """,
            )
        )
        importance_plot = PLOT_DIR / "lgbm_feature_importance.png"
        if importance_plot.exists():
            st.image(str(importance_plot), caption=importance_plot.name, width='stretch')


def sidebar() -> str:
    with st.sidebar:
        st.session_state["lang"] = "tr" if st.radio("Dil / Language", ["Türkçe", "English"], horizontal=True) == "Türkçe" else "en"
        st.markdown("---")
        pages = {
            "overview": (t("Genel Bakış", "Overview")),
            "test": (t("Test Seti", "Test Set")),
            "single": (t("Yorum Tahmini", "Single Review")),
            "interpretation": (t("Model Yorumu", "Interpretation")),
        }
        selected = st.radio(t("Sayfa", "Page"), list(pages.keys()), format_func=lambda key: pages[key])
        st.markdown("---")
        st.markdown(
            f"""
            <div class="small-note">
            <strong>{t("Çalışma modu", "Runtime")}</strong><br>
            {t("Tahminler CPU üzerinde alınacak şekilde ayarlandı.", "Predictions are configured for CPU execution.")}
            <br><br>
            <strong>{t("Model dosyaları", "Model files")}</strong><br>
            saved_models/<br>
            tokenized_data/
            </div>
            """,
            unsafe_allow_html=True,
        )
        return selected


def main() -> None:
    apply_page_style()
    selected = sidebar()

    if selected == "overview":
        overview_page()
    elif selected == "test":
        test_set_page()
    elif selected == "single":
        single_review_page()
    else:
        interpretation_page()


if __name__ == "__main__":
    main()
