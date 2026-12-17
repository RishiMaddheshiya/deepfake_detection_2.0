"""Cached resources (face detector, classifier), page registry and session history."""

from __future__ import annotations

import json
from datetime import datetime

import streamlit as st

import config
from core.face_detection import FaceDetector
from core.inference import DeepfakeClassifier
from models.model_loader import load_classifier

# Filled by app.py on every run so pages can link to each other with st.switch_page.
PAGES: dict = {}


@st.cache_resource(show_spinner=False)
def get_detector() -> FaceDetector:
    return FaceDetector(
        config.FACE_DETECTOR_PATH,
        score_threshold=config.DET_SCORE_THRESHOLD,
        nms_threshold=config.DET_NMS_THRESHOLD,
        max_side=config.DET_MAX_SIDE,
        min_face_size=config.MIN_FACE_SIZE,
    )


@st.cache_resource(show_spinner=False)
def _load_classifier_cached() -> DeepfakeClassifier:
    return load_classifier(task="face")


@st.cache_resource(show_spinner=False)
def _load_aigi_cached() -> DeepfakeClassifier:
    return load_classifier(task="aigi")


def get_aigi_classifier() -> DeepfakeClassifier | None:
    """Optional second model (AI-generated images). The app works without it."""
    if st.session_state.get("aigi_error"):
        return None
    try:
        with st.spinner("Loading the AI-generated-image model (first run downloads ~170 MB)..."):
            return _load_aigi_cached()
    except Exception as exc:
        st.session_state["aigi_error"] = str(exc)
        return None


def get_classifier() -> DeepfakeClassifier | None:
    """Lazily load the model once per server process. A failure is remembered for the session
    (so reruns do not hammer the Hub) until the user presses 'Retry'."""
    if st.session_state.get("model_error"):
        return None
    try:
        with st.spinner("Loading the deepfake model (first run downloads the weights)..."):
            return _load_classifier_cached()
    except Exception as exc:
        st.session_state["model_error"] = str(exc)
        return None


def model_error_box() -> None:
    err = st.session_state.get("model_error")
    if not err:
        return
    st.error("The trained model is not available, so no predictions can be made.")
    with st.expander("Details"):
        st.code(err, language=None)
    if st.button("Retry loading the model", key=f"retry_{st.session_state.get('_page', '')}"):
        st.session_state.pop("model_error", None)
        _load_classifier_cached.clear()
        st.rerun()


def require_model() -> tuple[FaceDetector, DeepfakeClassifier, DeepfakeClassifier | None] | None:
    """(face detector, face-swap model, AI-image model or None). None if the face-swap model is missing."""
    clf = get_classifier()
    if clf is None:
        model_error_box()
        return None
    aigi = get_aigi_classifier()
    if aigi is None:
        st.caption("ℹ️ The AI-generated-image model is not available, so only face manipulation is checked.")
    return get_detector(), clf, aigi


def add_history(kind: str, name: str, verdict: str, score: float | None, detail: str) -> None:
    hist = st.session_state.setdefault("history", [])
    hist.insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"), "Type": kind, "File": name, "Verdict": verdict,
        "P(fake)": None if score is None else round(score, 3), "Details": detail,
    })
    del hist[20:]


@st.cache_data(show_spinner=False)
def load_metrics(kind: str = "face") -> dict | None:
    path = config.AIGI_METRICS_PATH if kind == "aigi" else config.METRICS_PATH
    if not path.is_file():
        return None
    return json.loads(path.read_text())
