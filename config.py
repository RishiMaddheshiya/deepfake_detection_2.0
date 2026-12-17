"""Central configuration. Every value can be overridden with an environment variable
(or a Streamlit / Hugging Face secret of the same name) so nothing is hardcoded per machine."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
OUTPUTS_DIR = ROOT / "outputs"
WEIGHTS_DIR = ROOT / "weights"


def _env(name: str, default: str) -> str:
    """Read an env var, then Streamlit secrets, then fall back to the default."""
    value = os.getenv(name)
    if value:
        return value
    try:  # st.secrets raises if no secrets file exists; that is fine.
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


# ---------------------------------------------------------------- model weights
# The checkpoint is NOT committed to git. It is loaded from LOCAL_MODEL_PATH if
# that file exists, otherwise downloaded once from the Hugging Face model repo.
MODEL_REPO_ID = _env("MODEL_REPO_ID", "metallurgical/deepfake-detector-effnet-b0")
MODEL_FILENAME = _env("MODEL_FILENAME", "model.pt")
MODEL_REVISION = _env("MODEL_REVISION", "main")
LOCAL_MODEL_PATH = Path(_env("LOCAL_MODEL_PATH", str(WEIGHTS_DIR / "model.pt")))
HF_TOKEN = _env("HF_TOKEN", "") or None  # only needed if a model repo is private

# second model: whole-image "AI-generated vs real" detector (optional; the app works without it)
AIGI_MODEL_REPO_ID = _env("AIGI_MODEL_REPO_ID", "metallurgical/ai-image-detector-clip-vitb16")
AIGI_MODEL_FILENAME = _env("AIGI_MODEL_FILENAME", "model.pt")
LOCAL_AIGI_MODEL_PATH = Path(_env("LOCAL_AIGI_MODEL_PATH", str(WEIGHTS_DIR / "aigi_model.pt")))
AIGI_CROPS_IMAGE = 5         # crops averaged per uploaded image
AIGI_CROPS_FRAME = 1         # crops per video frame (CPU budget)

# ---------------------------------------------------------------- face detection
FACE_DETECTOR_PATH = ASSETS_DIR / "face_detection_yunet_2023mar.onnx"
DET_SCORE_THRESHOLD = float(_env("DET_SCORE_THRESHOLD", "0.75"))
DET_NMS_THRESHOLD = 0.3
DET_MAX_SIDE = 1280          # images are downscaled to this for detection only
MIN_FACE_SIZE = 24           # px; smaller detections are ignored
LOW_RES_FACE_SIZE = 64       # px; faces below this are flagged as low-resolution
MAX_FACES_PER_IMAGE = 10
MAX_FACES_PER_FRAME = 4

# ---------------------------------------------------------------- inference
INFERENCE_BATCH_SIZE = 32
USE_FLIP_TTA = True          # average the prediction of the face and its mirror

# ---------------------------------------------------------------- decision rules
# A score inside threshold ± UNCERTAIN_MARGIN is reported as "Uncertain".
UNCERTAIN_MARGIN = 0.10
# A video is only called Fake if at least this fraction of face-frames is suspicious,
# so one bad frame can never flip a whole video.
MIN_SUSPICIOUS_FRACTION = 0.30
MIN_FRAMES_WITH_FACES = 4

# ---------------------------------------------------------------- upload limits
IMAGE_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
VIDEO_EXTENSIONS = ("mp4", "avi", "mov")
MAX_IMAGE_MB = 15
MAX_VIDEO_MB = 60
MAX_IMAGE_SIDE = 4096        # larger images are downscaled before processing
MIN_IMAGE_SIDE = 64
MAX_VIDEO_SECONDS = 120
DEFAULT_SAMPLED_FRAMES = 24
MIN_SAMPLED_FRAMES = 8
MAX_SAMPLED_FRAMES = 64

# ---------------------------------------------------------------- docs / links
METRICS_PATH = Path(_env("METRICS_PATH", str(ASSETS_DIR / "metrics" / "metrics.json")))
AIGI_METRICS_PATH = Path(_env("AIGI_METRICS_PATH", str(ASSETS_DIR / "metrics_aigi" / "metrics.json")))
GITHUB_URL = _env("GITHUB_URL", "https://github.com/RishiMaddheshiya/deepfake_detection_2.0")
SPACE_URL = _env("SPACE_URL", "")
