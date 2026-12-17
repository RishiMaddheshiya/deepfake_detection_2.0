"""Face detection with OpenCV's YuNet (a 230 KB ONNX model, fast on CPU).

The same detector and the same crop rule are used for training-data extraction
and for inference, so the classifier always sees faces framed the same way."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceBox:
    x: float
    y: float
    w: float
    h: float
    score: float

    @property
    def size(self) -> float:
        return min(self.w, self.h)

    def as_int(self) -> tuple[int, int, int, int]:
        return int(round(self.x)), int(round(self.y)), int(round(self.w)), int(round(self.h))


class FaceDetector:
    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
        max_side: int = 1280,
        min_face_size: int = 24,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Face detector model not found: {model_path}")
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("OpenCV >= 4.8 is required (cv2.FaceDetectorYN is missing).")
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, nms_threshold, 5000
        )
        self.max_side = max_side
        self.min_face_size = min_face_size
        # The OpenCV detector object is not thread-safe; Streamlit sessions share it.
        self._lock = threading.Lock()

    def detect(self, rgb: np.ndarray, max_faces: int | None = None) -> list[FaceBox]:
        """Return faces in an RGB uint8 image, largest first, in original-image pixels."""
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("detect() expects an HxWx3 RGB image")
        h, w = rgb.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if scale < 1.0:
            bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        ih, iw = bgr.shape[:2]
        with self._lock:
            self._detector.setInputSize((iw, ih))
            _, raw = self._detector.detect(bgr)
        if raw is None or len(raw) == 0:
            return []

        faces: list[FaceBox] = []
        for row in raw:
            x, y, fw, fh = (row[:4] / scale).tolist()
            # clip the box to the image
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(w), x + fw), min(float(h), y + fh)
            fw, fh = x1 - x0, y1 - y0
            if min(fw, fh) < self.min_face_size:
                continue
            faces.append(FaceBox(x0, y0, fw, fh, float(row[14])))
        faces.sort(key=lambda f: f.w * f.h, reverse=True)
        return faces[:max_faces] if max_faces else faces
