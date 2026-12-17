"""Small shared helpers: drawing, hashing, temp files, formatting."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np
from PIL import Image

COLORS = {"Real": (34, 197, 94), "Fake": (239, 68, 68), "Uncertain": (245, 158, 11)}


def draw_faces(rgb: np.ndarray, faces: list[tuple], thickness: int | None = None) -> np.ndarray:
    """faces: list of (FaceBox, label, p_fake, uncertain). Returns an annotated copy."""
    out = rgb.copy()
    t = thickness or max(2, round(max(rgb.shape[:2]) / 400))
    for i, (box, label, p_fake, uncertain) in enumerate(faces, start=1):
        color = COLORS["Uncertain" if uncertain else label]
        x, y, w, h = box.as_int()
        cv2.rectangle(out, (x, y), (x + w, y + h), color, t, cv2.LINE_AA)
        text = f"#{i} {label} {p_fake:.2f}"
        scale = max(0.45, t * 0.25)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, t // 2))
        ty = y - 6 if y - th - 10 > 0 else y + h + th + 8
        cv2.rectangle(out, (x, ty - th - 6), (x + tw + 8, ty + base - 2), color, -1)
        cv2.putText(out, text, (x + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
    return out


def sha1_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


@contextmanager
def temp_file(data: bytes, suffix: str) -> Iterator[str]:
    """Write bytes to a temporary file and always delete it afterwards."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        yield path
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def fmt_seconds(s: float) -> str:
    m, sec = divmod(max(0.0, s), 60)
    return f"{int(m):02d}:{sec:05.2f}"
