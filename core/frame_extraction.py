"""Video metadata and evenly spaced frame sampling with OpenCV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoMeta:
    fps: float
    frame_count: int
    duration: float
    width: int
    height: int
    codec: str


def _fourcc(cap: cv2.VideoCapture) -> str:
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    chars = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
    return chars if chars.isprintable() and chars.strip() else "unknown"


def read_metadata(path: str | Path) -> VideoMeta:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("The video could not be opened (unsupported codec or corrupt file).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        codec = _fourcc(cap)
        if count <= 0:  # some containers do not report a frame count: count by grabbing
            count = 0
            while cap.grab():
                count += 1
    finally:
        cap.release()
    if count <= 0 or width <= 0 or height <= 0:
        raise ValueError("The video contains no readable frames.")
    if fps <= 0 or fps > 1000:
        fps = 25.0  # unknown fps: assume a common value so timestamps stay meaningful
    return VideoMeta(fps=fps, frame_count=count, duration=count / fps, width=width, height=height, codec=codec)


def sample_indices(frame_count: int, n: int, skip_edges: float = 0.0) -> list[int]:
    """n evenly spaced frame indices, optionally skipping a fraction at both ends."""
    n = max(1, min(n, frame_count))
    start = int(frame_count * skip_edges)
    stop = max(start + 1, frame_count - int(frame_count * skip_edges))
    return sorted(set(np.linspace(start, stop - 1, n).round().astype(int).tolist()))


def iter_frames(path: str | Path, indices: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, RGB frame) for the requested indices by reading sequentially.
    Sequential grab() is slower than seeking but frame-accurate for every codec."""
    wanted = set(indices)
    last = max(indices) if indices else -1
    cap = cv2.VideoCapture(str(path))
    try:
        idx = 0
        while idx <= last and cap.grab():
            if idx in wanted:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    yield idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
