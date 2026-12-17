"""Upload validation. Raises ValidationError with a message that can be shown to the user."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config


class ValidationError(ValueError):
    pass


def _check_extension(name: str, allowed: tuple[str, ...]) -> str:
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in allowed:
        raise ValidationError(f"Unsupported file type '.{ext}'. Allowed: {', '.join(allowed).upper()}.")
    return ext


def _check_size(data: bytes, max_mb: int) -> None:
    if not data:
        raise ValidationError("The uploaded file is empty.")
    mb = len(data) / 1024 / 1024
    if mb > max_mb:
        raise ValidationError(f"File is {mb:.1f} MB; the limit is {max_mb} MB.")


def load_image(name: str, data: bytes) -> np.ndarray:
    """Validate and decode an uploaded image to an RGB uint8 array."""
    _check_extension(name, config.IMAGE_EXTENSIONS)
    _check_size(data, config.MAX_IMAGE_MB)
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)  # respect phone-camera orientation
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValidationError("The file could not be decoded as an image.") from exc
    w, h = img.size
    if min(w, h) < config.MIN_IMAGE_SIDE:
        raise ValidationError(f"Image is {w}x{h}px; at least {config.MIN_IMAGE_SIDE}px per side is required.")
    rgb = np.asarray(img)
    if max(w, h) > config.MAX_IMAGE_SIDE:
        s = config.MAX_IMAGE_SIDE / max(w, h)
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def check_video_upload(name: str, data: bytes) -> str:
    """Validate extension and size; returns the suffix to use for the temp file."""
    ext = _check_extension(name, config.VIDEO_EXTENSIONS)
    _check_size(data, config.MAX_VIDEO_MB)
    return f".{ext}"
