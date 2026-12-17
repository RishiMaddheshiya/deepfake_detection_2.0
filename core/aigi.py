"""Whole-image "AI-generated or real?" preprocessing and inference (second model).

Every image - in training data, in evaluation and in the app - first goes through
`canonicalize`: resize so the shorter side is CANON_SHORT (long side capped), then a JPEG
round-trip at CANON_QUALITY. This removes the trivial shortcuts a detector would otherwise
learn (PNG vs JPEG, fixed generator resolutions) and keeps train and inference identical.
The classifier then looks at several 224 px crops and averages them."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

CANON_SHORT = 512
CANON_MAX_LONG = 1024
CANON_QUALITY = 95
EVAL_SHORT = 288          # canonical image is resized to this before taking 224 px crops
CROP = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def canonical_jpeg(img: Image.Image | np.ndarray, short: int = CANON_SHORT, max_long: int = CANON_MAX_LONG,
                   quality: int = CANON_QUALITY) -> bytes:
    """Canonical JPEG bytes (used to store training images, so disk = what the app computes)."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    w, h = img.size
    s = short / min(w, h)
    if max(w, h) * s > max_long:
        s = max_long / max(w, h)
    if abs(s - 1.0) > 1e-3:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC, reducing_gap=3.0)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def canonicalize(img: Image.Image | np.ndarray, short: int = CANON_SHORT, max_long: int = CANON_MAX_LONG,
                 quality: int = CANON_QUALITY) -> Image.Image:
    return Image.open(io.BytesIO(canonical_jpeg(img, short, max_long, quality))).convert("RGB")


def _resize_short(rgb: np.ndarray, short: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = short / min(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    out = cv2.resize(rgb, (max(short, round(w * s)), max(short, round(h * s))), interpolation=interp)
    return out


def eval_crops(canon: Image.Image | np.ndarray, n_crops: int = 5, eval_short: int = EVAL_SHORT,
               crop: int = CROP) -> list[np.ndarray]:
    """1 crop = centre; 5 crops = centre + four corners (like torchvision FiveCrop)."""
    rgb = _resize_short(np.asarray(canon), eval_short)
    h, w = rgb.shape[:2]
    cy, cx = (h - crop) // 2, (w - crop) // 2
    boxes = [(cy, cx)]
    if n_crops > 1:
        boxes += [(0, 0), (0, w - crop), (h - crop, 0), (h - crop, w - crop)][: n_crops - 1]
    return [np.ascontiguousarray(rgb[y:y + crop, x:x + crop]) for y, x in boxes]


def image_crops(classifier, img, n_crops: int = 5, already_canonical: bool = False) -> list[np.ndarray]:
    """Canonicalise one image with the settings stored in the checkpoint and return its crops."""
    ex = classifier.info.extra
    canon = img if already_canonical else canonicalize(
        img, ex.get("canon_short", CANON_SHORT), ex.get("canon_max_long", CANON_MAX_LONG),
        ex.get("canon_quality", CANON_QUALITY))
    return eval_crops(canon, n_crops, ex.get("eval_short", EVAL_SHORT), classifier.info.img_size)


def predict_crop_groups(classifier, groups: list[list[np.ndarray]]) -> np.ndarray:
    """Mean P(AI-generated) for each group of crops, in one batched pass."""
    if not groups:
        return np.zeros(0, dtype=np.float32)
    flat = [c for g in groups for c in g]
    owners = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    p = classifier.predict_fake_proba(flat)
    return np.array([p[owners == i].mean() for i in range(len(groups))], dtype=np.float32)


def predict_images(classifier, images: list, n_crops: int = 5, already_canonical: bool = False) -> np.ndarray:
    """P(AI-generated) per image, averaged over its crops. `classifier` is a core.inference.DeepfakeClassifier
    loaded from an AI-image checkpoint (its metadata carries the preprocessing settings)."""
    return predict_crop_groups(classifier, [image_crops(classifier, im, n_crops, already_canonical) for im in images])
