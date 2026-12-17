"""Face cropping and model-input preparation shared by training and inference.

Training-time crops are produced by `crop_face` and saved at CROP_SIZE; at inference
the same function is applied to the uploaded frame. `prepare_batch` is the single
resize/normalise step used by evaluation and by the app."""

from __future__ import annotations

import cv2
import numpy as np

from core.face_detection import FaceBox

FACE_MARGIN = 1.3          # square crop side = 1.3 x the longer box side
CROP_SIZE = 256            # saved crop resolution
IMG_SIZE = 224             # network input resolution
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_face(rgb: np.ndarray, box: FaceBox, margin: float = FACE_MARGIN, out_size: int = CROP_SIZE) -> np.ndarray:
    """Square crop centred on the face box, padded with black where it leaves the image."""
    h, w = rgb.shape[:2]
    cx, cy = box.x + box.w / 2.0, box.y + box.h / 2.0
    side = max(box.w, box.h) * margin
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))

    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    crop = rgb[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    interp = cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def resize_for_model(crop: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    if crop.shape[0] == img_size and crop.shape[1] == img_size:
        return crop
    interp = cv2.INTER_AREA if crop.shape[0] > img_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (img_size, img_size), interpolation=interp)


def prepare_batch(
    crops: list[np.ndarray],
    img_size: int = IMG_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """List of RGB uint8 crops -> float32 array shaped (N, 3, H, W), ImageNet-normalised."""
    arr = np.stack([resize_for_model(c, img_size) for c in crops]).astype(np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
