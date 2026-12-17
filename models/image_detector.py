"""Image pipeline.

face-swap model:  RGB image -> faces -> crops -> P(fake) per face -> face verdict
AI-image model:   whole image -> canonical resize/JPEG -> 5 crops -> P(AI-generated)
The two verdicts are combined into one answer (core.aggregation.combine)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

import config
from core.aggregation import Verdict, aggregate_image, combine, face_label, score_verdict
from core.aigi import predict_images
from core.face_detection import FaceBox, FaceDetector
from core.inference import DeepfakeClassifier
from core.preprocessing import crop_face
from utils.helpers import draw_faces


@dataclass
class FaceResult:
    box: FaceBox
    crop: np.ndarray              # RGB uint8, crop_size x crop_size
    fake_prob: float
    label: str                    # Real / Fake
    uncertain: bool
    confidence: float
    low_res: bool

    @property
    def real_prob(self) -> float:
        return 1.0 - self.fake_prob


@dataclass
class ImageResult:
    width: int
    height: int
    faces: list[FaceResult]
    face_verdict: Verdict
    aigi_prob: float | None       # None when the AI-image model is not loaded
    aigi_verdict: Verdict | None
    verdict: Verdict              # combined answer
    annotated: np.ndarray
    threshold: float              # face model threshold
    aigi_threshold: float | None
    elapsed_s: float


def score_faces(rgb: np.ndarray, boxes: list[FaceBox], classifier: DeepfakeClassifier) -> list[FaceResult]:
    info = classifier.info
    crops = [crop_face(rgb, b, info.face_margin, info.crop_size) for b in boxes]
    probs = classifier.predict_fake_proba(crops)
    results = []
    for box, crop, p in zip(boxes, crops, probs):
        label, uncertain, conf = face_label(float(p), info.threshold, config.UNCERTAIN_MARGIN)
        results.append(FaceResult(box, crop, float(p), label, uncertain, conf, box.size < config.LOW_RES_FACE_SIZE))
    return results


def analyze_image(
    rgb: np.ndarray, detector: FaceDetector, classifier: DeepfakeClassifier, aigi: DeepfakeClassifier | None = None
) -> ImageResult:
    t0 = time.perf_counter()
    boxes = detector.detect(rgb, max_faces=config.MAX_FACES_PER_IMAGE)
    faces = score_faces(rgb, boxes, classifier)
    face_verdict = aggregate_image([f.fake_prob for f in faces], classifier.info.threshold, config.UNCERTAIN_MARGIN)
    if any(f.low_res for f in faces):
        face_verdict.reasons.append(
            f"Some faces are smaller than {config.LOW_RES_FACE_SIZE}px; predictions on tiny faces are less reliable."
        )

    aigi_prob = aigi_verdict = None
    if aigi is not None:
        aigi_prob = float(predict_images(aigi, [rgb], n_crops=config.AIGI_CROPS_IMAGE)[0])
        aigi_verdict = score_verdict(aigi_prob, aigi.info.threshold, config.UNCERTAIN_MARGIN, "Whole image")

    annotated = draw_faces(rgb, [(f.box, f.label, f.fake_prob, f.uncertain) for f in faces])
    return ImageResult(
        width=rgb.shape[1], height=rgb.shape[0], faces=faces, face_verdict=face_verdict,
        aigi_prob=aigi_prob, aigi_verdict=aigi_verdict, verdict=combine(face_verdict, aigi_verdict),
        annotated=annotated, threshold=classifier.info.threshold,
        aigi_threshold=None if aigi is None else aigi.info.threshold, elapsed_s=time.perf_counter() - t0,
    )
