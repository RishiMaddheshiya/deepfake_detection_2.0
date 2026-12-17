"""Video pipeline: sample frames -> (faces -> face-swap scores) + (whole frame -> AI-generated score)
-> per-frame scores -> two video verdicts -> combined answer."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import config
from core.aggregation import Verdict, aggregate_video, combine, face_label
from core.aigi import image_crops, predict_crop_groups
from core.face_detection import FaceBox, FaceDetector
from core.frame_extraction import VideoMeta, iter_frames, read_metadata, sample_indices
from core.inference import DeepfakeClassifier
from core.preprocessing import crop_face
from utils.helpers import draw_faces

THUMB_WIDTH = 480


@dataclass
class FrameFace:
    box: FaceBox
    crop: np.ndarray
    fake_prob: float
    label: str
    uncertain: bool


@dataclass
class FrameResult:
    index: int
    timestamp: float
    faces: list[FrameFace]
    score: float | None          # max P(fake) over faces; None if no face
    thumbnail: np.ndarray        # annotated, downscaled frame
    aigi_score: float | None = None   # P(AI-generated) of the whole frame


@dataclass
class VideoResult:
    meta: VideoMeta
    frames: list[FrameResult]
    face_verdict: Verdict
    stats: dict                  # face-model statistics + counts
    aigi_verdict: Verdict | None
    aigi_stats: dict
    verdict: Verdict             # combined answer
    threshold: float
    aigi_threshold: float | None
    elapsed_s: float

    @property
    def frames_with_faces(self) -> list[FrameResult]:
        return [f for f in self.frames if f.score is not None]

    @property
    def total_faces(self) -> int:
        return sum(len(f.faces) for f in self.frames)

    def suspicious_frames(self) -> list[FrameResult]:
        """Frames where either model is above its threshold."""
        out = []
        for f in self.frames:
            face_hit = f.score is not None and f.score >= self.threshold
            ai_hit = f.aigi_score is not None and self.aigi_threshold is not None and f.aigi_score >= self.aigi_threshold
            if face_hit or ai_hit:
                out.append(f)
        return out


def _thumbnail(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= THUMB_WIDTH:
        return rgb
    return cv2.resize(rgb, (THUMB_WIDTH, round(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)


def analyze_video(
    path: str | Path,
    detector: FaceDetector,
    classifier: DeepfakeClassifier,
    n_frames: int = config.DEFAULT_SAMPLED_FRAMES,
    progress: Callable[[float, str], None] | None = None,
    aigi: DeepfakeClassifier | None = None,
) -> VideoResult:
    t0 = time.perf_counter()
    meta = read_metadata(path)
    if meta.duration > config.MAX_VIDEO_SECONDS:
        raise ValueError(
            f"Video is {meta.duration:.0f}s long; the limit is {config.MAX_VIDEO_SECONDS}s for this deployment."
        )
    info = classifier.info
    indices = sample_indices(meta.frame_count, n_frames, skip_edges=0.02)

    # 1) decode sampled frames and crop faces (frames are not kept, only crops + thumbnails)
    pending: list[tuple[int, float, list[FaceBox], list[np.ndarray], np.ndarray]] = []
    aigi_groups: list[list[np.ndarray]] = []
    for k, (idx, rgb) in enumerate(iter_frames(path, indices)):
        if aigi is not None:
            aigi_groups.append(image_crops(aigi, rgb, n_crops=config.AIGI_CROPS_FRAME))
        boxes = detector.detect(rgb, max_faces=config.MAX_FACES_PER_FRAME)
        crops = [crop_face(rgb, b, info.face_margin, info.crop_size) for b in boxes]
        scale = min(1.0, THUMB_WIDTH / rgb.shape[1])
        small_boxes = [FaceBox(b.x * scale, b.y * scale, b.w * scale, b.h * scale, b.score) for b in boxes]
        pending.append((idx, idx / meta.fps, small_boxes, crops, _thumbnail(rgb)))
        if progress:
            progress(0.8 * (k + 1) / len(indices), f"Detecting faces: frame {k + 1}/{len(indices)}")
    if not pending:
        raise ValueError("No frames could be decoded from this video.")

    # 2) one batched classification pass over every crop
    all_crops = [c for *_, crops, _ in pending for c in crops]
    if progress:
        progress(0.85, f"Classifying {len(all_crops)} face crop(s)")
    probs = iter(classifier.predict_fake_proba(all_crops).tolist())
    aigi_probs = predict_crop_groups(aigi, aigi_groups).tolist() if aigi is not None else [None] * len(pending)

    # 3) per-frame scores
    frames: list[FrameResult] = []
    for (idx, ts, small_boxes, crops, thumb), ap in zip(pending, aigi_probs):
        faces = []
        for box, crop in zip(small_boxes, crops):
            p = next(probs)
            label, unc, _ = face_label(p, info.threshold, config.UNCERTAIN_MARGIN)
            faces.append(FrameFace(box, crop, p, label, unc))
        score = max((f.fake_prob for f in faces), default=None)
        thumb = draw_faces(thumb, [(f.box, f.label, f.fake_prob, f.uncertain) for f in faces], thickness=2)
        frames.append(FrameResult(idx, ts, faces, score, thumb, ap))

    face_verdict, stats = aggregate_video(
        [f.score for f in frames if f.score is not None],
        info.threshold, config.UNCERTAIN_MARGIN, config.MIN_SUSPICIOUS_FRACTION, config.MIN_FRAMES_WITH_FACES,
    )
    stats.update(frames_sampled=len(frames), faces_detected=sum(len(f.faces) for f in frames))
    if any(len(f.faces) > 1 for f in frames):
        face_verdict.reasons.append("Several faces appear in some frames; each frame is scored by its most suspicious face.")

    aigi_verdict, aigi_stats = None, {}
    if aigi is not None:  # every sampled frame counts here, with or without a face
        aigi_verdict, aigi_stats = aggregate_video(
            [f.aigi_score for f in frames], aigi.info.threshold, config.UNCERTAIN_MARGIN,
            config.MIN_SUSPICIOUS_FRACTION, config.MIN_FRAMES_WITH_FACES)
        aigi_verdict.reasons = [r.replace("P(fake)", "P(AI-generated)").replace("face-frames", "frames")
                                for r in aigi_verdict.reasons]
    if progress:
        progress(1.0, "Done")
    return VideoResult(meta, frames, face_verdict, stats, aigi_verdict, aigi_stats, combine(face_verdict, aigi_verdict),
                       info.threshold, None if aigi is None else aigi.info.threshold, time.perf_counter() - t0)
