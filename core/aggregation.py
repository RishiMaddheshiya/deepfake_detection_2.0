"""Turns raw P(fake) scores into labels and image / video verdicts.

Rules (all thresholds live in config.py):
* face label: Fake if p >= threshold, else Real; marked uncertain if |p - threshold| < margin
* image: Fake if any face is a confident Fake; Real if every face is a confident Real;
  otherwise Uncertain. Conflicting faces are always listed, never hidden.
* video: frame score = highest P(fake) among the faces in that frame. The video is Fake only
  if the mean frame score clears the threshold AND enough frames are suspicious, so a single
  bad frame cannot decide the result."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REAL, FAKE, UNCERTAIN, NO_FACE = "Real", "Fake", "Uncertain", "No face detected"


@dataclass
class Verdict:
    label: str                     # Real / Fake / Uncertain / No face detected
    score: float | None            # aggregated P(fake), None when nothing was scored
    confidence: float | None       # P(label) for Real/Fake, None otherwise
    reasons: list[str] = field(default_factory=list)


def in_uncertain_band(p: float, threshold: float, margin: float) -> bool:
    """True if p is within the margin around the threshold. The band is narrowed near 0 / 1
    so that both labels stay reachable even for an extreme threshold."""
    lo = threshold - min(margin, threshold / 2)
    hi = threshold + min(margin, (1.0 - threshold) / 2)
    return lo < p < hi


def face_label(p_fake: float, threshold: float, margin: float) -> tuple[str, bool, float]:
    """Return (label, uncertain, confidence) for one face."""
    label = FAKE if p_fake >= threshold else REAL
    confidence = p_fake if label == FAKE else 1.0 - p_fake
    return label, in_uncertain_band(p_fake, threshold, margin), float(confidence)


def aggregate_image(face_scores: list[float], threshold: float, margin: float) -> Verdict:
    if not face_scores:
        return Verdict(NO_FACE, None, None, ["No face was found, so no prediction was made."])
    labels = [face_label(p, threshold, margin) for p in face_scores]
    n = len(labels)
    confident_fake = [i for i, (lab, unc, _) in enumerate(labels) if lab == FAKE and not unc]
    confident_real = [i for i, (lab, unc, _) in enumerate(labels) if lab == REAL and not unc]
    uncertain = [i for i, (_, unc, _) in enumerate(labels) if unc]
    top = float(max(face_scores))
    reasons: list[str] = []

    if confident_fake:
        reasons.append(f"{len(confident_fake)} of {n} face(s) classified as Fake with confidence.")
        if confident_real:
            reasons.append(f"{len(confident_real)} face(s) look Real - the image may mix genuine and manipulated faces.")
        if uncertain:
            reasons.append(f"{len(uncertain)} face(s) are uncertain.")
        return Verdict(FAKE, top, top, reasons)
    if len(confident_real) == n:
        reasons.append(f"All {n} face(s) classified as Real.")
        return Verdict(REAL, top, 1.0 - top, reasons)
    reasons.append(f"{len(uncertain)} of {n} face(s) are within ±{margin:.2f} of the decision threshold.")
    return Verdict(UNCERTAIN, top, None, reasons)


def aggregate_video(
    frame_scores: list[float],
    threshold: float,
    margin: float,
    min_suspicious_fraction: float,
    min_frames: int,
) -> tuple[Verdict, dict]:
    """frame_scores: one score per sampled frame that contained at least one face."""
    stats: dict = {"frames_scored": len(frame_scores)}
    if not frame_scores:
        return Verdict(NO_FACE, None, None, ["No face was found in any sampled frame."]), stats

    s = np.asarray(frame_scores, dtype=np.float64)
    mean, median = float(s.mean()), float(np.median(s))
    frac = float((s >= threshold).mean())
    stats.update(mean=mean, median=median, std=float(s.std()), suspicious_fraction=frac,
                 suspicious_frames=int((s >= threshold).sum()))
    reasons = [
        f"Mean P(fake) over {len(s)} face-frames: {mean:.3f} (threshold {threshold:.2f}).",
        f"{stats['suspicious_frames']} of {len(s)} frames ({frac:.0%}) are above the threshold.",
    ]

    if len(s) < min_frames:
        reasons.append(f"Only {len(s)} frame(s) contained a face (need {min_frames}); result is not reliable.")
        return Verdict(UNCERTAIN, mean, None, reasons), stats
    if in_uncertain_band(mean, threshold, margin):
        reasons.append("The mean score is close to the threshold.")
        return Verdict(UNCERTAIN, mean, None, reasons), stats
    if mean >= threshold and frac >= min_suspicious_fraction:
        return Verdict(FAKE, mean, mean, reasons), stats
    if mean < threshold and frac < min_suspicious_fraction:
        return Verdict(REAL, mean, 1.0 - mean, reasons), stats
    reasons.append("The mean score and the share of suspicious frames disagree.")
    return Verdict(UNCERTAIN, mean, None, reasons), stats


# --------------------------------------------------------------- two-model combination
AI_GENERATED, FACE_MANIPULATED = "AI-generated", "Face manipulated"


def score_verdict(p: float, threshold: float, margin: float, what: str) -> Verdict:
    """Verdict for a single whole-image score (the AI-image model)."""
    label, uncertain, conf = face_label(p, threshold, margin)
    if uncertain:
        return Verdict(UNCERTAIN, p, None, [f"{what}: P(AI-generated) {p:.3f} is close to the threshold {threshold:.2f}."])
    return Verdict(label, p, conf, [f"{what}: P(AI-generated) {p:.3f} (threshold {threshold:.2f})."])


def combine(face: Verdict, aigi: Verdict | None) -> Verdict:
    """Overall answer from the face-swap verdict and the AI-generated verdict (None = model missing)."""
    if aigi is None:
        mapped = {FAKE: FACE_MANIPULATED}.get(face.label, face.label)
        return Verdict(mapped, face.score, face.confidence, ["Only the face-swap model is loaded."])
    if aigi.label == FAKE:
        reasons = ["The whole image looks AI-generated."]
        if face.label == FAKE:
            reasons.append("Faces were also flagged by the face-swap model.")
        return Verdict(AI_GENERATED, aigi.score, aigi.confidence, reasons)
    if face.label == FAKE:
        reasons = ["A face looks swapped or re-enacted."]
        if aigi.label == REAL:
            reasons.append("The rest of the image looks like a real photo/video.")
        return Verdict(FACE_MANIPULATED, face.score, face.confidence, reasons)
    if aigi.label == REAL and face.label in (REAL, NO_FACE):
        reasons = ["Neither model found signs of AI generation or face manipulation."]
        if face.label == NO_FACE:
            reasons.append("No face was found, so only the AI-generated check applies.")
        conf = aigi.confidence if face.confidence is None else min(aigi.confidence, face.confidence)
        return Verdict(REAL, max(aigi.score or 0, face.score or 0), conf, reasons)
    return Verdict(UNCERTAIN, None, None, ["At least one of the two checks is inconclusive."])
