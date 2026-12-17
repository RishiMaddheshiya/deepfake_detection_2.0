"""Batched, device-aware inference for the binary real/fake face classifier."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch

from core.preprocessing import prepare_batch


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class ModelInfo:
    arch: str
    img_size: int
    crop_size: int
    face_margin: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    threshold: float
    source: str                      # where the weights came from
    device: str
    num_params: int
    extra: dict = field(default_factory=dict)


class DeepfakeClassifier:
    """Wraps a timm backbone with one logit output: sigmoid(logit) = P(fake)."""

    def __init__(self, model: torch.nn.Module, info: ModelInfo, batch_size: int = 32, flip_tta: bool = True):
        self.model = model.eval()
        self.info = info
        self.batch_size = batch_size
        self.flip_tta = flip_tta
        self.device = torch.device(info.device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, os.cpu_count() or 1))

    @torch.inference_mode()
    def predict_fake_proba(self, crops: list[np.ndarray]) -> np.ndarray:
        """RGB uint8 face crops -> array of P(fake), one per crop."""
        if not crops:
            return np.zeros(0, dtype=np.float32)
        out: list[np.ndarray] = []
        for i in range(0, len(crops), self.batch_size):
            batch = prepare_batch(crops[i : i + self.batch_size], self.info.img_size, self.info.mean, self.info.std)
            x = torch.from_numpy(batch).to(self.device)
            logits = self.model(x).reshape(-1)
            if self.flip_tta:
                logits = (logits + self.model(torch.flip(x, dims=[3])).reshape(-1)) / 2.0
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out)
