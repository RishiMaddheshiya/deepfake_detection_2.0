"""Builds the networks and loads trained checkpoints (local file or Hugging Face Hub).

Two models exist:
  task "face" - face-swap / re-enactment classifier on face crops (EfficientNet-B0)
  task "aigi" - whole-image AI-generated vs real classifier (CLIP ViT-B/16)

Checkpoint format, written by training/train.py:
    {"state_dict": <model weights>, "meta": {task, arch, img_size, mean, std, threshold, ...}}
It is loaded with torch.load(weights_only=True), so no arbitrary code is unpickled."""

from __future__ import annotations

from pathlib import Path

import timm
import torch

import config
from core.inference import DeepfakeClassifier, ModelInfo, pick_device
from core.preprocessing import CROP_SIZE, FACE_MARGIN, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


class ModelUnavailableError(RuntimeError):
    """Raised when no trained checkpoint can be found or downloaded."""


def build_model(arch: str, pretrained: bool = False, drop_rate: float = 0.0) -> torch.nn.Module:
    return timm.create_model(arch, pretrained=pretrained, num_classes=1, drop_rate=drop_rate)


TASK_SOURCES = {
    "face": lambda: (config.LOCAL_MODEL_PATH, config.MODEL_REPO_ID, config.MODEL_FILENAME),
    "aigi": lambda: (config.LOCAL_AIGI_MODEL_PATH, config.AIGI_MODEL_REPO_ID, config.AIGI_MODEL_FILENAME),
}


def resolve_checkpoint(task: str = "face") -> tuple[Path, str]:
    """Return (path, human-readable source). A local file wins over the Hub."""
    local, repo_id, filename = TASK_SOURCES[task]()
    if local.is_file():
        return local, f"local file {local.name}"
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repo_id, filename=filename, revision=config.MODEL_REVISION, token=config.HF_TOKEN)
        return Path(path), f"huggingface.co/{repo_id}"
    except Exception as exc:  # network error, missing repo, private repo without token...
        raise ModelUnavailableError(
            f"No trained '{task}' checkpoint is available. Put the file at '{local}' or upload it to the "
            f"Hugging Face model repo '{repo_id}' as '{filename}'. Details: {type(exc).__name__}: {exc}"
        ) from exc


def load_classifier(checkpoint_path: Path | None = None, source: str | None = None, task: str = "face") -> DeepfakeClassifier:
    if checkpoint_path is None:
        checkpoint_path, source = resolve_checkpoint(task)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "meta" not in ckpt:
        raise ModelUnavailableError(f"{checkpoint_path} is not a checkpoint produced by training/train.py")
    meta = ckpt["meta"]
    if meta.get("task", "face") != task:
        raise ModelUnavailableError(f"{checkpoint_path} is a '{meta.get('task', 'face')}' model, expected '{task}'")

    model = build_model(meta["arch"], pretrained=False)
    # AI-image checkpoints are stored in float16 to halve the download; compute stays float32
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()})
    device = pick_device()
    model.to(device)

    info = ModelInfo(
        arch=meta["arch"],
        img_size=int(meta.get("img_size", IMG_SIZE)),
        crop_size=int(meta.get("crop_size", CROP_SIZE)),
        face_margin=float(meta.get("face_margin", FACE_MARGIN)),
        mean=tuple(meta.get("mean", IMAGENET_MEAN)),
        std=tuple(meta.get("std", IMAGENET_STD)),
        threshold=float(meta.get("threshold", 0.5)),
        source=source or str(checkpoint_path),
        device=device.type,
        num_params=sum(p.numel() for p in model.parameters()),
        extra={k: v for k, v in meta.items() if k not in {"mean", "std"}},
    )
    # the AI-image model already averages several crops, so mirror TTA would only double the CPU cost
    flip = config.USE_FLIP_TTA and task == "face"
    return DeepfakeClassifier(model, info, batch_size=config.INFERENCE_BATCH_SIZE, flip_tta=flip)
