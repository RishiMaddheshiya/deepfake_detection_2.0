"""Dataset + augmentations for face-crop training.

Train-time augmentation: random resized crop, horizontal flip, brightness/contrast/saturation
jitter, Gaussian blur, JPEG re-compression and down-up scaling (simulates small / low-quality
faces). Evaluation uses core.preprocessing.prepare_batch, exactly as the app does."""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from core.preprocessing import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, prepare_batch


class RandomJPEG:
    def __init__(self, quality=(35, 95), p=0.5):
        self.quality, self.p = quality, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomDownscale:
    def __init__(self, scale=(0.3, 0.8), p=0.3):
        self.scale, self.p = scale, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale)
        small = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def train_transform(img_size: int = IMG_SIZE) -> T.Compose:
    return T.Compose([
        RandomDownscale(),
        RandomJPEG(),
        T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.25, 0.25, 0.2, 0.03)], p=0.8),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class EvalTransform:
    """Identical preprocessing to the deployed app."""

    def __init__(self, img_size: int = IMG_SIZE):
        self.img_size = img_size

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return torch.from_numpy(prepare_batch([np.asarray(img)], self.img_size)[0])


class FaceCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: str | Path, transform):
        self.paths = [str(Path(root) / p) for p in df["crop_path"]]
        self.labels = df["label"].astype(np.float32).to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), torch.tensor(self.labels[i])


class RawCropDataset(Dataset):
    """Returns uint8 crops so evaluation can call the app's own inference code."""

    def __init__(self, df: pd.DataFrame, root: str | Path):
        self.paths = [str(Path(root) / p) for p in df["crop_path"]]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:
        return np.asarray(Image.open(self.paths[i]).convert("RGB"))


def load_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"crop_path", "label", "method", "video_id", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    bad = ~df["label"].isin([0, 1])
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows have labels other than 0/1")
    # label validation: a video id must map to exactly one label and one split
    per_video = df.groupby("video_id").agg(labels=("label", "nunique"), splits=("split", "nunique"))
    if (per_video["labels"] > 1).any() or (per_video["splits"] > 1).any():
        raise ValueError("some videos have inconsistent labels or splits in the manifest")
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    """FF++ source ids (the part before '_') must never appear in two splits."""
    ids = df.assign(src=df["video_id"].str.split("/").str[-1].str.split("_"))
    ids = ids.explode("src")[["src", "split"]].drop_duplicates()
    leaked = ids.groupby("src")["split"].nunique()
    leaked = leaked[leaked > 1]
    if len(leaked):
        raise ValueError(f"identity leakage: {len(leaked)} source ids appear in several splits, e.g. {list(leaked.index[:5])}")


# ------------------------------------------------------------------ AI-generated-image task
def aigi_train_transform(crop: int = 224) -> T.Compose:
    """Input: canonical image (shorter side 512, JPEG q95). Random crops from native resolution
    (scale 0.1) up to the whole image, plus the degradations images get when shared online."""
    from core.aigi import CLIP_MEAN, CLIP_STD

    return T.Compose([
        T.RandomResizedCrop(crop, scale=(0.1, 1.0), ratio=(0.75, 1.333)),
        RandomJPEG(quality=(30, 95), p=0.5),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.15),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.1, 0.1, 0.1, 0.0)], p=0.3),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


class AigiEvalTransform:
    """Centre crop exactly as core.aigi.eval_crops does (validation uses one crop for speed)."""

    def __call__(self, img: Image.Image) -> torch.Tensor:
        from core.aigi import CLIP_MEAN, CLIP_STD, eval_crops

        return torch.from_numpy(prepare_batch(eval_crops(img, 1), 224, CLIP_MEAN, CLIP_STD)[0])
