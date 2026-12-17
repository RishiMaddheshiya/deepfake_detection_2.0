"""Step 1 of training: extract face crops from FaceForensics++ (or any real/fake video folder).

Uses the same YuNet detector and crop rule as the app (core.face_detection / core.preprocessing).
Writes <out>/crops/<method>/<video>_<frame>.jpg and <out>/manifest.csv.

Split policy (prevents identity leakage):
  * layout=ffpp  -> the official FF++ split lists in training/splits/*.json. Each list entry is a
    pair of source ids; an original video "953" and its fakes "953_974" / "974_953" always land
    in the same split, so no face identity appears in two splits.
  * layout=folders -> every video goes to split "test" (for cross-dataset evaluation).
  * files that are not named like FF++ (000.mp4 / 000_003.mp4) are skipped, unless
    --unknown-names hash is given: then they are split 80/10/10 by a hash of the part of the
    name before the first "_", so all videos sharing that id stay in one split.

Examples
  python -m training.extract_faces --root /content/data --out /content/faces --max-span-frames 300
  python -m training.extract_faces --root /data/celeb-df --layout folders --out /data/celebdf_faces
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import cv2

import config
from core.face_detection import FaceDetector
from core.frame_extraction import iter_frames, sample_indices
from core.preprocessing import CROP_SIZE, FACE_MARGIN, crop_face

FFPP_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
FIELDS = ["crop_path", "label", "method", "video_id", "split", "frame_idx"]
SPLITS_DIR = Path(__file__).resolve().parent / "splits"
FFPP_NAME = re.compile(r"^\d{3}(_\d{3})?$")

_detector: FaceDetector | None = None


def _init_worker() -> None:
    global _detector
    cv2.setNumThreads(1)
    _detector = FaceDetector(config.FACE_DETECTOR_PATH, score_threshold=0.6, min_face_size=32)


def ffpp_split_map() -> dict[str, str]:
    mapping = {}
    for split in ("train", "val", "test"):
        for pair in json.loads((SPLITS_DIR / f"{split}.json").read_text()):
            for vid in pair:
                mapping[vid] = split
    return mapping


def hash_split(key: str) -> str:
    bucket = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 80 else ("val" if bucket < 90 else "test")


def classify_path(path: Path, layout: str) -> tuple[str, int] | None:
    """Return (method, label) for a video path, or None to skip it. label: 1 = fake."""
    parts = [p.lower() for p in path.parts]
    if layout == "ffpp":
        if any(p in ("actors", "deepfakedetection", "deepfakedetection_original") for p in parts):
            return None  # DFD actor videos have no official split; leave them out
        for m in FFPP_METHODS:
            if m.lower() in parts:
                return m, 1
        if any(p.startswith("original") or p in ("youtube", "real") for p in parts):
            return "original", 0
        return None
    # generic folders: anything under a folder whose name contains real / fake / synthesis
    for p in reversed(parts[:-1]):
        if "real" in p:
            return "real", 0
        if "fake" in p or "synthesis" in p:
            return "fake", 1
    return None


def process_video(job: tuple) -> list[dict]:
    path, method, label, split, n_frames, span, out_dir = job
    stem = Path(path).stem
    dest = Path(out_dir) / "crops" / method
    dest.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(path)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if count <= 0:
        return []
    # Decoding cost grows with the last frame read, so --max-span-frames limits sampling to the
    # first N frames of long videos (much faster on 2-core machines such as Colab).
    usable = min(count, span) if span else count
    rows = []
    for idx, rgb in iter_frames(path, sample_indices(usable, n_frames, skip_edges=0.05)):
        faces = _detector.detect(rgb, max_faces=1)  # largest face = the (manipulated) subject
        if not faces:
            continue
        crop = crop_face(rgb, faces[0], FACE_MARGIN, CROP_SIZE)
        rel = Path("crops") / method / f"{stem}_{idx:05d}.jpg"
        cv2.imwrite(str(Path(out_dir) / rel), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"crop_path": rel.as_posix(), "label": label, "method": method,
                     "video_id": f"{method}/{stem}", "split": split, "frame_idx": idx})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset root (searched recursively for videos)")
    ap.add_argument("--out", required=True, help="output folder for crops + manifest.csv")
    ap.add_argument("--layout", choices=["ffpp", "folders"], default="ffpp")
    ap.add_argument("--frames-real", type=int, default=32, help="frames sampled per real video")
    ap.add_argument("--frames-fake", type=int, default=8, help="frames sampled per fake video")
    ap.add_argument("--max-videos-per-method", type=int, default=0, help="0 = all (use small values for a quick run)")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="only process these methods, e.g. --methods original Deepfakes (default: all)")
    ap.add_argument("--max-span-frames", type=int, default=0,
                    help="sample only from the first N frames of each video (0 = whole video)")
    ap.add_argument("--unknown-names", choices=["skip", "hash"], default="skip",
                    help="what to do with files not named like FF++ (layout=ffpp only)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    done = set()
    if manifest.exists():  # resume after an interrupted Colab session
        with manifest.open() as fh:
            done = {r["video_id"] for r in csv.DictReader(fh)}

    split_of = ffpp_split_map() if args.layout == "ffpp" else {}
    per_method: dict[str, int] = {}
    jobs, skipped = [], 0
    skipped_examples: dict[str, list[str]] = {"folder not used": [], "name not FF++ style": []}
    wanted = {m.lower() for m in args.methods} if args.methods else None
    for path in sorted(Path(args.root).rglob("*")):
        if path.suffix.lower() not in VIDEO_EXT:
            continue
        kind = classify_path(path.relative_to(args.root), args.layout)
        if kind is None:
            skipped += 1
            skipped_examples["folder not used"].append(str(path.relative_to(args.root)))
            continue
        method, label = kind
        if wanted and method.lower() not in wanted:
            continue
        if args.layout == "ffpp":
            if FFPP_NAME.match(path.stem):
                split = split_of.get(path.stem.split("_")[0])
            elif args.unknown_names == "hash":
                split = hash_split(path.stem.split("_")[0])
            else:
                split = None
            if split is None:
                skipped += 1
                skipped_examples["name not FF++ style"].append(str(path.relative_to(args.root)))
                continue
        else:
            split = "test"
        if args.max_videos_per_method and per_method.get(method, 0) >= args.max_videos_per_method:
            continue
        per_method[method] = per_method.get(method, 0) + 1
        if f"{method}/{path.stem}" in done:
            continue
        n = args.frames_fake if label == 1 else args.frames_real
        jobs.append((str(path), method, label, split, n, args.max_span_frames, str(out)))

    print(f"videos per method: {per_method} | to process now: {len(jobs)} | skipped: {skipped}")
    for reason, examples in skipped_examples.items():
        if examples:
            print(f"  skipped ({reason}): {len(examples)}, e.g. {examples[:3]}")
    if not per_method:
        raise SystemExit("No videos matched. Check --root and --layout (see the docstring for folder rules).")

    new_file = not manifest.exists()
    with manifest.open("a", newline="") as fh, Pool(args.workers, initializer=_init_worker) as pool:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, rows in enumerate(pool.imap_unordered(process_video, jobs, chunksize=2), start=1):
            writer.writerows(rows)
            if i % 50 == 0 or i == len(jobs):
                fh.flush()
                print(f"  {i}/{len(jobs)} videos", flush=True)
    print(f"manifest: {manifest}")


if __name__ == "__main__":
    main()
