"""Build the training set for the AI-generated-image detector by streaming a capped, balanced
sample from public datasets (nothing is downloaded in full).

Sources
  * OpenFake v2.1 (ComplexDataLab/OpenFake, CC-BY-NC-4.0): modern generators - GPT-Image 1/1.5/2,
    Nano Banana (Pro), Imagen 3/4, Midjourney 6/7, FLUX.1/1.1/2, SD 1.x-3.5, Qwen-Image, Z-Image,
    Seedream, HiDream, Ideogram, Recraft, Civitai fine-tunes/LoRAs and frames from video models
    (Veo 3, Wan, Kling, Hunyuan...). Real: LAION + Pexels (train/val), DOCCI + ImageNet (test).
    Its test split holds out generators AND real sources, so test scores measure generalisation.
  * Community Forensics-Small (OwensLab, CC-BY-NC-SA-4.0): 4,803 generators, mostly community
    Stable-Diffusion fine-tunes. Real: FFHQ, VISION, COCO, LHQ. It has one split, so whole
    generators are hashed into train/val/test (val/test generators are never seen in training).
  * Optional: frames of the real FaceForensics++ YouTube videos (--ffpp-root), so ordinary
    compressed video frames are learnt as "real". Uses the official FF++ identity split.

Every image goes through core.aigi.canonicalize (shorter side 512, JPEG q95) exactly like the app
does, so format/resolution shortcuts (PNG vs JPEG, 1024x1024 generators) cannot be learnt.
A per-generator cap keeps any single generator from dominating.

Output: <out>/images/<source>/<split>/<label>/<sha1>.jpg + <out>/manifest.csv
(columns crop_path,label,method,video_id,split,source; method = generator or real source).
Rerunning resumes: images already in the manifest are skipped.

Example:
  python -m training.prepare_aigi_data --out /content/aigi --ffpp-root /content/data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from core.aigi import canonical_jpeg
from core.frame_extraction import iter_frames, read_metadata, sample_indices
from training.extract_faces import FFPP_NAME, classify_path, ffpp_split_map

FIELDS = ["crop_path", "label", "method", "video_id", "split", "source"]
FAKE_WORDS = {"fake", "1", "ai", "synthetic", "generated", "true"}
MIN_SIDE = 128


def to_label(v) -> int | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return 1 if int(v) == 1 else 0
    s = str(v).strip().lower()
    if s in FAKE_WORDS:
        return 1
    if s in {"real", "0", "false", "authentic"}:
        return 0
    return None


def hash_split(key: str, val: int = 10, test: int = 10) -> str:
    b = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    return "test" if b < test else ("val" if b < test + val else "train")


class Writer:
    """Thread-safe: canonicalise + save JPEG + append manifest row; tracks quotas."""

    def __init__(self, out: Path):
        self.out = out
        self.manifest = out / "manifest.csv"
        self.lock = threading.Lock()
        self.counts: Counter = Counter()      # (source, split, label)
        self.gen_counts: Counter = Counter()  # (source, split, method)
        self.seen: set[str] = set()
        if self.manifest.exists():
            with self.manifest.open() as fh:
                for r in csv.DictReader(fh):
                    self.seen.add(r["video_id"])
                    self.counts[(r["source"], r["split"], int(r["label"]))] += 1
                    self.gen_counts[(r["source"], r["split"], r["method"])] += 1
        new = not self.manifest.exists()
        self.fh = self.manifest.open("a", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=FIELDS)
        if new:
            self.w.writeheader()

    def reserve(self, key: str, source: str, split: str, label: int, method: str, quota: int, cap: int) -> bool:
        with self.lock:
            if key in self.seen or self.counts[(source, split, label)] >= quota:
                return False
            if label == 1 and self.gen_counts[(source, split, method)] >= cap:
                return False
            self.seen.add(key)
            self.counts[(source, split, label)] += 1
            self.gen_counts[(source, split, method)] += 1
            return True

    def release(self, key, source, split, label, method):
        with self.lock:
            self.seen.discard(key)
            self.counts[(source, split, label)] -= 1
            self.gen_counts[(source, split, method)] -= 1

    def save(self, img: Image.Image, key: str, source: str, split: str, label: int, method: str) -> bool:
        try:
            if min(img.size) < MIN_SIDE:
                raise ValueError("too small")
            data = canonical_jpeg(img)
            rel = Path("images") / source / split / str(label) / f"{key}.jpg"
            (self.out / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.out / rel).write_bytes(data)
        except Exception:
            self.release(key, source, split, label, method)
            return False
        with self.lock:
            self.w.writerow({"crop_path": rel.as_posix(), "label": label, "method": method,
                             "video_id": key, "split": split, "source": source})
        return True

    def flush(self):
        with self.lock:
            self.fh.flush()


def stream_hf(writer: Writer, pool: ThreadPoolExecutor, dataset_id: str, hf_split: str, source: str,
              quotas: dict[str, int], cap_frac: float, image_col: str, label_col: str, model_col: str,
              split_by_generator: bool, max_scan: int, config_name: str | None = None):
    """One streaming pass over a dataset split, filling the quotas of one or more of our splits.
    split_by_generator=True: our split is chosen by hashing the generator name (fakes) or the
    image name (reals), so val/test generators never appear in training."""
    from datasets import Image as HFImage
    from datasets import load_dataset

    quotas = {k: v for k, v in quotas.items() if v > 0}
    done = lambda: all(writer.counts[(source, sp, lab)] >= q for sp, q in quotas.items() for lab in (0, 1))  # noqa: E731
    if not quotas or done():
        print(f"[{source}] {list(quotas)} already complete")
        return
    ds = load_dataset(dataset_id, config_name, split=hf_split, streaming=True)
    feats = ds.features or {}
    if image_col in feats and isinstance(feats[image_col], HFImage):
        ds = ds.cast_column(image_col, HFImage(decode=False))  # decode in worker threads instead
    ds = ds.shuffle(seed=0, buffer_size=256)                     # also shuffles the shard order
    only = next(iter(quotas)) if len(quotas) == 1 else None
    futures, scanned = [], 0

    def report(prefix="  "):
        c = writer.counts
        parts = [f"{sp}: real {c[(source, sp, 0)]}/{q} fake {c[(source, sp, 1)]}/{q}" for sp, q in quotas.items()]
        print(f"{prefix}[{source}/{hf_split}] scanned {scanned} | " + " | ".join(parts), flush=True)

    for row in ds:
        scanned += 1
        if scanned > max_scan or done():
            break
        label = to_label(row.get(label_col))
        if label is None:
            continue
        name = str(row.get(model_col) or "")
        if label == 1:
            method = name or "unknown"
        else:
            src = row.get("real_source") or name or "real"
            method = src if str(src).startswith("real") else f"real:{src}"
        if split_by_generator:
            split = hash_split(method if label == 1 else str(row.get("image_name") or scanned))
        else:
            split = only
        if split not in quotas:
            continue
        raw = row.get(image_col)
        if isinstance(raw, Image.Image):
            img_bytes, key_src = None, raw.tobytes()
        else:
            data = raw.get("bytes") if isinstance(raw, dict) else raw
            if not data:
                continue
            img_bytes = key_src = bytes(data)
        key = hashlib.sha1(key_src).hexdigest()[:20]
        if not writer.reserve(key, source, split, label, method, quotas[split], max(50, int(cap_frac * quotas[split]))):
            continue

        def job(img_bytes=img_bytes, raw=raw, key=key, split=split, label=label, method=method):
            try:
                img = raw if img_bytes is None else Image.open(io.BytesIO(img_bytes))
                img.load()
            except Exception:
                writer.release(key, source, split, label, method)
                return
            writer.save(img, key, source, split, label, method)

        futures.append(pool.submit(job))
        if len(futures) > 64:
            futures.pop(0).result()
        if scanned % 2000 == 0:
            writer.flush()
            report()
    for f in futures:
        f.result()
    writer.flush()
    report(prefix="")


def ffpp_frames(writer: Writer, root: Path, quotas: dict[str, int]):
    split_of = ffpp_split_map()
    videos: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for p in sorted(root.rglob("*.mp4")):
        kind = classify_path(p.relative_to(root), "ffpp")
        if kind and kind[1] == 0 and FFPP_NAME.match(p.stem) and p.stem in split_of:
            videos[split_of[p.stem]].append(p)
    for split, vids in videos.items():
        quota = quotas.get(split, 0)
        have = writer.counts[("ffpp_real_frames", split, 0)]
        if not vids or quota <= have:
            continue
        per_video = max(1, -(-quota // len(vids)))
        for v in vids:
            if writer.counts[("ffpp_real_frames", split, 0)] >= quota:
                break
            try:
                meta = read_metadata(v)
            except ValueError:
                continue
            for idx, rgb in iter_frames(v, sample_indices(meta.frame_count, per_video, skip_edges=0.05)):
                key = f"ffpp_{v.stem}_{idx:05d}"
                if writer.reserve(key, "ffpp_real_frames", split, 0, "real:ffpp-youtube-video", quota, 0):
                    writer.save(Image.fromarray(rgb), key, "ffpp_real_frames", split, 0, "real:ffpp-youtube-video")
        writer.flush()
        print(f"[ffpp_real_frames/{split}] {writer.counts[('ffpp_real_frames', split, 0)]}/{quota} frames")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--openfake", default="ComplexDataLab/OpenFake")
    ap.add_argument("--commfor", default="OwensLab/CommunityForensics-Small")
    ap.add_argument("--ffpp-root", default=None, help="FF++ videos folder; adds real video frames")
    ap.add_argument("--sources", nargs="*", default=["openfake", "commfor", "ffpp"])
    ap.add_argument("--openfake-per-class", nargs=3, type=int, default=[12000, 1000, 2000], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--commfor-per-class", nargs=3, type=int, default=[6000, 750, 750], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--ffpp-frames", nargs=3, type=int, default=[3000, 300, 300], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--generator-cap", type=float, default=0.05,
                    help="max share of a split's fake quota taken from one generator")
    ap.add_argument("--max-scan-factor", type=int, default=40, help="stop a stream after quota*factor rows")
    ap.add_argument("--threads", type=int, default=(os.cpu_count() or 2) + 2)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    writer = Writer(out)
    with ThreadPoolExecutor(args.threads) as pool:
        if "openfake" in args.sources:
            for (hf_split, ours), q in zip([("train", "train"), ("validation", "val"), ("test", "test")],
                                           args.openfake_per_class):
                stream_hf(writer, pool, args.openfake, hf_split, "openfake", {ours: q}, args.generator_cap,
                          "image", "label", "model", False, q * 2 * args.max_scan_factor)
        if "commfor" in args.sources:
            q = dict(zip(["train", "val", "test"], args.commfor_per_class))
            stream_hf(writer, pool, args.commfor, "train", "commfor", q, args.generator_cap,
                      "image_data", "label", "model_name", True, sum(q.values()) * 2 * args.max_scan_factor)
    if "ffpp" in args.sources and args.ffpp_root:
        ffpp_frames(writer, Path(args.ffpp_root), dict(zip(["train", "val", "test"], args.ffpp_frames)))

    summary = Counter()
    for (src, split, lab), n in writer.counts.items():
        summary[(src, split, "fake" if lab else "real")] = n
    for k in sorted(summary):
        print(" ", *k, summary[k])
    gens = {m for (s, sp, m) in writer.gen_counts if not m.startswith("real")}
    print(f"{len(gens)} distinct generators | manifest: {writer.manifest}")


if __name__ == "__main__":
    main()
