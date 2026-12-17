"""Step 4 (AI-image model): in-the-wild test on an independent, recent benchmark.

Default benchmark: wasitaigeneratedcom/frontier-image-video-bench-2026-10 (public split):
AI images from 19 generators released up to Oct 2026 (GPT-Image-2, Nano Banana Pro, FLUX.2 Pro,
Qwen-Image 3, ...), free-licensed real photos, each also as WhatsApp / Instagram / re-shared copies;
plus AI videos from 12 video models (Veo 3, Kling 3, Seedance 2.0, Wan 2.6, ...) and real clips,
each also as a messenger copy. None of it is used in training.

The app's own pipeline is used (models.image_detector / models.video_detector), so the numbers
describe what a user of the app would see. Results are merged into the AI-image metrics.json.

Example:
  python -m training.eval_in_the_wild --aigi-checkpoint run_aigi/model.pt --face-checkpoint run/model.pt \
      --metrics eval_aigi/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config
from core.aggregation import aggregate_video
from core.aigi import image_crops, predict_crop_groups, predict_images
from core.face_detection import FaceDetector
from core.frame_extraction import iter_frames, read_metadata, sample_indices
from models.image_detector import analyze_image
from models.model_loader import load_classifier
from models.video_detector import analyze_video
from training.evaluate import binary_metrics


def aigi_only_video(path, aigi, n_frames: int) -> tuple[float | None, str]:
    """Same sampling + aggregation as the app, without the face model."""
    meta = read_metadata(path)
    groups = [image_crops(aigi, rgb, config.AIGI_CROPS_FRAME)
              for _, rgb in iter_frames(path, sample_indices(meta.frame_count, n_frames, skip_edges=0.02))]
    scores = predict_crop_groups(aigi, groups).tolist()
    verdict, stats = aggregate_video(scores, aigi.info.threshold, config.UNCERTAIN_MARGIN,
                                     config.MIN_SUSPICIOUS_FRACTION, config.MIN_FRAMES_WITH_FACES)
    return stats.get("mean"), {"Fake": "AI-generated"}.get(verdict.label, verdict.label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aigi-checkpoint", required=True)
    ap.add_argument("--face-checkpoint", default=None,
                    help="optional: also report the app's combined verdict (face-swap + AI-image)")
    ap.add_argument("--metrics", required=True, help="AI-image metrics.json from evaluate.py (updated in place)")
    ap.add_argument("--bench", default="wasitaigeneratedcom/frontier-image-video-bench-2026-10")
    ap.add_argument("--bench-dir", default=None, help="use an already downloaded copy instead")
    ap.add_argument("--video-frames", type=int, default=config.DEFAULT_SAMPLED_FRAMES)
    ap.add_argument("--max-videos", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    root = Path(args.bench_dir) if args.bench_dir else None
    if root is None:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(args.bench, repo_type="dataset"))
    meta = pd.read_csv(root / "metadata.csv")
    meta["y"] = meta["label"].astype(str).str.lower().isin(["ai", "fake", "1", "generated"]).astype(int)

    aigi = load_classifier(Path(args.aigi_checkpoint), source=args.aigi_checkpoint, task="aigi")
    face = load_classifier(Path(args.face_checkpoint), source=args.face_checkpoint, task="face") if args.face_checkpoint else None
    det = FaceDetector(config.FACE_DETECTOR_PATH, config.DET_SCORE_THRESHOLD)
    thr = aigi.info.threshold

    rows = []
    for r in meta[meta.media == "image"].itertuples():
        rgb = np.asarray(Image.open(root / r.file).convert("RGB"))
        if face is not None:
            res = analyze_image(rgb, det, face, aigi)
            p, verdict = res.aigi_prob, res.verdict.label
        else:
            p = float(predict_images(aigi, [rgb], n_crops=config.AIGI_CROPS_IMAGE)[0])
            verdict = "AI-generated" if p >= thr else "Real"
        rows.append({"variant": r.variant, "generator": r.generator if r.y else "real", "y": r.y,
                     "p": p, "app_verdict": verdict})
    img = pd.DataFrame(rows)

    vids = meta[meta.media == "video"]
    if args.max_videos:
        vids = vids.groupby(["variant", "y"]).head(args.max_videos // 4 or 1)
    vrows = []
    for r in vids.itertuples():
        try:
            if face is not None:
                res = analyze_video(root / r.file, det, face, n_frames=args.video_frames, aigi=aigi)
                p, verdict = res.aigi_stats.get("mean"), res.verdict.label
            else:
                p, verdict = aigi_only_video(root / r.file, aigi, args.video_frames)
        except ValueError as exc:  # e.g. longer than MAX_VIDEO_SECONDS
            print("skipped", r.file, exc)
            continue
        vrows.append({"variant": r.variant, "generator": r.generator if r.y else "real", "y": r.y,
                      "p": p, "app_verdict": verdict})
    vid = pd.DataFrame(vrows)

    def block(df: pd.DataFrame) -> dict:
        out = {}
        for variant, g in df.groupby("variant"):
            m = binary_metrics(g.y.to_numpy(), g.p.to_numpy(), thr)
            m.pop("roc_curve", None)
            m["app_verdicts"] = {f"{'ai' if y else 'real'}": g[g.y == y].app_verdict.value_counts().to_dict()
                                 for y in (0, 1)}
            out[variant] = m
        gens = df[(df.y == 1) & (df.variant == "original")].groupby("generator").p
        out["per_generator_original"] = [{"generator": k, "items": int(v.size), "detection_rate": float((v >= thr).mean())}
                                         for k, v in gens]
        return out

    results = json.loads(Path(args.metrics).read_text())
    results["in_the_wild"] = {"benchmark": args.bench, "threshold": thr,
                              "images": block(img), "videos": block(vid) if len(vid) else {}}
    Path(args.metrics).write_text(json.dumps(results, indent=2))

    lines = ["", f"## In the wild: {args.bench}", "", "| Media | Variant | n (real/AI) | accuracy | ROC-AUC | FPR | FNR |",
             "|---|---|---|---|---|---|---|"]
    for media in ("images", "videos"):
        for variant, m in results["in_the_wild"][media].items():
            if variant == "per_generator_original":
                continue
            auc = f"{m['roc_auc']:.4f}" if "roc_auc" in m else "n/a"
            lines.append(f"| {media} | {variant} | {m['n']} ({m['n_real']}/{m['n_fake']}) | {m['accuracy']:.4f} | {auc} | "
                         f"{m['false_positive_rate']:.4f} | {m['false_negative_rate']:.4f} |")
    md = Path(args.metrics).with_name("metrics.md")
    old = md.read_text().split("\n## In the wild:")[0].rstrip("\n") if md.exists() else ""
    md.write_text(old + "\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
