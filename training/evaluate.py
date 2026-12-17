"""Step 3: evaluate a trained checkpoint on held-out data with the app's own inference code.

Reports frame-level and video-level accuracy, precision, recall, F1, ROC-AUC, confusion matrix,
false-positive / false-negative rate, per-manipulation detection rates, and (optionally) a clean
re-evaluation of a sample of the training split so train and test accuracy are not confused.
Cross-dataset results are added with --cross (a manifest made with extract_faces --layout folders).

Outputs (in --out): metrics.json (read by the app's Model Performance page), metrics.md (paste into
README), classification_report.txt, confusion_matrix.png, roc_curve.png, training_curves.png.

Example:
  python -m training.evaluate --checkpoint run1/model.pt --manifest faces/manifest.csv \
      --history run1/history.json --train-sample 4000 --out outputs/eval
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

import config
from core.aggregation import aggregate_video
from core.aigi import predict_images
from models.model_loader import load_classifier
from training.dataset import RawCropDataset, load_manifest


def predict(classifier, df: pd.DataFrame, root: Path, workers: int) -> np.ndarray:
    """Face task: one crop per row. AI-image task: 5-crop average per (already canonical) image,
    i.e. exactly what the app computes for an uploaded image."""
    aigi = classifier.info.extra.get("task") == "aigi"
    dl = DataLoader(RawCropDataset(df, root), batch_size=32 if aigi else 128, num_workers=workers, collate_fn=list)
    out = []
    for i, crops in enumerate(dl):
        if aigi:
            out.append(predict_images(classifier, crops, n_crops=config.AIGI_CROPS_IMAGE, already_canonical=True))
        else:
            out.append(classifier.predict_fake_proba(crops))
        if i % 20 == 0:
            print(f"  {min((i + 1) * 128, len(df))}/{len(df)}", flush=True)
    return np.concatenate(out)


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {
        "n": int(len(y)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "false_positive_rate": fp / max(1, fp + tn),
        "false_negative_rate": fn / max(1, fn + tp),
        "balanced_accuracy": 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    if len(np.unique(y)) == 2:
        m["roc_auc"] = roc_auc_score(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).round().astype(int))
        m["roc_curve"] = {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()}
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def evaluate_aigi_split(df: pd.DataFrame, p: np.ndarray, thr: float) -> dict:
    """AI-image task: one image per row; broken down by data source and by generator."""
    df = df.assign(p=p)
    y = df.label.to_numpy()
    res = {"image_level": binary_metrics(y, p, thr)}
    if "source" in df:
        res["per_source"] = {s: binary_metrics(g.label.to_numpy(), g.p.to_numpy(), thr) for s, g in df.groupby("source")}
        for m in res["per_source"].values():
            m.pop("roc_curve", None)
    gens = []
    for method, g in df[df.label == 1].groupby("method"):
        gens.append({"generator": method, "images": int(len(g)), "detection_rate": float((g.p >= thr).mean()),
                     "mean_p": float(g.p.mean())})
    res["per_generator"] = sorted(gens, key=lambda r: -r["images"])
    reals = []
    for method, g in df[df.label == 0].groupby("method"):
        reals.append({"real_source": method, "images": int(len(g)), "false_positive_rate": float((g.p >= thr).mean())})
    res["per_real_source"] = reals
    res["classification_report"] = classification_report(y, (p >= thr).astype(int), target_names=["real", "ai"],
                                                         digits=4, zero_division=0)
    return res


def evaluate_split(df: pd.DataFrame, p: np.ndarray, thr: float) -> dict:
    df = df.assign(p=p)
    y = df.label.to_numpy()
    res = {"frame_level": binary_metrics(y, p, thr)}
    vid = df.groupby("video_id").agg(p=("p", "mean"), y=("label", "first"), method=("method", "first"))
    res["video_level"] = binary_metrics(vid.y.to_numpy(), vid.p.to_numpy(), thr)
    # how the app's rule-based video verdict behaves (it may answer "Uncertain")
    verdicts = [aggregate_video(g.p.tolist(), thr, config.UNCERTAIN_MARGIN, config.MIN_SUSPICIOUS_FRACTION,
                                config.MIN_FRAMES_WITH_FACES)[0].label for _, g in df.groupby("video_id")]
    res["app_video_verdicts"] = pd.Series(verdicts).value_counts().to_dict()
    per_method = {}
    for method, g in vid.groupby("method"):
        entry = {"videos": int(len(g)), "mean_p_fake": float(g.p.mean())}
        if g.y.iloc[0] == 1:
            entry["video_detection_rate"] = float((g.p >= thr).mean())
            entry["frame_detection_rate"] = float((df.loc[df.method == method, "p"] >= thr).mean())
        else:
            entry["video_false_positive_rate"] = float((g.p >= thr).mean())
            entry["frame_false_positive_rate"] = float((df.loc[df.method == method, "p"] >= thr).mean())
        per_method[method] = entry
    res["per_method"] = per_method
    res["classification_report"] = classification_report(y, (p >= thr).astype(int), target_names=["real", "fake"],
                                                         digits=4, zero_division=0)
    return res


def plot_confusion(cm, title, ax):
    cm = np.asarray(cm)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}\n({v / cm[i].sum():.1%})", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Pred real", "Pred fake"])
    ax.set_yticks([0, 1], ["True real", "True fake"])
    ax.set_title(title)


def levels(block: dict) -> list[str]:
    return [lv for lv in ("frame_level", "video_level", "image_level") if lv in block]


def make_plots(results: dict, history: list | None, out: Path) -> None:
    test = results["splits"]["test"]
    lv = levels(test)
    fig, axes = plt.subplots(1, len(lv), figsize=(5 * len(lv), 4.2), squeeze=False)
    for ax, level in zip(axes[0], lv):
        plot_confusion(test[level]["confusion_matrix"], f"Test - {level.split('_')[0]} level", ax)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, block in [("test", test)] + [(k, v) for k, v in results.get("cross_dataset", {}).items()]:
        for level in levels(block):
            m = block[level]
            if "roc_curve" in m:
                ax.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], label=f"{name} {level.split('_')[0]} (AUC {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=130)
    plt.close(fig)

    if history:
        h = pd.DataFrame(history)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        axes[0].plot(h.epoch, h.train_loss, label="train")
        axes[0].plot(h.epoch, h.val_loss, label="val")
        axes[0].set_title("Loss")
        axes[1].plot(h.epoch, h.train_acc, label="train acc (augmented)")
        axes[1].plot(h.epoch, h.val_acc, label="val acc")
        axes[1].plot(h.epoch, h.val_auc, label="val AUC")
        axes[1].set_title("Accuracy / AUC")
        for a in axes:
            a.set_xlabel("epoch")
            a.legend()
        fig.tight_layout()
        fig.savefig(out / "training_curves.png", dpi=130)
        plt.close(fig)


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def write_markdown(results: dict, out: Path) -> None:
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate", "false_negative_rate"]
    lines = [f"Evaluated {results['generated_utc']} - checkpoint threshold {results['threshold']:.3f}", ""]
    blocks = [(f"{s} split", b) for s, b in results["splits"].items()] + \
             [(f"cross-dataset: {k}", b) for k, b in results.get("cross_dataset", {}).items()]
    lines += ["| Data | Level | n (real/fake) | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 3)]
    for name, b in blocks:
        for level in levels(b):
            m = b[level]
            lines.append(f"| {name} | {level.split('_')[0]} | {m['n']} ({m['n_real']}/{m['n_fake']}) | "
                         + " | ".join(fmt(m.get(k, "n/a")) for k in keys) + " |")
    test = results["splits"]["test"]
    if "per_method" in test:
        lines += ["", "Per-method results on the test split (video level):", "", "| Method | Videos | Detection rate / FPR |", "|---|---|---|"]
        for meth, e in test["per_method"].items():
            rate = e.get("video_detection_rate", e.get("video_false_positive_rate"))
            kind = "detection rate" if "video_detection_rate" in e else "false-positive rate"
            lines.append(f"| {meth} | {e['videos']} | {rate:.4f} ({kind}) |")
    if "per_source" in test:
        lines += ["", "Test split by data source:", "", "| Source | n (real/fake) | accuracy | ROC-AUC | FPR | FNR |", "|---|---|---|---|---|---|"]
        for src, m in test["per_source"].items():
            lines.append(f"| {src} | {m['n']} ({m['n_real']}/{m['n_fake']}) | {m['accuracy']:.4f} | "
                         f"{fmt(m.get('roc_auc', 'n/a'))} | {m['false_positive_rate']:.4f} | {m['false_negative_rate']:.4f} |")
        lines += ["", "Largest test generators (detection rate at the threshold):", "", "| Generator | Images | Detection rate |", "|---|---|---|"]
        for g in test["per_generator"][:25]:
            lines.append(f"| {g['generator']} | {g['images']} | {g['detection_rate']:.4f} |")
    (out / "metrics.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--history", default=None, help="history.json from train.py")
    ap.add_argument("--train-sample", type=int, default=4000, help="clean re-evaluation of N train crops (0 = skip)")
    ap.add_argument("--cross", nargs=2, action="append", metavar=("NAME", "MANIFEST"), default=[],
                    help="extra test set, e.g. --cross 'Celeb-DF v2' /data/celebdf_faces/manifest.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR / "eval"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    task_of = __import__("torch").load(args.checkpoint, map_location="cpu", weights_only=True)["meta"].get("task", "face")
    clf = load_classifier(Path(args.checkpoint), source=args.checkpoint, task=task_of)
    thr = clf.info.threshold
    task = clf.info.extra.get("task", "face")
    split_eval = evaluate_aigi_split if task == "aigi" else evaluate_split
    print(f"{task} model {clf.info.arch} on {clf.info.device}, threshold {thr:.3f}")
    df = load_manifest(args.manifest)
    root = Path(args.root) if args.root else Path(args.manifest).parent

    results = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "threshold": thr, "task": task,
               "model": {k: v for k, v in clf.info.extra.items()}, "splits": {}, "cross_dataset": {}}
    results["model"]["num_params"] = clf.info.num_params
    reports = []
    for split in ("test", "val", "train"):
        part = df[df.split == split]
        if part.empty:
            continue
        if split == "train":
            if args.train_sample <= 0:
                continue
            part = part.sample(min(args.train_sample, len(part)), random_state=0)
        print(f"evaluating {split}: {len(part)} rows")
        res = split_eval(part, predict(clf, part, root, args.workers), thr)
        reports.append(f"== {split} ==\n{res.pop('classification_report')}")
        results["splits"][split] = res
    if "test" not in results["splits"]:
        raise SystemExit("manifest has no test split")
    for name, manifest in args.cross:
        cdf = load_manifest(manifest)
        print(f"evaluating cross-dataset {name}: {len(cdf)} crops")
        res = split_eval(cdf, predict(clf, cdf, Path(manifest).parent, args.workers), thr)
        reports.append(f"== cross-dataset: {name} ==\n{res.pop('classification_report')}")
        results["cross_dataset"][name] = res

    history = json.loads(Path(args.history).read_text()) if args.history else None
    if history:
        results["train_history"] = history
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    (out / "classification_report.txt").write_text("\n\n".join(reports))
    write_markdown(results, out)
    make_plots(results, history, out)
    print((out / "metrics.md").read_text())


if __name__ == "__main__":
    main()
