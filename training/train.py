"""Step 2: train one of the two models.

--task face (default): fine-tune an ImageNet-pretrained EfficientNet-B0 on face crops.
--task aigi: fine-tune the last blocks of a CLIP ViT-B/16 image encoder on whole images
             (AI-generated vs real); the rest of CLIP stays frozen, which keeps its
             general visual knowledge and generalises better to unseen generators.

* binary output (1 logit, sigmoid = P(fake)), BCE loss with pos_weight for class balance
* AdamW + one-cycle LR schedule (warm-up then cosine decay), mixed precision on GPU
* early stopping on validation AUC; the best epoch is kept
* the decision threshold is calibrated on the validation split (Youden's J) and stored
  in the checkpoint together with all preprocessing settings

Example (Google Colab GPU):
  python -m training.train --manifest /content/faces/manifest.csv --out /content/drive/MyDrive/deepfake2/run --resume

--resume continues from <out>/last.pt (saved after every epoch), so a disconnected Colab
session loses at most one epoch.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from core import aigi
from core.preprocessing import CROP_SIZE, FACE_MARGIN, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from models.model_loader import build_model
from training.dataset import (AigiEvalTransform, EvalTransform, FaceCropDataset, aigi_train_transform,
                              check_no_leakage, load_manifest, train_transform)

TASK_DEFAULTS = {
    "face": dict(arch="efficientnet_b0", epochs=12, lr=3e-4, drop_rate=0.3, dataset_name="FaceForensics++ (c23)"),
    "aigi": dict(arch="vit_base_patch16_clip_224.openai", epochs=6, lr=3e-5, drop_rate=0.1,
                 dataset_name="OpenFake v2.1 + Community Forensics-Small + FF++ real video frames"),
}


def freeze_for_aigi(model: torch.nn.Module, train_blocks: int) -> None:
    """Train only the last `train_blocks` transformer blocks, the final norms and the head."""
    for p in model.parameters():
        p.requires_grad = False
    trainable = list(model.blocks[-train_blocks:]) if train_blocks > 0 else []
    trainable += [m for m in (getattr(model, "norm", None), getattr(model, "fc_norm", None), model.head) if m is not None]
    for m in trainable:
        for p in m.parameters():
            p.requires_grad = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    losses, probs, labels = [], [], []
    use_amp = device.type == "cuda"
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=use_amp):
            logits = model(x).reshape(-1)
            loss = criterion(logits.float(), y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        losses.append(loss.item() * len(y))
        probs.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
        labels.append(y.cpu().numpy())
    p, t = np.concatenate(probs), np.concatenate(labels)
    out = {"loss": float(np.sum(losses) / len(t)), "acc": float(((p >= 0.5) == t).mean())}
    if len(np.unique(t)) == 2:
        out["auc"] = float(roc_auc_score(t, p))
    return out, p, t


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))
    t = float(thr[best])
    return t if 0.0 < t < 1.0 else 0.5  # degenerate case (e.g. a single class)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=None, help="folder the crop paths are relative to (default: manifest folder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["face", "aigi"], default="face")
    ap.add_argument("--arch", default=None, help="timm model name (default depends on --task)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="backbone learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="aigi only: learning rate of the new head")
    ap.add_argument("--train-blocks", type=int, default=4, help="aigi only: how many last ViT blocks to fine-tune")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--drop-rate", type=float, default=None)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset-name", default=None)
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                    help="start from ImageNet weights (needs internet; --no-pretrained for offline tests)")
    ap.add_argument("--no-leakage-check", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    args = ap.parse_args()
    for k, v in TASK_DEFAULTS[args.task].items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.root) if args.root else Path(args.manifest).parent
    df = load_manifest(args.manifest)
    if args.task == "face" and not args.no_leakage_check:
        check_no_leakage(df)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if tr.empty or va.empty:
        raise SystemExit("manifest needs both 'train' and 'val' rows")
    counts = {s: {"real": int((g.label == 0).sum()), "fake": int((g.label == 1).sum()), "videos": int(g.video_id.nunique())}
              for s, g in df.groupby("split")}
    print("crops per split:", json.dumps(counts))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    tr_tf, va_tf = (train_transform(), EvalTransform()) if args.task == "face" else (aigi_train_transform(), AigiEvalTransform())
    train_dl = DataLoader(FaceCropDataset(tr, root, tr_tf), batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=pin, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(FaceCropDataset(va, root, va_tf), batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.workers, pin_memory=pin)

    model = build_model(args.arch, pretrained=args.pretrained, drop_rate=args.drop_rate).to(device)
    if args.task == "aigi":
        freeze_for_aigi(model, args.train_blocks)
        head = set(model.head.parameters())
        groups = [{"params": [p for p in model.parameters() if p.requires_grad and p not in head], "lr": args.lr},
                  {"params": list(head), "lr": args.head_lr}]
        max_lr = [args.lr, args.head_lr]
    else:
        groups, max_lr = [{"params": list(model.parameters()), "lr": args.lr}], [args.lr]
    n_train = sum(p.numel() for g in groups for p in g["params"])
    print(f"{args.arch}: training {n_train / 1e6:.1f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    pos_weight = torch.tensor((tr.label == 0).sum() / max(1, (tr.label == 1).sum()), device=device, dtype=torch.float32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, total_steps=args.epochs * len(train_dl),
                                                    pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history, best_auc, best_epoch, bad, start = [], -1.0, -1, 0, 1
    last_path = out / "last.pt"
    if args.resume and last_path.exists():
        # our own file, written below; it holds optimizer/scheduler state, so full unpickling is needed
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["args"]["epochs"] != args.epochs or state["args"]["arch"] != args.arch:
            raise SystemExit("last.pt was made with different --epochs/--arch; delete it or use the same settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_auc, best_epoch, bad = state["history"], state["best_auc"], state["best_epoch"], state["bad"]
        start = state["epoch"] + 1
        print(f"resumed after epoch {state['epoch']} (best val AUC {best_auc:.4f} at epoch {best_epoch})")
        if bad >= args.patience:
            start = args.epochs + 1  # early stopping had already triggered
    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        tr_m, _, _ = run_epoch(model, train_dl, device, criterion, optimizer, scheduler, scaler)
        va_m, va_p, va_y = run_epoch(model, val_dl, device, criterion)
        vid = va.assign(p=va_p).groupby("video_id").agg(p=("p", "mean"), y=("label", "first"))
        va_m["video_auc"] = float(roc_auc_score(vid.y, vid.p))
        row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], "seconds": round(time.time() - t0, 1),
               **{f"train_{k}": v for k, v in tr_m.items()}, **{f"val_{k}": v for k, v in va_m.items()}}
        history.append(row)
        print(json.dumps(row), flush=True)
        if va_m["auc"] > best_auc:
            best_auc, best_epoch, bad = va_m["auc"], epoch, 0
            torch.save(model.state_dict(), out / "best_state.pt")
        else:
            bad += 1
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "history": history, "best_auc": best_auc, "best_epoch": best_epoch, "bad": bad,
                    "args": vars(args)}, last_path)
        if bad >= args.patience:
            print(f"early stopping: no val AUC gain for {args.patience} epochs")
            break

    # reload the best weights, calibrate the threshold on validation, save the final checkpoint
    model.load_state_dict(torch.load(out / "best_state.pt", map_location=device, weights_only=True))
    _, va_p, va_y = run_epoch(model, val_dl, device, criterion)
    threshold = youden_threshold(va_y, va_p)
    if args.task == "face":
        task_meta = {"img_size": IMG_SIZE, "crop_size": CROP_SIZE, "face_margin": FACE_MARGIN,
                     "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "face_detector": "YuNet 2023mar (OpenCV)"}
    else:
        task_meta = {"img_size": aigi.CROP, "mean": list(aigi.CLIP_MEAN), "std": list(aigi.CLIP_STD),
                     "canon_short": aigi.CANON_SHORT, "canon_max_long": aigi.CANON_MAX_LONG,
                     "canon_quality": aigi.CANON_QUALITY, "eval_short": aigi.EVAL_SHORT,
                     "train_blocks": args.train_blocks, "sources": sorted(df["source"].unique().tolist())
                     if "source" in df else [], "generators_in_train": int(tr.loc[tr.label == 1, "method"].nunique())}
    meta = {
        "task": args.task, "arch": args.arch, **task_meta, "threshold": threshold, "positive_class": "fake",
        "dataset": args.dataset_name,
        "methods": sorted(df.loc[df.label == 1, "method"].unique().tolist()) if args.task == "face" else [],
        "split_counts": counts, "best_epoch": best_epoch, "best_val_auc": best_auc,
        "epochs_run": len(history), "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch": str(torch.__version__), "timm": str(timm.__version__),
    }
    # plain JSON types only, so the app can load the checkpoint with weights_only=True
    meta = json.loads(json.dumps(meta, default=float))
    model_cpu = model.to("cpu").eval()
    state = model_cpu.state_dict()
    if args.task == "aigi":  # ~170 MB instead of ~340 MB; loaded back as float32
        state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    torch.save({"state_dict": state, "meta": meta}, out / "model.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    print(f"best epoch {best_epoch} | val AUC {best_auc:.4f} | threshold {threshold:.3f} | saved {out / 'model.pt'}")


if __name__ == "__main__":
    main()
