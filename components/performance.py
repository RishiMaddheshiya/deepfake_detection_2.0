"""Model Performance page: everything is read from assets/metrics/metrics.json (written by
training/evaluate.py). Nothing is shown if that file does not exist - no invented numbers."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.shared import get_aigi_classifier, get_classifier, load_metrics
from components.styling import esc, glass, hero, plotly_layout, stat, stat_row

METRIC_KEYS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"),
               ("roc_auc", "ROC-AUC"), ("false_positive_rate", "False positive rate"),
               ("false_negative_rate", "False negative rate")]


def _cm_fig(cm, title: str) -> go.Figure:
    z = [[cm[1][0], cm[1][1]], [cm[0][0], cm[0][1]]]  # fake row on top
    totals = [sum(r) or 1 for r in z]
    text = [[f"{v}<br>{v / totals[i]:.1%}" for v in row] for i, row in enumerate(z)]
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted Real", "Predicted Fake"], y=["Actual Fake", "Actual Real"],
                               text=text, texttemplate="%{text}", colorscale=[[0, "#111a36"], [1, "#6366f1"]],
                               showscale=False))
    fig.update_layout(title=title)
    return plotly_layout(fig, height=320)


def _roc_fig(blocks: list[tuple[str, dict]]) -> go.Figure:
    fig = go.Figure()
    colors = ["#818cf8", "#22d3ee", "#f472b6", "#facc15", "#34d399"]
    for (name, m), c in zip(blocks, colors):
        if "roc_curve" in m:
            fig.add_scatter(x=m["roc_curve"]["fpr"], y=m["roc_curve"]["tpr"], mode="lines", line=dict(color=c, width=2.5),
                            name=f"{name} (AUC {m['roc_auc']:.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#475569"), name="chance")
    fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate",
                      legend=dict(x=0.45, y=0.08))
    return plotly_layout(fig, height=380)


def _fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, float) else ("n/a" if v is None else str(v))


def render() -> None:
    st.session_state["_page"] = "performance"
    hero("Model Performance", "Measured on held-out data with the same inference code the app uses.", "Evaluation")
    which = st.segmented_control("Model", ["Face-swap model", "AI-generated-image model"], default="Face-swap model")
    if which == "AI-generated-image model":
        _render_aigi()
        return
    metrics = load_metrics()

    clf = get_classifier()
    arch_html = ""
    if clf is not None:
        i = clf.info
        arch_html = (f'{stat("Backbone", i.arch)}{stat("Parameters", f"{i.num_params / 1e6:.2f}M")}'
                     f'{stat("Input", f"{i.img_size}×{i.img_size}")}{stat("Threshold", f"{i.threshold:.3f}")}')
    glass('<div class="eyebrow">Architecture</div>'
          f'<div style="display:flex;gap:2rem;flex-wrap:wrap">{arch_html}</div>'
          '<div class="muted" style="margin-top:.6rem">EfficientNet-B0 (ImageNet-pretrained, via timm) with a single-logit head, '
          'fine-tuned end-to-end on face crops. Faces come from OpenCV YuNet; crop = 1.3× the face box. '
          'Chosen over XceptionNet / ViT for its small size (~16 MB) and fast CPU inference on free hosting.</div>')

    if not metrics:
        st.info("No evaluation results are bundled with this deployment yet. Run `training/evaluate.py` and copy "
                "`metrics.json` (plus the PNG plots) into `assets/metrics/`.")
        return

    model = metrics.get("model", {})
    counts = model.get("split_counts", {})
    if counts:
        rows = [{"split": s, "videos": c.get("videos"), "real crops": c.get("real"), "fake crops": c.get("fake")}
                for s, c in counts.items()]
        glass('<div class="eyebrow">Dataset</div>'
              f'<div class="muted">{esc(model.get("dataset", ""))} · manipulation methods: {esc(", ".join(model.get("methods", [])))} · '
              'official identity-disjoint FF++ train/val/test split</div>')
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    level = st.segmented_control("Level", ["Video level", "Frame level"], default="Video level")
    key = "video_level" if level != "Frame level" else "frame_level"
    test = metrics["splits"]["test"]
    m = test[key]
    st.caption(f"Test split: {m['n']} {'videos' if key == 'video_level' else 'face crops'} "
               f"({m['n_real']} real / {m['n_fake']} fake) · threshold {metrics['threshold']:.3f} · evaluated {metrics['generated_utc']}")
    stat_row([(lab, f"{m[k]:.3f}" if k in m else "n/a") for k, lab in METRIC_KEYS[:5]])
    stat_row([("False positive rate", f"{m['false_positive_rate']:.3f}", "real flagged as fake"),
              ("False negative rate", f"{m['false_negative_rate']:.3f}", "fakes missed"),
              ("Balanced accuracy", f"{m['balanced_accuracy']:.3f}")])

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_cm_fig(m["confusion_matrix"], f"Confusion matrix ({level.lower()})"), width="stretch")
    with c2:
        blocks = [(f"test {key.split('_')[0]}", m)] + [(f"{n} {key.split('_')[0]}", b[key])
                                                       for n, b in metrics.get("cross_dataset", {}).items()]
        st.plotly_chart(_roc_fig(blocks), width="stretch")

    st.markdown("##### Detection rate per manipulation method (test, video level)")
    pm = test.get("per_method", {})
    if pm:
        names = list(pm)
        vals = [pm[n].get("video_detection_rate", pm[n].get("video_false_positive_rate")) for n in names]
        colors = ["#22c55e" if "video_false_positive_rate" in pm[n] else "#818cf8" for n in names]
        fig = go.Figure(go.Bar(x=names, y=vals, marker_color=colors, text=[f"{v:.1%}" for v in vals], textposition="outside"))
        fig.update_layout(yaxis=dict(range=[0, 1.1], title="share flagged as fake"))
        st.plotly_chart(plotly_layout(fig, height=300), width="stretch")
        st.caption("Purple = fake methods (higher is better). Green = real videos (this is the false-positive rate; lower is better).")

    st.markdown("##### Training vs. validation vs. test")
    rows = []
    for split in ("train", "val", "test"):
        if split in metrics["splits"]:
            for lvl in ("frame_level", "video_level"):
                b = metrics["splits"][split][lvl]
                rows.append({"split": split, "level": lvl.split("_")[0], "n": b["n"],
                             **{lab: _fmt(b.get(k)) for k, lab in METRIC_KEYS}})
    for name, b in metrics.get("cross_dataset", {}).items():
        for lvl in ("frame_level", "video_level"):
            rows.append({"split": f"cross: {name}", "level": lvl.split("_")[0], "n": b[lvl]["n"],
                         **{lab: _fmt(b[lvl].get(k)) for k, lab in METRIC_KEYS}})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("'train' is a clean (no augmentation) re-evaluation of a random sample of training crops. "
               "A large train-test gap means over-fitting; cross-dataset rows show generalisation to unseen manipulations.")

    hist = metrics.get("train_history")
    if hist:
        h = pd.DataFrame(hist)
        fig = go.Figure()
        fig.add_scatter(x=h.epoch, y=h.train_acc, name="train acc (augmented)", line=dict(color="#818cf8"))
        fig.add_scatter(x=h.epoch, y=h.val_acc, name="val acc", line=dict(color="#22d3ee"))
        fig.add_scatter(x=h.epoch, y=h.val_auc, name="val AUC", line=dict(color="#f472b6"))
        fig.update_layout(title="Training history", xaxis_title="epoch", yaxis=dict(range=[0, 1.02]))
        st.plotly_chart(plotly_layout(fig, height=320), width="stretch")

    verdicts = test.get("app_video_verdicts")
    if verdicts:
        st.caption("How the app's own video rule answered on the test videos: "
                   + ", ".join(f"{k}: {v}" for k, v in verdicts.items()))


def _render_aigi() -> None:
    clf = get_aigi_classifier()
    arch_html = ""
    if clf is not None:
        i = clf.info
        blocks = i.extra.get("train_blocks", "?")
        arch_html = (stat("Backbone", "CLIP ViT-B/16") + stat("Parameters", "%.0fM" % (i.num_params / 1e6))
                     + stat("Fine-tuned", "last %s blocks" % blocks) + stat("Threshold", "%.3f" % i.threshold))
    glass('<div class="eyebrow">Architecture</div>'
          f'<div style="display:flex;gap:2rem;flex-wrap:wrap">{arch_html}</div>'
          '<div class="muted" style="margin-top:.6rem">OpenAI CLIP ViT-B/16 image encoder (via timm) with a single-logit head. '
          'Only the last transformer blocks are fine-tuned, which keeps CLIP\'s general visual features - the property that '
          'makes CLIP-based detectors generalise best to unseen generators. Every image is first resized (shorter side 512) '
          'and re-saved as JPEG, then 5 crops of 224 px are averaged.</div>')
    m_all = load_metrics("aigi")
    if not m_all:
        st.info("No evaluation results for the AI-image model are bundled yet. Run the AI-image Colab notebook and copy its "
                "metrics into `assets/metrics_aigi/`.")
        return
    model = m_all.get("model", {})
    counts = model.get("split_counts", {})
    glass('<div class="eyebrow">Dataset</div>'
          f'<div class="muted">{esc(model.get("dataset", ""))} · {esc(model.get("generators_in_train", "?"))} distinct generators '
          'in training. OpenFake test = generators and real sources not used for training; Community Forensics val/test = '
          'whole generators held out.</div>')
    if counts:
        st.dataframe(pd.DataFrame([{"split": s, "real": c.get("real"), "AI-generated": c.get("fake")} for s, c in counts.items()]),
                     width="stretch", hide_index=True)

    test = m_all["splits"]["test"]
    m = test["image_level"]
    st.caption(f"Test: {m['n']} images ({m['n_real']} real / {m['n_fake']} AI) · threshold {m_all['threshold']:.3f} · "
               f"evaluated {m_all['generated_utc']}")
    stat_row([(lab, f"{m[k]:.3f}" if k in m else "n/a") for k, lab in METRIC_KEYS[:5]])
    stat_row([("False positive rate", f"{m['false_positive_rate']:.3f}", "real flagged as AI"),
              ("False negative rate", f"{m['false_negative_rate']:.3f}", "AI images missed"),
              ("Balanced accuracy", f"{m['balanced_accuracy']:.3f}")])
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_cm_fig(m["confusion_matrix"], "Confusion matrix (test images)"), width="stretch")
    with c2:
        st.plotly_chart(_roc_fig([("test", m)]), width="stretch")

    if test.get("per_source"):
        st.markdown("##### Test results by data source")
        st.dataframe(pd.DataFrame([{"source": s, "n": b["n"], "real": b["n_real"], "AI": b["n_fake"],
                                    **{lab: _fmt(b.get(k)) for k, lab in METRIC_KEYS}} for s, b in test["per_source"].items()]),
                     width="stretch", hide_index=True)

    gens = test.get("per_generator", [])
    if gens:
        st.markdown("##### Detection rate per generator (test)")
        top = sorted(gens, key=lambda g: -g["images"])[:40]
        top = sorted(top, key=lambda g: g["detection_rate"])
        fig = go.Figure(go.Bar(y=[g["generator"][:40] for g in top], x=[g["detection_rate"] for g in top], orientation="h",
                               marker_color="#d946ef", text=[f"{g['detection_rate']:.0%} (n={g['images']})" for g in top],
                               textposition="outside"))
        fig.update_layout(xaxis=dict(range=[0, 1.15], title="share detected as AI-generated"))
        st.plotly_chart(plotly_layout(fig, height=120 + 22 * len(top)), width="stretch")

    wild = m_all.get("in_the_wild")
    if wild:
        st.markdown(f"##### In the wild: {wild['benchmark']}")
        st.caption("Independent benchmark with generators up to October 2026, real photos/clips, and WhatsApp / Instagram / "
                   "re-shared / messenger copies. Not used in training.")
        rows = []
        for media in ("images", "videos"):
            for variant, b in wild.get(media, {}).items():
                if variant == "per_generator_original":
                    continue
                rows.append({"media": media, "variant": variant, "n": b["n"], "real": b["n_real"], "AI": b["n_fake"],
                             **{lab: _fmt(b.get(k)) for k, lab in METRIC_KEYS}})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        pg = wild.get("images", {}).get("per_generator_original", [])
        if pg:
            pg = sorted(pg, key=lambda g: g["detection_rate"])
            fig = go.Figure(go.Bar(y=[g["generator"] for g in pg], x=[g["detection_rate"] for g in pg], orientation="h",
                                   marker_color="#818cf8", text=[f"{g['detection_rate']:.0%}" for g in pg], textposition="outside"))
            fig.update_layout(title="2026 generators (original images): share detected", xaxis=dict(range=[0, 1.15]))
            st.plotly_chart(plotly_layout(fig, height=120 + 24 * len(pg)), width="stretch")

    hist = m_all.get("train_history")
    if hist:
        h = pd.DataFrame(hist)
        fig = go.Figure()
        fig.add_scatter(x=h.epoch, y=h.train_acc, name="train acc (augmented)", line=dict(color="#818cf8"))
        fig.add_scatter(x=h.epoch, y=h.val_acc, name="val acc", line=dict(color="#22d3ee"))
        fig.add_scatter(x=h.epoch, y=h.val_auc, name="val AUC", line=dict(color="#f472b6"))
        fig.update_layout(title="Training history", xaxis_title="epoch", yaxis=dict(range=[0, 1.02]))
        st.plotly_chart(plotly_layout(fig, height=320), width="stretch")
