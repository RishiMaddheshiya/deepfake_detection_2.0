"""Dashboard page: intro, model status, shortcuts, recent analyses."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.shared import PAGES, get_aigi_classifier, get_classifier, load_metrics, model_error_box
from components.styling import esc, glass, hero, stat


def _status_card() -> None:
    clf = get_classifier()
    if clf is None:
        glass('<div class="eyebrow">Face-swap model</div><span class="status-dot" style="background:#ef4444"></span>'
              '<b>Not loaded</b><div class="muted">Predictions are disabled until a trained checkpoint is available.</div>')
        model_error_box()
        return
    i = clf.info
    glass(
        '<div class="eyebrow">Face-swap model</div>'
        '<span class="status-dot" style="background:#22c55e;box-shadow:0 0 10px #22c55e"></span><b>Ready</b>'
        f'<div class="muted" style="margin-top:.4rem">{esc(i.arch)} · {i.num_params / 1e6:.1f}M parameters · '
        f'{i.img_size}px input · runs on <b>{esc(i.device.upper())}</b></div>'
        f'<div class="muted">decision threshold {i.threshold:.3f} · trained on {esc(i.extra.get("dataset", "n/a"))}</div>'
        f'<div class="muted">weights: {esc(i.source)}</div>'
    )
    a = get_aigi_classifier()
    if a is None:
        glass('<div class="eyebrow">AI-generated-image model</div><span class="status-dot" style="background:#f59e0b"></span>'
              '<b>Not loaded</b><div class="muted">Only face manipulation is checked until this model is available.</div>')
        return
    glass(
        '<div class="eyebrow">AI-generated-image model</div>'
        '<span class="status-dot" style="background:#22c55e;box-shadow:0 0 10px #22c55e"></span><b>Ready</b>'
        f'<div class="muted" style="margin-top:.4rem">{esc(a.info.arch)} · {a.info.num_params / 1e6:.0f}M parameters · '
        f'{a.info.extra.get("generators_in_train", "?")} generators in training · threshold {a.info.threshold:.3f}</div>'
        f'<div class="muted">weights: {esc(a.info.source)}</div>'
    )


def render() -> None:
    st.session_state["_page"] = "dashboard"
    hero("Deepfake Detection Lab",
         "Two detectors in one app: a face model for swapped / re-enacted faces and a CLIP model for fully "
         "AI-generated images and video frames.", "Image & Video Analyzer")

    left, right = st.columns([1.35, 1])
    with left:
        glass(
            '<div class="eyebrow">How it works</div>'
            '<div class="step"><div class="n">1</div><div>Faces are located with the YuNet detector.</div></div>'
            '<div class="step"><div class="n">2</div><div>Each face is cropped with a fixed margin and resized to 224 px.</div></div>'
            '<div class="step"><div class="n">3</div><div>The face model outputs P(fake) per face; the AI-image model looks at the whole image and outputs P(AI-generated).</div></div>'
            '<div class="step"><div class="n">4</div><div>Scores near a threshold are reported as <i>Uncertain</i>; videos combine many frames, so one odd frame cannot decide the result.</div></div>'
        )
        b1, b2 = st.columns(2)
        if b1.button("Analyze an image", type="primary", width="stretch"):
            st.switch_page(PAGES["image"])
        if b2.button("Analyze a video", type="primary", width="stretch"):
            st.switch_page(PAGES["video"])
    with right:
        _status_card()
        metrics = load_metrics()
        if metrics:
            t = metrics["splits"]["test"]
            f, v = t["frame_level"], t["video_level"]
            tiles = [
                stat("Video AUC", "%.3f" % v.get("roc_auc", float("nan")), "%d videos" % v["n"]),
                stat("Video accuracy", "%.1f%%" % (100 * v["accuracy"])),
                stat("Frame AUC", "%.3f" % f.get("roc_auc", float("nan")), "%d face crops" % f["n"]),
            ]
            glass('<div class="eyebrow">Face model · test results</div>'
                  '<div style="display:flex;gap:1.6rem;flex-wrap:wrap">' + "".join(tiles) + "</div>")
        am = load_metrics("aigi")
        if am:
            m = am["splits"]["test"]["image_level"]
            tiles = [stat("Test AUC", "%.3f" % m.get("roc_auc", float("nan")), "%d images" % m["n"]),
                     stat("Accuracy", "%.1f%%" % (100 * m["accuracy"]))]
            wild = am.get("in_the_wild", {}).get("images", {}).get("original")
            if wild:
                tiles.append(stat("2026 benchmark AUC", "%.3f" % wild.get("roc_auc", float("nan")), "unseen generators"))
            glass('<div class="eyebrow">AI-image model · test results</div>'
                  '<div style="display:flex;gap:1.6rem;flex-wrap:wrap">' + "".join(tiles) + "</div>")
        if metrics or am:
            if st.button("See full model performance", width="stretch"):
                st.switch_page(PAGES["performance"])
        if not metrics:
            glass('<div class="eyebrow">Evaluation</div><div class="muted">No evaluation results are bundled yet '
                  '(expected at <code>assets/metrics/metrics.json</code>).</div>')

    st.markdown("##### Recent analyses (this session)")
    hist = st.session_state.get("history", [])
    if hist:
        st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True)
        if st.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.caption("Nothing analysed yet. Results from the Image and Video Analyzer appear here.")
