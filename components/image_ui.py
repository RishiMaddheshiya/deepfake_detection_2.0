"""Image Analyzer page."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import config
from components.shared import add_history, get_aigi_classifier, get_classifier, get_detector, require_model
from components.styling import badge, esc, glass, hero, plotly_layout, stat_row, verdict_card
from models.image_detector import ImageResult, analyze_image
from utils.helpers import sha1_bytes, to_png_bytes
from utils.validators import ValidationError, load_image


@st.cache_data(show_spinner=False, max_entries=16, hash_funcs={bytes: sha1_bytes})
def _cached_analysis(name: str, data: bytes, model_sources: str) -> ImageResult:
    """Cached on the file hash + loaded models, so re-renders never recompute."""
    rgb = load_image(name, data)
    return analyze_image(rgb, get_detector(), get_classifier(), get_aigi_classifier())


def _prob_chart(res: ImageResult) -> go.Figure:
    names = [f"Face #{i}" for i in range(1, len(res.faces) + 1)]
    fig = go.Figure()
    fig.add_bar(y=names, x=[f.real_prob for f in res.faces], name="Real", orientation="h", marker_color="#22c55e")
    fig.add_bar(y=names, x=[f.fake_prob for f in res.faces], name="Fake", orientation="h", marker_color="#ef4444")
    fig.add_vline(x=res.threshold, line_dash="dash", line_color="#a5b4fc",
                  annotation_text=f"threshold {res.threshold:.2f}", annotation_position="top")
    fig.update_layout(barmode="stack", xaxis=dict(range=[0, 1], title="probability"), legend=dict(orientation="h", y=1.15))
    return plotly_layout(fig, height=110 + 48 * len(res.faces))


def render() -> None:
    st.session_state["_page"] = "image"
    hero("Image Analyzer", "Two checks: is any face swapped or re-enacted, and does the whole image look AI-generated?",
         "Forensics · Image")

    up = st.file_uploader("Upload an image", type=list(config.IMAGE_EXTENSIONS),
                          help=f"JPG, JPEG, PNG or WEBP, up to {config.MAX_IMAGE_MB} MB.")
    if up is None:
        glass('<div class="muted">Tip: frontal, well-lit faces of at least 64 px give the most reliable results. '
              "The face model was trained on face-swap / re-enactment fakes (FaceForensics++); the AI-image model on "
              "images from modern generators (OpenFake, Community Forensics).</div>")
        return
    resources = require_model()
    if resources is None:
        return

    data = up.getvalue()
    try:
        with st.spinner("Detecting faces and running the classifier..."):
            sources = " + ".join(m.info.source for m in resources[1:] if m is not None)
            res = _cached_analysis(up.name, data, sources)
    except ValidationError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # never show a stack trace to users
        st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
        return

    key = f"img_{sha1_bytes(data)}"
    if st.session_state.get("_last_logged") != key:
        st.session_state["_last_logged"] = key
        add_history("Image", up.name, res.verdict.label, res.verdict.score, f"{len(res.faces)} face(s)")

    v = res.verdict
    conf = f'<div class="muted">Confidence {v.confidence:.1%}</div>' if v.confidence is not None else ""
    verdict_card(v.label, None, v.reasons, conf, eyebrow="Overall verdict")

    c_face, c_ai = st.columns(2)
    with c_face:
        fv = res.face_verdict
        extra = f'<div class="muted">highest face P(fake) {fv.score:.3f} · threshold {res.threshold:.2f}</div>' if fv.score is not None else ""
        verdict_card(fv.label, None, fv.reasons, extra, eyebrow="Check 1 · Face swap / re-enactment", small=True)
    with c_ai:
        if res.aigi_verdict is None:
            glass('<div class="eyebrow">Check 2 · AI-generated image</div><div class="muted">Model not loaded.</div>')
        else:
            av = res.aigi_verdict
            label = {"Fake": "AI-generated"}.get(av.label, av.label)
            extra = (f'<div class="muted">P(AI-generated) {res.aigi_prob:.3f} · threshold {res.aigi_threshold:.2f} · '
                     f'average of {config.AIGI_CROPS_IMAGE} crops</div>')
            verdict_card(label, None, [], extra, eyebrow="Check 2 · AI-generated image", small=True)

    stat_row([("Faces", str(len(res.faces))), ("Resolution", f"{res.width}×{res.height}"),
              ("P(AI-generated)", "n/a" if res.aigi_prob is None else f"{res.aigi_prob:.3f}"),
              ("Processing time", f"{res.elapsed_s:.2f}s")])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Original")
        st.image(up.getvalue(), width="stretch")
    with c2:
        st.markdown("##### Detected faces")
        st.image(res.annotated, width="stretch")
        st.download_button("Download annotated image", to_png_bytes(res.annotated),
                           file_name=f"analysis_{up.name.rsplit('.', 1)[0]}.png", mime="image/png")

    if not res.faces:
        st.info("No face was detected, so the face-swap check was skipped"
                + ("" if res.aigi_verdict is not None else " and no prediction was made") + ".")
        return

    st.markdown("##### Real / Fake probability per face")
    st.plotly_chart(_prob_chart(res), width="stretch")

    st.markdown("##### Extracted faces")
    cols = st.columns(min(4, len(res.faces)))
    for i, f in enumerate(res.faces):
        with cols[i % len(cols)]:
            st.image(f.crop, caption=f"Face #{i + 1}", width="stretch")
            label = "Uncertain" if f.uncertain else f.label
            notes = []
            if f.uncertain:
                notes.append(f"leans {f.label}")
            if f.low_res:
                notes.append("low resolution")
            glass(f"{badge(label)}"
                  f'<div class="reason">Real {f.real_prob:.1%} · Fake {f.fake_prob:.1%}</div>'
                  f'<div class="muted">confidence {f.confidence:.1%} · face {int(f.box.w)}×{int(f.box.h)}px '
                  f'· detector {f.box.score:.2f}{" · " + esc(", ".join(notes)) if notes else ""}</div>')
