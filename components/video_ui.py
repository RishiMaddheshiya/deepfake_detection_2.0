"""Video Analyzer page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from components.shared import add_history, require_model
from components.styling import glass, hero, plotly_layout, stat_row, verdict_card
from core.frame_extraction import read_metadata
from models.video_detector import VideoResult, analyze_video
from utils.helpers import fmt_seconds, sha1_bytes, temp_file
from utils.validators import ValidationError, check_video_upload


@st.cache_data(show_spinner=False, max_entries=8)
def _metadata(digest: str, suffix: str, data: bytes):
    with temp_file(data, suffix) as path:
        return read_metadata(path)


def _timeline(res: VideoResult) -> go.Figure:
    with_face = res.frames_with_faces
    no_face = [f for f in res.frames if f.score is None]
    fig = go.Figure()
    fig.add_hrect(y0=res.threshold, y1=1, fillcolor="rgba(239,68,68,0.07)", line_width=0)
    if res.aigi_threshold is not None:
        fig.add_scatter(x=[f.timestamp for f in res.frames], y=[f.aigi_score for f in res.frames], mode="lines+markers",
                        name="P(AI-generated) per frame", line=dict(color="#d946ef", width=2, dash="dot"),
                        marker=dict(size=6, color="#d946ef"),
                        hovertemplate="t=%{x:.2f}s<br>P(AI-generated)=%{y:.3f}<extra></extra>")
        fig.add_hline(y=res.aigi_threshold, line_dash="dash", line_color="#d946ef",
                      annotation_text=f"AI threshold {res.aigi_threshold:.2f}", annotation_position="top left")
    fig.add_scatter(
        x=[f.timestamp for f in with_face], y=[f.score for f in with_face], mode="lines+markers", name="face P(fake) per frame",
        line=dict(color="#818cf8", width=2), marker=dict(size=9, color=[f.score for f in with_face],
                                                            colorscale=[[0, "#22c55e"], [0.5, "#f59e0b"], [1, "#ef4444"]],
                                                            cmin=0, cmax=1, line=dict(width=1, color="#0b1020")),
        customdata=[[f.index, len(f.faces)] for f in with_face],
        hovertemplate="t=%{x:.2f}s · frame %{customdata[0]}<br>P(fake)=%{y:.3f} · faces %{customdata[1]}<extra></extra>",
    )
    if no_face:
        fig.add_scatter(x=[f.timestamp for f in no_face], y=[0] * len(no_face), mode="markers", name="no face",
                        marker=dict(symbol="x", size=8, color="#64748b"),
                        hovertemplate="t=%{x:.2f}s · no face<extra></extra>")
    if res.stats.get("mean") is not None:
        fig.add_hline(y=res.stats["mean"], line_dash="dot", line_color="#67e8f9",
                      annotation_text=f"mean {res.stats['mean']:.2f}", annotation_position="bottom left")
    fig.add_hline(y=res.threshold, line_dash="dash", line_color="#ef4444",
                  annotation_text=f"face threshold {res.threshold:.2f}", annotation_position="top right")
    fig.update_layout(xaxis_title="time (s)", yaxis=dict(title="score (probability)", range=[-0.03, 1.03]),
                      legend=dict(orientation="h", y=1.12))
    return plotly_layout(fig, height=360)


def _frame_table(res: VideoResult) -> pd.DataFrame:
    rows = []
    for f in res.frames:
        rows.append({
            "frame": f.index, "time_s": round(f.timestamp, 3), "timestamp": fmt_seconds(f.timestamp),
            "faces": len(f.faces), "max_face_p_fake": None if f.score is None else round(f.score, 4),
            "face_label": "no face" if f.score is None else ("Fake" if f.score >= res.threshold else "Real"),
            "p_ai_generated": None if f.aigi_score is None else round(f.aigi_score, 4),
            "per_face_p_fake": ", ".join(f"{x.fake_prob:.3f}" for x in f.faces),
        })
    return pd.DataFrame(rows)


def render() -> None:
    st.session_state["_page"] = "video"
    hero("Video Analyzer", "Frames are sampled evenly; each frame gets a face-swap score and an AI-generated score, "
         "combined into one verdict.", "Forensics · Video")

    up = st.file_uploader("Upload a short video", type=list(config.VIDEO_EXTENSIONS),
                          help=f"MP4, AVI or MOV, up to {config.MAX_VIDEO_MB} MB and {config.MAX_VIDEO_SECONDS}s.")
    if up is None:
        glass('<div class="muted">A video is called Fake only when the average score is above the threshold <b>and</b> '
              f"at least {config.MIN_SUSPICIOUS_FRACTION:.0%} of face-frames are suspicious, so one odd frame cannot flip the verdict.</div>")
        return

    data = up.getvalue()
    try:
        suffix = check_video_upload(up.name, data)
        meta = _metadata(sha1_bytes(data), suffix, data)
    except (ValidationError, ValueError) as exc:
        st.error(str(exc))
        return

    left, right = st.columns([1.15, 1])
    with left:
        st.video(data)
        if suffix != ".mp4":
            st.caption("Browsers may not preview AVI/MOV files; the analysis still works.")
    with right:
        stat_row([("Duration", f"{meta.duration:.1f}s"), ("FPS", f"{meta.fps:.1f}")])
        stat_row([("Resolution", f"{meta.width}×{meta.height}"), ("Frames", f"{meta.frame_count}")])
        too_long = meta.duration > config.MAX_VIDEO_SECONDS
        if too_long:
            st.error(f"This video is longer than {config.MAX_VIDEO_SECONDS}s. Please trim it first.")
        n_frames = st.slider("Frames to sample", config.MIN_SAMPLED_FRAMES, config.MAX_SAMPLED_FRAMES,
                             min(config.DEFAULT_SAMPLED_FRAMES, meta.frame_count), step=4,
                             help="More frames = steadier verdict but slower on CPU.")
        go_btn = st.button("Analyze video", type="primary", width="stretch", disabled=too_long)

    key = f"{sha1_bytes(data)}_{n_frames}"
    results: dict = st.session_state.setdefault("video_results", {})
    if go_btn and key not in results:
        resources = require_model()
        if resources is None:
            return
        bar = st.progress(0.0, text="Starting...")
        try:
            with temp_file(data, suffix) as path:
                det, clf, aigi = resources
                res = analyze_video(path, det, clf, n_frames=n_frames, aigi=aigi,
                                    progress=lambda p, t: bar.progress(min(p, 1.0), text=t))
        except Exception as exc:
            bar.empty()
            st.error(f"Analysis failed: {exc}")
            return
        bar.empty()
        results.clear()  # keep only the latest video in memory
        results[key] = res
        add_history("Video", up.name, res.verdict.label, res.verdict.score,
                    f"{len(res.frames_with_faces)}/{len(res.frames)} frames with faces")
    res: VideoResult | None = results.get(key)
    if res is None:
        return

    v = res.verdict
    extra = f'<div class="muted">Confidence {v.confidence:.1%}</div>' if v.confidence is not None else ""
    verdict_card(v.label, None, v.reasons, extra, eyebrow="Overall verdict")
    c_face, c_ai = st.columns(2)
    with c_face:
        verdict_card(res.face_verdict.label, None, res.face_verdict.reasons, eyebrow="Check 1 · Face swap / re-enactment", small=True)
    with c_ai:
        if res.aigi_verdict is None:
            glass('<div class="eyebrow">Check 2 · AI-generated video</div><div class="muted">Model not loaded.</div>')
        else:
            label = {"Fake": "AI-generated"}.get(res.aigi_verdict.label, res.aigi_verdict.label)
            verdict_card(label, None, res.aigi_verdict.reasons, eyebrow="Check 2 · AI-generated video", small=True)
    s = res.stats
    stat_row([("Frames sampled", str(s["frames_sampled"])), ("Frames with faces", str(s["frames_scored"])),
              ("Faces detected", str(s["faces_detected"])),
              ("Face-flagged frames", f"{s.get('suspicious_frames', 0)}", f"{s.get('suspicious_fraction', 0):.0%} of face-frames"),
              ("AI-flagged frames", f"{res.aigi_stats.get('suspicious_frames', 0)}" if res.aigi_verdict else "n/a",
               f"{res.aigi_stats.get('suspicious_fraction', 0):.0%} of frames" if res.aigi_verdict else ""),
              ("Processing time", f"{res.elapsed_s:.1f}s")])

    if not res.frames_with_faces and res.aigi_verdict is None:
        st.info("No face was found in any sampled frame, so no prediction was made. Try more frames or a clip with a visible face.")
        return

    st.markdown("##### Frame confidence timeline")
    st.plotly_chart(_timeline(res), width="stretch")

    sus = sorted(res.suspicious_frames(), key=lambda f: max(f.score or 0, f.aigi_score or 0), reverse=True)
    st.markdown(f"##### Suspicious frames ({len(sus)})")
    if not sus:
        st.caption("No sampled frame scored above the threshold.")
    else:
        cols = st.columns(4)
        for i, f in enumerate(sus[:12]):
            with cols[i % 4]:
                cap = f"{fmt_seconds(f.timestamp)} · frame {f.index}"
                if f.score is not None:
                    cap += f" · face {f.score:.2f}"
                if f.aigi_score is not None:
                    cap += f" · AI {f.aigi_score:.2f}"
                st.image(f.thumbnail, caption=cap, width="stretch")

    with st.expander("All sampled frames"):
        cols = st.columns(6)
        for i, f in enumerate(res.frames):
            with cols[i % 6]:
                cap = ("no face" if f.score is None else f"face {f.score:.2f}") + (
                    "" if f.aigi_score is None else f" · AI {f.aigi_score:.2f}")
                st.image(f.thumbnail, caption=f"{fmt_seconds(f.timestamp)} · {cap}", width="stretch")

    st.markdown("##### Frame-level predictions")
    table = _frame_table(res)
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Download frame predictions (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"frames_{up.name.rsplit('.', 1)[0]}.csv", mime="text/csv")
