"""Dark navy 'forensic lab' theme: CSS + small HTML building blocks + Plotly layout defaults."""

from __future__ import annotations

import html

import streamlit as st

VERDICT_COLORS = {
    "Real": "#22c55e",
    "Fake": "#ef4444",
    "Face manipulated": "#ef4444",
    "AI-generated": "#d946ef",
    "Uncertain": "#f59e0b",
    "No face detected": "#94a3b8",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 600px at 10% -10%, rgba(99,102,241,.18), transparent 60%),
    radial-gradient(900px 500px at 110% 10%, rgba(14,165,233,.12), transparent 60%),
    #070d1f;
}
[data-testid="stSidebar"] { background: rgba(10,16,38,.92); border-right: 1px solid rgba(148,163,255,.10); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1250px; }

.glass {
  background: linear-gradient(145deg, rgba(255,255,255,.055), rgba(255,255,255,.02));
  border: 1px solid rgba(148,163,255,.16);
  border-radius: 18px; padding: 1.15rem 1.3rem; margin-bottom: 1rem;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 10px 30px rgba(0,0,0,.25);
  transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
.glass:hover { transform: translateY(-2px); border-color: rgba(129,140,248,.38); box-shadow: 0 14px 38px rgba(30,41,99,.45); }
.hero h1 { font-size: 2.35rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 .35rem 0;
  background: linear-gradient(90deg,#e0e7ff,#a5b4fc 45%,#67e8f9); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: #aab4d4; font-size: 1.02rem; margin: 0; }
.eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; color: #818cf8; font-weight: 700; margin-bottom: .35rem; }

.stat { display:flex; flex-direction:column; gap:.15rem; }
.stat .label { color:#8b95b8; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }
.stat .value { color:#eef2ff; font-size:1.45rem; font-weight:700; font-family:'JetBrains Mono', monospace; }
.stat .sub { color:#7c86a8; font-size:.78rem; }

.badge { display:inline-flex; align-items:center; gap:.45rem; padding:.28rem .8rem; border-radius:999px;
  font-weight:700; font-size:.85rem; border:1px solid currentColor; background: rgba(255,255,255,.04); }
.badge .dot { width:.55rem; height:.55rem; border-radius:50%; background: currentColor; box-shadow: 0 0 10px currentColor; }
.verdict { font-size: 2rem; font-weight: 800; letter-spacing: -.01em; margin: .2rem 0; }
.muted { color:#8b95b8; font-size:.88rem; }
.reason { color:#c7cee8; font-size:.9rem; margin:.15rem 0; }
.step { display:flex; gap:.8rem; align-items:flex-start; margin:.45rem 0; }
.step .n { flex:0 0 1.9rem; height:1.9rem; border-radius:50%; display:flex; align-items:center; justify-content:center;
  background: rgba(99,102,241,.18); color:#a5b4fc; font-weight:700; font-size:.85rem; border:1px solid rgba(129,140,248,.35); }
.status-dot { display:inline-block; width:.6rem; height:.6rem; border-radius:50%; margin-right:.45rem; }

div.stButton > button, div.stDownloadButton > button {
  border-radius: 12px; border: 1px solid rgba(129,140,248,.35); background: rgba(99,102,241,.14);
  transition: all .2s ease; font-weight: 600; }
div.stButton > button:hover, div.stDownloadButton > button:hover { background: rgba(99,102,241,.28); border-color:#818cf8; transform: translateY(-1px); }
[data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.03); border: 1px dashed rgba(129,140,248,.45); border-radius: 16px; }
[data-testid="stImage"] img { border-radius: 12px; }
[data-testid="stExpander"] { border-radius: 14px; border: 1px solid rgba(148,163,255,.14); background: rgba(255,255,255,.02); }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def hero(title: str, subtitle: str, eyebrow: str = "") -> None:
    eb = f'<div class="eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    st.markdown(f'<div class="hero">{eb}<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)
    st.write("")


def badge(label: str) -> str:
    color = VERDICT_COLORS.get(label, "#94a3b8")
    return f'<span class="badge" style="color:{color}"><span class="dot"></span>{esc(label)}</span>'


def stat(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{esc(sub)}</div>' if sub else ""
    return f'<div class="stat"><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div>{sub_html}</div>'


def glass(inner_html: str) -> None:
    st.markdown(f'<div class="glass">{inner_html}</div>', unsafe_allow_html=True)


def stat_row(items: list[tuple[str, str, str]] | list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            glass(stat(*item))


HEADLINES = {"Fake": "Manipulation detected", "Face manipulated": "Face manipulation detected",
             "AI-generated": "Looks AI-generated", "Real": "No manipulation detected",
             "Uncertain": "Inconclusive", "No face detected": "No face found"}


def verdict_card(label: str, headline: str | None, reasons: list[str], extra_html: str = "", eyebrow: str = "Verdict",
                 small: bool = False) -> None:
    color = VERDICT_COLORS.get(label, "#94a3b8")
    headline = headline or HEADLINES.get(label, label)
    reasons_html = "".join(f'<div class="reason">• {esc(r)}</div>' for r in reasons)
    size = ' style="font-size:1.3rem;color:' + color + '"' if small else f' style="color:{color}"'
    glass(
        f'<div class="eyebrow">{esc(eyebrow)}</div>{badge(label)}'
        f'<div class="verdict"{size}>{esc(headline)}</div>{extra_html}{reasons_html}'
    )


def plotly_layout(fig, height: int = 320, **kwargs):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
        font=dict(family="Inter, sans-serif", color="#cbd5f5"), **kwargs,
    )
    fig.update_xaxes(gridcolor="rgba(148,163,255,0.08)")
    fig.update_yaxes(gridcolor="rgba(148,163,255,0.08)")
    return fig
