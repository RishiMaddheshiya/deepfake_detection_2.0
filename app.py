"""Deepfake Detection - Image & Video Analyzer (Streamlit entry point).

Run locally:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Deepfake Detection Lab", page_icon="🛡️", layout="wide")

from components import about, dashboard, image_ui, performance, video_ui  # noqa: E402
from components.shared import PAGES  # noqa: E402
from components.styling import inject_css  # noqa: E402

inject_css()

PAGES.update(
    dashboard=st.Page(dashboard.render, title="Dashboard", icon=":material/space_dashboard:", default=True),
    image=st.Page(image_ui.render, title="Image Analyzer", icon=":material/image_search:", url_path="image"),
    video=st.Page(video_ui.render, title="Video Analyzer", icon=":material/movie:", url_path="video"),
    performance=st.Page(performance.render, title="Model Performance", icon=":material/monitoring:", url_path="performance"),
    about=st.Page(about.render, title="About Project", icon=":material/info:", url_path="about"),
)

with st.sidebar:
    st.markdown("### 🛡️ Deepfake Detection Lab")
    st.caption("Detects swapped / re-enacted faces and AI-generated images in photos and short videos.")

st.navigation(list(PAGES.values())).run()

with st.sidebar:
    st.divider()
    st.caption("Results are probabilistic evidence, not proof.")
