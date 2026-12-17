"""About page."""

from __future__ import annotations

import streamlit as st

import config
from components.styling import esc, glass, hero


def render() -> None:
    st.session_state["_page"] = "about"
    hero("About this project", "An end-to-end computer-vision pipeline for spotting manipulated faces and AI-generated images.", "Project")

    glass('<div class="eyebrow">Problem</div>'
          "Face-swap and face-reenactment tools can put words in anyone's mouth. Telling a manipulated face from a real one "
          "by eye is increasingly hard, especially after social-media compression. This app shows how far a compact, "
          "CPU-friendly classifier trained on a public benchmark can go — and where it stops working.")

    glass('<div class="eyebrow">Methodology</div>'
          '<div class="step"><div class="n">1</div><div><b>Data.</b> FaceForensics++ (c23): 1,000 YouTube videos and their '
          "Deepfakes, Face2Face, FaceSwap and NeuralTextures (+ FaceShifter where available) versions. The official split keeps "
          "every identity in exactly one of train / val / test, so test faces are never seen in training.</div></div>"
          '<div class="step"><div class="n">2</div><div><b>Faces.</b> Frames are sampled evenly; YuNet finds the face; a square crop '
          "of 1.3× the box is saved at 256 px. The app uses the identical detector and crop.</div></div>"
          '<div class="step"><div class="n">3</div><div><b>Training.</b> EfficientNet-B0 (ImageNet weights) fine-tuned with BCE loss, '
          "AdamW, one-cycle LR schedule, early stopping on validation AUC, and augmentation: flips, random crops, colour jitter, "
          "blur, JPEG re-compression and down-scaling.</div></div>"
          '<div class="step"><div class="n">4</div><div><b>Decision.</b> The threshold is calibrated on validation data. Scores within '
          f"±{config.UNCERTAIN_MARGIN:.2f} of it are reported as Uncertain. Videos need both a high mean score and ≥"
          f"{config.MIN_SUSPICIOUS_FRACTION:.0%} suspicious frames to be called Fake.</div></div>"
          '<div class="step"><div class="n">5</div><div><b>AI-generated images.</b> A second model - CLIP ViT-B/16 with its last 4 blocks '
          "fine-tuned - is trained on OpenFake v2.1 (GPT-Image-2, Nano Banana Pro, Imagen 4, Midjourney 7, FLUX.2, Qwen-Image, video-model "
          "frames, ...) and Community Forensics (4,803 generators), plus real FF++ video frames. Images are resized and re-saved as JPEG "
          "first so file format and resolution cannot give the answer away.</div></div>"
          '<div class="step"><div class="n">6</div><div><b>Evaluation.</b> Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, '
          "FPR / FNR on held-out data, held-out generators, and an independent October-2026 benchmark with WhatsApp / Instagram copies "
          "- see Model Performance.</div></div>")

    glass('<div class="eyebrow">Technology stack</div>'
          "Python · PyTorch · timm · OpenAI CLIP ViT-B/16 · OpenCV (YuNet) · NumPy · Pillow · scikit-learn · Pandas · Streamlit · Plotly · "
          "Hugging Face Hub (weights) · Docker on Hugging Face Spaces / Streamlit Community Cloud · Google Colab GPU (training)")

    glass('<div class="eyebrow">Limitations</div>'
          "<div class='reason'>• Trained on one benchmark. Accuracy on FF++ test data does not carry over fully to other generators, "
          "heavy compression, filters, or very different lighting; check the cross-dataset numbers before trusting a verdict.</div>"
          "<div class='reason'>• The AI-image model can miss small AI edits inside real photos, heavily filtered images and generators "
          "released after its training data; AI video is judged frame by frame. Audio / voice clones are out of scope.</div>"
          "<div class='reason'>• Small (&lt;64 px), profile, blurred or occluded faces are less reliable.</div>"
          "<div class='reason'>• A model score is evidence, not proof. Do not use it as the sole basis for accusing anyone.</div>")

    links = []
    if config.GITHUB_URL:
        links.append(f'<a href="{esc(config.GITHUB_URL)}" target="_blank">GitHub repository</a>')
    if config.SPACE_URL:
        links.append(f'<a href="{esc(config.SPACE_URL)}" target="_blank">Live app</a>')
    links.append(f'<a href="https://huggingface.co/{esc(config.MODEL_REPO_ID)}" target="_blank">Face model weights</a>')
    links.append(f'<a href="https://huggingface.co/{esc(config.AIGI_MODEL_REPO_ID)}" target="_blank">AI-image model weights</a>')
    glass('<div class="eyebrow">Links</div>' + " · ".join(links))
