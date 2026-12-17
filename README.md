---
title: Deepfake Detection Lab
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: Face-swap and AI-generated image/video detector
---

# Deepfake Detection – Image & Video Analyzer

An end-to-end computer-vision app with **two detectors**:

1. **Face-swap / re-enactment model** — finds every face, classifies each one as Real or Fake (EfficientNet-B0, trained on FaceForensics++).
2. **AI-generated image model** — looks at the whole image or video frame and estimates whether it was made by an image/video generator (CLIP ViT-B/16, trained on OpenFake v2.1 + Community Forensics, i.e. generators up to 2026 such as GPT-Image-2, Nano Banana Pro, Imagen 4, Midjourney 7, FLUX.2, Qwen-Image, Seedream and frames from Veo 3 / Wan / Kling).

Both are combined into one answer — **Real**, **Face manipulated**, **AI-generated** or **Uncertain** — explained with probabilities, a per-frame timeline and the suspicious timestamps.

- **Code:** https://github.com/RishiMaddheshiya/deepfake_detection_2.0
- **Live app:** `<add your Streamlit Cloud / Hugging Face Space URL>`
- **Model weights:** https://huggingface.co/metallurgical/deepfake-detector-effnet-b0 · https://huggingface.co/metallurgical/ai-image-detector-clip-vitb16
- **Demo video:** `<add link>` (recording guide: [DEMO_GUIDE.md](DEMO_GUIDE.md))

> The model is evidence, not proof. Read [Limitations](#limitations) before relying on a verdict.

## Features

| Image Analyzer | Video Analyzer |
|---|---|
| JPG / JPEG / PNG / WEBP upload with validation | MP4 / AVI / MOV upload (≤ 60 MB, ≤ 120 s) |
| YuNet face detection, bounding boxes, face crops | metadata: duration, FPS, resolution, frame count |
| Real / Fake probability and confidence per face | configurable frame sampling (8–64 frames) |
| image-level summary that lists conflicting faces | frame-level P(fake), confidence timeline (Plotly) |
| *Uncertain* when a score is near the threshold | suspicious-frame gallery with timestamps, CSV export |

Also: a dashboard with live model status and recent analyses, a **Model Performance** page that renders the real evaluation results (`assets/metrics/metrics.json`), and an About page.

## How it works

```mermaid
flowchart LR
    A[Upload image / video] --> B{Validate}
    B -->|video| C[Sample N frames evenly]
    B -->|image| D
    C --> D[YuNet face detection]
    D --> E[Square crop 1.3x box, 256 px]
    E --> F[Resize 224 px + ImageNet normalise]
    F --> G[EfficientNet-B0, 1 logit<br/>+ horizontal-flip TTA]
    G --> H[P fake per face]
    H --> I{Aggregate}
    I -->|image| J[Fake if any confident fake face<br/>Real if all confident real<br/>else Uncertain]
    I -->|video| K[frame score = max face score<br/>Fake only if mean ≥ threshold<br/>AND ≥30% frames suspicious]
```

The **same detector, crop rule and preprocessing** are used to build the training set and at inference time (`core/`), so the network always sees faces framed the way it was trained.

**Decision rules** (all in `config.py`)
- The decision threshold is calibrated on the validation split (Youden's J) and stored inside the checkpoint.
- A score within ±0.10 of the threshold is reported as **Uncertain**.
- A video is called **Fake** only if the mean frame score is above the threshold **and** at least 30 % of face-frames are suspicious, so one odd frame can never decide the result. Fewer than 4 frames with faces → **Uncertain**. No faces → no prediction.

## Model

| | |
|---|---|
| Backbone | EfficientNet-B0 (`timm`, ImageNet-pretrained), single-logit head, dropout 0.3 |
| Why | ~4 M parameters / ~16 MB, fast on a 2-vCPU free host; strong results on FF++ in the literature. XceptionNet (22 M) and ViT-B (86 M) were rejected for CPU latency and memory. |
| Input | 224 × 224 RGB face crop |
| Loss / optimiser | BCE with `pos_weight` (class balance), AdamW, one-cycle LR (10 % warm-up, cosine decay), grad-clip 2.0, mixed precision |
| Regularisation | early stopping on validation AUC (patience 3), augmentation below |
| Augmentation | random resized crop, horizontal flip, brightness/contrast/saturation/hue jitter, Gaussian blur, JPEG re-compression (q 35–95), down-up scaling (simulates small faces) |
| Face detector | OpenCV YuNet 2023mar (230 KB ONNX, bundled in `assets/`) |

## AI-generated image model

| | |
|---|---|
| Backbone | OpenAI CLIP ViT-B/16 image encoder (`timm: vit_base_patch16_clip_224.openai`), single-logit head |
| Why | CLIP features generalise far better to *unseen* generators than CNNs trained from ImageNet (UnivFD, Community Forensics). Only the last 4 of 12 blocks + head are fine-tuned, keeping CLIP's general knowledge |
| Preprocessing | every image (training, test, app) → shorter side 512 px → JPEG q95 → 5 crops of 224 px averaged (1 crop per video frame). This removes PNG-vs-JPEG and fixed-resolution shortcuts |
| Augmentation | random resized crops from native resolution to whole image, JPEG q30–95, blur, flip, mild colour jitter |
| Training | BCE, AdamW (backbone 3e-5, head 1e-3), one-cycle LR, ≤6 epochs, early stopping on val AUC; weights stored in fp16 (~170 MB) |

**Data (streamed, nothing downloaded in full):**
- [OpenFake v2.1](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (CC-BY-NC-4.0): proprietary — GPT-Image 1/1.5/2, Nano Banana / Pro, Imagen 3/4, Midjourney 6/7, Ideogram 2/3, Recraft, FLUX 1.1 Pro, Grok-2, DALL·E 3; open — SD 1.4–3.5, FLUX.1/2, Z-Image, Qwen-Image, Seedream, HiDream, Chroma, Kolors, Lumina, …; Civitai fine-tunes/LoRAs; frames from Veo 3, Wan 2.x, Kling, Hunyuan-Video, LTXV. Real: LAION + Pexels; its **test split uses held-out generators and held-out real sources** (DOCCI, ImageNet).
- [Community Forensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small) (CC-BY-NC-SA-4.0): 4,803 generators; generators are hashed into train/val/test so validation/test generators are never seen in training. Real: FFHQ, VISION, COCO, LHQ.
- Real frames of the FaceForensics++ YouTube videos (official identity split), so normal compressed video is learnt as real.
- Per split, no generator may supply more than 5 % of the AI images.

**In-the-wild test:** [frontier-image-video-bench-2026-10](https://huggingface.co/datasets/wasitaigeneratedcom/frontier-image-video-bench-2026-10) — 19 image generators and 12 video models up to October 2026, free-licensed real photos/clips, each also as WhatsApp / Instagram / re-shared / messenger copies. Not used for training; evaluated through the app's own pipeline.

## Dataset

**FaceForensics++ (c23)** — 1,000 YouTube videos plus their Deepfakes, Face2Face, FaceSwap and NeuralTextures versions (FaceShifter too if your copy has it). Chosen because it is the standard benchmark, contains both face-swap and face-reenactment methods, and fits a free Colab T4 GPU (~18 GB of video). Celeb-DF v2 is supported as a **cross-dataset** test set. DFDC (~470 GB) was too large for the available hardware; WildDeepfake has no per-identity split.

- Access: FF++ is released under the [FaceForensics Terms of Use](https://github.com/ondyari/FaceForensics) (research use; request access from the authors). The trained weights inherit those terms.
- Sampling: 32 frames per real video, 8 per fake video (per method) → roughly balanced classes.
- **Leakage prevention:** the official FF++ split (`training/splits/*.json`, 720/140/140 source videos) is applied at the *identity* level — an original video and every fake made from it always land in the same split. `training/dataset.py::check_no_leakage` fails training if any source id appears in two splits.

## Accuracy and performance notes

<!-- Paste the contents of assets/metrics/metrics.md here after running training/evaluate.py.
     Every number below must come from that file. Do not edit numbers by hand. -->

**Status: evaluation pending.** The numbers in this section are produced by `training/evaluate.py` on the held-out FF++ test split and are copied verbatim from `assets/metrics/metrics.md`. The app's *Model Performance* page reads the same `metrics.json`.

What is reported (frame level and video level):
accuracy · precision · recall · F1 · ROC-AUC · confusion matrix · false-positive rate · false-negative rate · balanced accuracy · per-method detection rate · test-set size and real/fake distribution.

- **Training vs. test accuracy:** the `train` row is a clean (no augmentation) re-evaluation of 4,000 random training crops; the running accuracy logged during training (with augmentation) is shown separately in `training_curves.png`. Compare it with the `test` row to judge over-fitting.
- **Unseen manipulations:** run the cross-dataset evaluation (Celeb-DF v2) and report it here. Expect a large drop — FF++-trained detectors typically generalise poorly to unseen generators.
- **Speed:** record the processing time shown in the app for an image and for a 24-frame video on the deployed CPU.

Plots: `assets/metrics/confusion_matrix.png`, `assets/metrics/roc_curve.png`, `assets/metrics/training_curves.png`.

**AI-generated image model:** same rule — numbers come only from `assets/metrics_aigi/metrics.md` (written by `training/evaluate.py` + `training/eval_in_the_wild.py`). Report the OpenFake held-out test, the Community Forensics held-out generators, the FF++ real-frame false-positive rate, and the in-the-wild table per variant (original vs WhatsApp/Instagram copies; videos vs messenger copies).

## Screenshots

Add after deployment (`assets/screenshots/`): dashboard, image result, video timeline, model performance.

## Project structure

```
app.py                      Streamlit entry point (st.navigation, 5 pages)
config.py                   all settings; every value can be overridden by env var / secret
core/
  face_detection.py         YuNet wrapper (thread-safe, downscales large images)
  preprocessing.py          face crop + model-input preparation (shared with training)
  frame_extraction.py       video metadata + frame-accurate sampling
  inference.py              batched CPU/GPU classifier with flip TTA
  aggregation.py            labels, Uncertain band, image / video verdict rules, combining both models
  aigi.py                   AI-image preprocessing (canonical resize + JPEG, multi-crop) and inference
models/
  model_loader.py           build network, load checkpoint (local file or HF Hub, weights_only)
  image_detector.py         image pipeline
  video_detector.py         video pipeline
components/                 Streamlit pages + dark theme (styling.py) + cached resources (shared.py)
utils/                      upload validation, drawing, temp-file cleanup
training/
  extract_faces.py          videos -> face crops + manifest.csv (resumable, multiprocess)
  dataset.py                datasets, augmentations, label + leakage checks
  train.py                  fine-tuning with early stopping, threshold calibration
  evaluate.py               metrics, plots, metrics.json / metrics.md
  colab_training.ipynb      face-swap model: real-data training run on a Google Colab T4 GPU
  prepare_aigi_data.py      AI-image model: stream OpenFake / Community Forensics / FF++ frames -> canonical JPEGs
  eval_in_the_wild.py       AI-image model: test on the independent 2026 benchmark through the app pipeline
  colab_aigi_training.ipynb AI-image model: the whole run on Colab
  splits/                   official FF++ train/val/test lists
assets/                     YuNet model, metrics/ (evaluation results)
Dockerfile                  Hugging Face Spaces (Docker SDK)
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The app downloads `model.pt` from the Hugging Face model repo on first use. To run offline, put the checkpoint at `weights/model.pt`. Without a checkpoint the app still opens but refuses to predict (it never shows made-up results).

## Train and evaluate

The easiest route is **`training/colab_training.ipynb`** on Google Colab (T4 GPU):

1. Nothing to upload: the notebook clones this GitHub repo (`REPO_SOURCE`). You can also point it at a copy of the folder on your Drive.
2. Open the notebook in Colab → *Runtime → Change runtime type → T4 GPU*.
3. Add the secret `HF_TOKEN` (write access) under the 🔑 icon and enable notebook access.
4. Check the settings cell, run once with `QUICK_RUN = True` (~15 min) to test, then with `QUICK_RUN = False`.

Data comes from one of three sources (`DATA_SOURCE`): the public FF++ c23 mirror
[`bitmind/FaceForensicsC23`](https://huggingface.co/datasets/bitmind/FaceForensicsC23) (17.9 GB zip, the default),
a Kaggle dataset, or your own copy on Drive. Face crops are backed up to Drive after each method and training
saves `last.pt` after every epoch, so after a disconnect you simply *Run all* again.
Expected time on a free T4: download ~10 min, face extraction ~1 h, training ~30–60 min, evaluation ~5 min.

**AI-generated image model:** `training/colab_aigi_training.ipynb` (same setup; ~1.5–2.5 h on a free T4: streaming ~45–90 min depending on download speed, training ~30–45 min, evaluation ~15 min). Its commands:

```bash
python -m training.prepare_aigi_data --out aigi --ffpp-root <ffpp real videos>
python -m training.train --task aigi --manifest aigi/manifest.csv --out run_aigi --resume
python -m training.evaluate --checkpoint run_aigi/model.pt --manifest aigi/manifest.csv --history run_aigi/history.json --out eval_aigi
python -m training.eval_in_the_wild --aigi-checkpoint run_aigi/model.pt --face-checkpoint run/model.pt --metrics eval_aigi/metrics.json
```

The face-swap notebook runs these commands (they also work on any machine with a GPU):

```bash
pip install -r requirements-train.txt
python -m training.extract_faces --root <ffpp_c23_root> --out faces --max-span-frames 300
python -m training.train    --manifest faces/manifest.csv --out run --resume       # EfficientNet-B0, ≤12 epochs
python -m training.evaluate --checkpoint run/model.pt --manifest faces/manifest.csv \
       --history run/history.json --train-sample 4000 --out outputs/eval
# optional cross-dataset test
python -m training.extract_faces --root <celeb_df_root> --layout folders --out celebdf
python -m training.evaluate ... --cross "Celeb-DF v2" celebdf/manifest.csv
```
Then copy `outputs/eval/{metrics.json,metrics.md,*.png,classification_report.txt}` into `assets/metrics/` and commit them.

Upload the weights (the notebook does this for you):
```bash
huggingface-cli upload metallurgical/deepfake-detector-effnet-b0 run/model.pt model.pt
```

## Deployment

The code is ready for both targets; weights always come from the Hugging Face **model** repo, so no checkpoint is committed to git.

**Streamlit Community Cloud (free)**
1. Push this repo to GitHub.
2. share.streamlit.io → *Create app* → repo, branch `main`, main file `app.py`; *Advanced settings* → Python 3.12.
3. Secrets (optional): `MODEL_REPO_ID`, `HF_TOKEN` (only for a private model repo), `GITHUB_URL`, `SPACE_URL` — see `.streamlit/secrets.toml.example`.

**Hugging Face Spaces (Docker SDK)**
Hugging Face deprecated the built-in Streamlit SDK in April 2025, so this repo ships a `Dockerfile` and the README header above uses `sdk: docker` / `app_port: 8501`. Note that Hugging Face's docs now say Docker/Gradio Spaces need a paid plan even on CPU Basic hardware.
1. Create a Space → SDK **Docker** → blank template, hardware **CPU basic**.
2. `git remote add space https://huggingface.co/spaces/<user>/deepfake-detection && git push space main`
3. Space *Settings → Variables and secrets*: same keys as above.

**Verify the live URL** before calling it deployed: dashboard shows *Model status: Ready* · an image returns face boxes + probabilities · a short video returns the timeline and suspicious frames · Model Performance shows the metrics.

CPU notes: the AI-image model adds ~170 MB of download and ~350 MB of RAM; an image takes ~1.5 s and a 24-frame video ~8 s on 2 vCPUs (measured locally). If it is missing, the app keeps working with the face model only. `requirements.txt` pulls CPU-only PyTorch wheels; the model and detector are cached with `st.cache_resource` and loaded lazily; image results are cached with `st.cache_data`; videos are processed from a temp file that is always deleted, only sampled frames are decoded, and all face crops are classified in batches.

## Limitations

- Trained on one benchmark (FF++). Performance on other generators, heavy re-compression, filters, beauty apps or unusual lighting is lower — check the cross-dataset numbers.
- The AI-image model judges the whole picture. Small AI edits inside a real photo (in-painting, object removal), screenshots, heavy filters and very new generators released after the training data can be missed; audio and voice clones are out of scope.
- AI-video detection is frame-based (no motion cues); messenger re-compression lowers accuracy — see the in-the-wild table.
- Faces smaller than 64 px, in profile, blurred or occluded are less reliable (the app flags small faces).
- Frames are classified independently; no temporal model.
- A video's frame score uses its most suspicious face, which is cautious but can raise false positives in crowded scenes.

## Future improvements

- Train on more diverse data (Celeb-DF, DFDC subset, DeeperForensics) and add a temporal model over face tracks.
- Add AI-edit (in-painting) localisation and a temporal model for AI video.
- Grad-CAM heatmaps to show which facial regions drove the decision.
- Face tracking so multi-person videos get one verdict per person.
- ONNX / int8 export for faster CPU inference.

## Acknowledgements

FaceForensics++ (Rössler et al., ICCV 2019) · OpenFake (Livernoche et al., 2025) · Community Forensics (Park & Owens, CVPR 2025) · WasItAIGenerated frontier benchmark · OpenAI CLIP · OpenCV YuNet · timm · Streamlit · Hugging Face.
