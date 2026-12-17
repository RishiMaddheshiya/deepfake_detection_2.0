# 2-minute demo video – recording guide

Record only after the trained model is deployed, so every prediction on screen is real.

**Prepare** (5 minutes before recording)
- Open the live app URL and the GitHub repo in two browser tabs; zoom the browser to 110 %.
- Pick test media you did *not* train on: one real photo, one face-swapped image, and a 10–20 s video (a FaceForensics++ **test-split** clip works well — it is identity-disjoint from training). Note which are real and which are fake so you can say it on camera.
- Analyse each once beforehand so the model is warm (first load downloads the weights).
- Recorder: OBS Studio or the Windows Game Bar (`Win + Alt + R`), 1920×1080, 30 fps, microphone on.

| Time | Screen | What to say |
|---|---|---|
| 0:00–0:15 | Dashboard | "Deepfakes swap or re-animate faces. This app detects manipulated faces in images and short videos, running a fine-tuned EfficientNet on CPU." |
| 0:15–0:35 | Dashboard → sidebar pages | Point at *Model status: Ready*, the test-result tiles, then name the five pages. |
| 0:35–1:00 | Image Analyzer | Upload the fake image: show boxes, extracted faces, Real/Fake bars, confidence, processing time. Upload the real photo and show the contrast. |
| 1:00–1:30 | Video Analyzer | Upload the clip, show metadata, set 24 frames, press *Analyze*. Walk through the timeline, threshold line, suspicious frames with timestamps, and the frame table / CSV button. Mention that one bad frame cannot flip the verdict. |
| 1:30–1:50 | Model Performance | Video/frame toggle, confusion matrix, ROC curve, per-method bars, train vs. test table. Read the real test accuracy and AUC aloud. |
| 1:50–2:00 | GitHub tab, then the live URL | "Code, training notebook and evaluation are on GitHub; the app is live at this URL." |

**Do not** cut between takes in a way that hides a wrong prediction; if the model gets a sample wrong, say so — it supports the Limitations section.

Export as MP4 (H.264), upload to YouTube (unlisted) or Google Drive, and put the link at the top of the README.
