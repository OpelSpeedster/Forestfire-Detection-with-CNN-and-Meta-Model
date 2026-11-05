[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/OpelSpeedster/Forestfire-Detection-with-CNN-and-Meta-Model)

# FireCascade AI

Forest-fire detection, visual verification and intelligent alerting — built for the
Meta AI Developer Hackathon (*Push the Frontier*). Extends the
[FireNetCNN + XAI project](https://github.com/OpelSpeedster/Forest-Fire-Detection-Using-FirenetCNN-and-XAI-Techniques)
(MobileNetV2 transfer learning, fire / smoke / no-fire, Grad-CAM) into a complete
working system: video upload + live webcam → shared OpenCV pipeline → FireNetCNN →
Grad-CAM → SAM segmentation → Muse Spark reasoning → Telegram alerts with evidence.

## Quick start

```bash
pip install -r requirements.txt   # optional but recommended (opencv, numpy, tensorflow, ultralytics)
cp .env.example .env              # add MODEL_API_KEY / TELEGRAM_* when available
python server.py                  # http://localhost:8080 — open in a browser
```

No heavy dependencies? The app still runs on stdlib alone with clearly labelled
fallback modes (see *Honesty* below).

## Demo in 5 minutes

1. `python scripts/demo.py` — synthetic fire/smoke/normal sequence through the full
   cascade (or the stdlib smoke suite when cv2 is absent).
2. `python scripts/check_integrations.py` — read-only Muse/Telegram check (`--live` adds one text-only completion).
3. Open the dashboard → **Video Analysis** → upload any forest footage.
3. **Live Monitoring** → Start monitoring (browser webcam → same backend pipeline).
4. **Incidents / Evidence** → review AI-verified events, confirm or reject.
5. **Performance** → latency stats; dataset metrics appear after `scripts/evaluate.py`.

## Reproducing the real classifier

```bash
# 1. Kaggle "Forest Fire Classifier Dataset" -> data/forestfire-classifier-dataset/{train,val,test}/{fire,nofire,smoke}/
python scripts/train.py        # saves models/firenet_mobilenetv2.h5 (server auto-loads)
python scripts/evaluate.py     # writes data/eval_results.json shown in UI + Telegram
python tests/smoke_test.py     # stdlib-only contract tests
```

## Architecture

| Stage | Module | Role |
|---|---|---|
| Input | `static/*` + `server.py` | upload progress/player, webcam select/live loop |
| Video | `firecascade/video_engine.py` | sampling, timestamps, metadata, dedup |
| Classify | `firecascade/firenet_cnn.py` | 3-class MobileNetV2 softmax, thresholds |
| Explain | `firecascade/gradcam.py` | heatmap + overlay + side-by-side |
| Segment | `firecascade/sam_engine.py` | SAM 3.1 via Ultralytics, box-prompted by cascade |
| Route | `firecascade/cascade.py` | temporal smoothing, single escalation per episode |
| Reason | `firecascade/muse_spark.py` | `POST https://api.meta.ai/v1/chat/completions`, model `muse-spark-1.3`, JSON-validated |
| Report | `firecascade/reports.py` | structured incident reports |
| Alert | `firecascade/telegram_alerts.py` | Bot API + evidence photos + confirm/reject buttons |
| Store | `firecascade/storage.py` | SQLite predictions + incidents + reviews |

FireNetCNN is the ONLY classifier. SAM never classifies. Muse Spark never overrides
it — disagreements are surfaced, not silently resolved.

## Honesty: degraded modes are labelled, never hidden

- `firenet.mode: heuristic-fallback` until real weights are dropped into `models/`.
- `sam.method: color-prior-fallback` + `limitation` text until a SAM checkpoint resolves.
- Muse Spark / Telegram report `configured: false` and dry-run until keys are set.
- Dashboard shows **"not evaluated"** — never a number — until `scripts/evaluate.py`
  runs on labelled data. The original repo's 82% figure is quoted only here as prior
  work, not as this build's metric.

## Submission checklist

- [ ] `python tests/smoke_test.py` green
- [ ] `python scripts/demo.py` shows escalation + dry-run alert
- [ ] Dashboard serves; upload + live + review flows exercised
- [ ] `.env` keys set for live Muse Spark / Telegram (or dry-run noted to judges)
- [ ] `models/*.h5` + `data/*.db` untracked (weights local, never committed)
