# Implementation Plan: FireCascade AI

## Overview
Transform the FireNetCNN notebook project (MobileNetV2, 3-class fire/smoke/no-fire,
82% test accuracy, Grad-CAM) into FireCascade AI: a working forest-fire intelligence
system with video-upload + live-webcam inputs, a shared OpenCV processing pipeline,
confidence-based cascade (FireNetCNN -> Grad-CAM -> SAM -> Muse Spark -> Telegram),
and a forest-fire themed monitoring dashboard. Workspace starts empty (no notebook,
weights, or dataset vendored), so the original model is re-implemented faithfully
from its documented architecture with a weight-drop-in path, and every degraded mode
is explicitly labelled — no fabricated metrics or outputs.

## Architecture Decisions
- **Backend: stdlib-first Python.** `server.py` uses `http.server` (no web framework
  dependency), so the app runs with a bare Python install. Heavy deps
  (tensorflow, opencv, ultralytics) are optional imports with labelled fallbacks.
- **Browser does capture, server does intelligence.** Webcam frames are captured via
  `getUserMedia` and POSTed to the common `/api/frame` pipeline — one backend path
  serves both upload and live modes, and the server never blocks capture on API calls
  (Muse Spark/Telegram run on a worker queue).
- **FireNetCNN stays the classifier.** MobileNetV2 transfer-learning, 3-class softmax
  (fire/smoke/no_fire), 224x224 input. Muse Spark and SAM never classify; they only
  reason over / segment candidate regions.
- **Evidence honesty.** `model_loaded:false` and `mode:"*-fallback"` flags propagate to
  API, dashboard, and Telegram. Accuracy/precision/recall render ONLY from
  `evaluation.py` run on a labelled dataset; otherwise UI shows "not evaluated".
- **Muse Spark via verified OpenAI-compatible API.** Base `https://api.meta.ai/v1`,
  `/chat/completions`, Bearer `MODEL_API_KEY`, default model `muse-spark-1.3`,
  base64 image input, `response_format: json_object`, schema-validated. Disabled with
  a clear status when no key is configured; never called per-frame.

## Task List

### Phase 1: Foundation (audit + contracts + storage + metrics)
- [x] Task 1: Repo audit, plan, roadmap (this document + chat report)
- [ ] Task 2: config, SQLite storage, evaluation module, smoke tests
### Checkpoint: Foundation
- [ ] `python tests/smoke_test.py` passes on stdlib only; no heavy deps required

### Phase 2: Vision pipeline (video engine + classifier + Grad-CAM)
- [ ] Task 3: video engine (sampling, timestamps, metadata) + FireNetCNN module
- [ ] Task 4: Grad-CAM module + pipeline worker wiring upload path end-to-end
### Checkpoint: Vision
- [ ] Uploaded video produces timestamped per-frame predictions + heatmaps

### Phase 3: Cascade + segmentation
- [ ] Task 5: SAM engine (Ultralytics when present, labelled fallback) + cascade router
### Checkpoint: Cascade
- [ ] Candidates yield masks/overlays; NORMAL frames trigger zero external calls

### Phase 4: Reasoning + alerting
- [ ] Task 6: Muse Spark client (verified API, JSON validation) + incident reports
- [ ] Task 7: Telegram alerts (evidence attachments, dedup, confirm/reject buttons)
### Checkpoint: Alerting
- [ ] Verified incident produces structured report + Telegram payload (dry-run logged)

### Phase 5: Product surface
- [ ] Task 8: stdlib HTTP server + REST API + forest-fire dashboard
- [ ] Task 9: README, .env.example, demo script, final end-to-end test
### Checkpoint: Complete
- [ ] Dashboard serves; upload->evidence->incident->review flow works; docs complete

## Risks and Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| No weights/dataset in workspace; TF/cv2 may be absent | High | Weight drop-in path + labelled fallbacks; train script documents reproduction |
| SAM 3.1 checkpoint unavailable via Ultralytics | Med | Capability probe at startup; validated color-prior fallback, limitation exposed |
| No `MODEL_API_KEY` / Telegram token at demo | Med | Both integrations degrade to logged dry-run; status endpoints report config state |
| Shell unavailable in this environment (observed) | Med | Stdlib-only smoke tests; document `pip install` + run commands for user machine |
| 2-hour deadline | High | Thin vertical slices; single-file dashboard; no framework installs required |

## Open Questions
- GPU available on the demo machine? (affects SAM/TF latency expectations)
- Telegram bot token + chat id available for live delivery test?
- `MODEL_API_KEY` (Meta developer console) available for live Muse Spark test?
