# FireCascade AI — Task List

## Task 1: Repository audit + plan + roadmap ✅
**Acceptance criteria:**
- [x] Workspace contents inventoried (only `PROMPT.md` present)
- [x] Original repo architecture recovered (README + API listing)
- [x] Muse Spark endpoint/auth verified against live sources
- [x] `tasks/plan.md` written; roadmap presented
**Verification:** Audit facts corroborated by two routes (GitHub API + raw README).

## Task 2: Config, storage, evaluation, smoke tests
**Description:** Env-driven config, SQLite incident/event store, metrics module
(computed from labelled data only), stdlib smoke tests.
**Acceptance criteria:**
- [ ] Thresholds/sampling/API status all come from env with safe defaults
- [ ] Incidents + frame predictions + review decisions persist and reload
- [ ] Metrics module refuses to report without labelled evaluation data
**Verification:** `python tests/smoke_test.py` passes with stdlib only.
**Files:** `firecascade/config.py`, `firecascade/storage.py`,
`firecascade/evaluation.py`, `tests/smoke_test.py`

## Task 3: Video engine + FireNetCNN classifier
**Description:** OpenCV frame extraction/sampling/timestamps/metadata plus the
3-class MobileNetV2 classifier with weight drop-in and labelled fallback.
**Acceptance criteria:**
- [ ] Sampling, timestamp sync, resize/preprocess, metadata, dedup all configurable
- [ ] Every prediction carries class, probabilities, confidence, timestamp, latency
- [ ] Missing weights/deps produce a labelled fallback, never fake confidence
**Verification:** Frame dicts validated; fallback flag asserted in tests.
**Files:** `firecascade/video_engine.py`, `firecascade/firenet_cnn.py`

## Task 4: Grad-CAM + pipeline worker
**Description:** Grad-CAM heatmaps/overlays for the TF model (labelled fallback
otherwise) and the shared frame pipeline used by upload and live modes.
**Acceptance criteria:**
- [ ] Candidate frames yield heatmap + side-by-side overlay saved to evidence dir
- [ ] One `process_frame()` path serves both input modes with timestamps preserved
**Verification:** Pipeline test on synthetic frames produces evidence artifacts.
**Files:** `firecascade/gradcam.py`, `firecascade/pipeline.py`

## Task 5: SAM engine + cascade router
**Description:** Ultralytics SAM segmentation with capability probe and labelled
fallback; confidence-based routing with temporal smoothing and representative
frame selection.
**Acceptance criteria:**
- [ ] Candidates yield mask + overlay + cropped evidence; limitation flag when degraded
- [ ] NORMAL frames cause zero external API calls; thresholds configurable
**Verification:** Cascade test: normal streak silent, sustained fire escalates once.
**Files:** `firecascade/sam_engine.py`, `firecascade/cascade.py`

## Task 6: Muse Spark reasoning + incident reports
**Description:** Verified OpenAI-compatible client, conditional escalation only,
strict JSON validation, structured incident report generation.
**Acceptance criteria:**
- [ ] Sends original frame + predictions + Grad-CAM + SAM overlay + timestamps
- [ ] Rejects/fabrication-guards metric fields; timeouts + retries; keyless dry-run
**Verification:** Schema validation test with good/bad payloads; dry-run logged.
**Files:** `firecascade/muse_spark.py`, `firecascade/reports.py`

## Task 7: Telegram alerting
**Description:** Bot API alerts with 3 evidence photos, metadata, dataset metrics
label, dedup, retries, and confirm/reject/investigate review buttons.
**Acceptance criteria:**
- [ ] One verified incident -> at most one alert thread; repeats suppressed
- [ ] Review actions update incident status end-to-end
**Verification:** Dedup test; dry-run payload inspection without token.
**Files:** `firecascade/telegram_alerts.py`

## Task 8: Server + dashboard
**Description:** Stdlib HTTP server, REST API, and the forest-fire themed dashboard
(upload, live, evidence, incidents, performance, settings).
**Acceptance criteria:**
- [ ] All PROMPT §11 panels present; no chatbot UI; upload progress + webcam select
- [ ] Every backend endpoint wired to a visible dashboard workflow
**Verification:** Serve locally; exercise upload, live frame, review flows.
**Files:** `server.py`, `static/index.html`, `static/app.js`, `static/styles.css`

## Task 9: Docs + demo + final test
**Description:** README (setup/arch/demo), requirements, .env.example, demo script,
final end-to-end pass and submission checklist.
**Acceptance criteria:**
- [ ] Fresh-machine setup works from README alone
- [ ] Limitations (fallbacks, unevaluated metrics) documented honestly
**Verification:** Full smoke suite green; readiness checklist in README.
**Files:** `README.md`, `requirements.txt`, `.env.example`, `scripts/demo.py`
