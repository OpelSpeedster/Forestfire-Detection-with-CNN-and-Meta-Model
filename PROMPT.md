MASTER ENGINEERING PROMPT — FIRECASCADE AI

Meta AI Developer Hackathon | Push the Frontier

Act as a Senior AI/ML Engineer, Computer Vision Researcher, Agentic AI Architect, Full-Stack Developer and UI/UX Engineer.

I am developing an advanced forest-fire detection, visual verification and intelligent alerting platform called FireCascade AI, based on my existing project:

GitHub Repository:
https://github.com/OpelSpeedster/Forest-Fire-Detection-Using-FirenetCNN-and-XAI-Techniques

The project is being developed for the Meta AI Developer Hackathon under the theme:

Push the Frontier — Use Meta's models to tackle challenges in software, robotics, manufacturing, energy, materials and beyond.

Your task is to transform my existing FireNetCNN project into a complete, working, AI-powered forest-fire intelligence system.

IMPORTANT: Do not rebuild the existing project from scratch. First inspect the complete codebase, understand its existing architecture, identify reusable components and preserve the existing trained models and working functionality.

---

1. PROJECT VISION

Build an intelligent system that can:

- Accept uploaded video files.
- Monitor live webcam input.
- Detect forest fires and smoke using the existing FireNetCNN model.
- Generate visual explanations using Grad-CAM.
- Extract regional evidence using SAM 3.1.
- Use Meta Muse Spark for higher-level visual reasoning and incident summarization.
- Automatically generate structured fire incident reports.
- Deliver evidence-rich Telegram notifications.

The system must be cost-conscious, latency-aware, explainable and human-supervised.

It must not rely on an LLM as the primary fire classifier.

2. INPUT INTERFACE

Create two separate input modes.

A. VIDEO UPLOAD MODE

- Allow MP4, AVI, MOV and other supported video formats.
- Display video preview.
- Display upload progress.
- Process the uploaded video frame by frame.
- Preserve the original video timestamps.
- Allow the user to start, pause and stop processing.
- Display processing progress and detected incidents.

B. LIVE WEBCAM MONITORING MODE

- Provide webcam selection where supported.
- Start and stop live monitoring.
- Display the live camera feed.
- Display real-time FireNetCNN predictions.
- Show detection confidence.
- Display event status.
- Avoid unnecessary frame processing and API calls.

Both modes must use a common backend processing pipeline.

3. VIDEO PROCESSING ENGINE

Use OpenCV for video processing.

Implement:

- Frame extraction.
- Configurable frame sampling.
- Timestamp synchronization.
- Frame resizing and preprocessing.
- FPS management.
- Frame buffering.
- Duplicate-frame suppression.
- Video metadata extraction.

Do not process every frame through every AI model.

Use configurable frame sampling and temporal verification to optimize latency.

Keep the original frame timestamp associated with every prediction and evidence artifact.

4. FIRENETCNN CLASSIFICATION ENGINE

Integrate the existing trained FireNetCNN model from the repository.

Preserve its existing architecture, preprocessing and trained weights.

The classifier must support three classes:

1. FIRE
2. SMOKE
3. NORMAL

For each processed frame, generate:

- Predicted class.
- Class probabilities.
- Confidence score.
- Frame timestamp.
- Processing time.

Use temporal smoothing and configurable thresholds to reduce unstable predictions.

Do not invent or modify model accuracy.

Keep classification and visual reasoning as separate responsibilities.

5. EXPLAINABLE AI — GRAD-CAM

Preserve and improve the existing Grad-CAM implementation.

For suspicious frames:

- Generate Grad-CAM heatmaps.
- Generate heatmap overlays on original images.
- Save the visualization.
- Display original and explained frames side by side.

The purpose is to visualize the image regions influencing FireNetCNN's classification.

6. SAM 3.1 SEGMENTATION ENGINE

Integrate the verified SAM 3.1 implementation and compatible model weights through Ultralytics, subject to actual model availability. SAM must act as a visual segmentation and evidence-extraction component, not as the primary fire classifier.

Implement:

- Fire-region segmentation.
- Smoke-region segmentation where supported by the selected model and prompting method.
- Mask generation.
- Segmentation overlays.
- Region cropping.
- Evidence image export.

Use the suspicious regions identified by the classification pipeline to guide segmentation through supported prompts.

If the available SAM checkpoint cannot reliably segment fire or smoke, expose this limitation and implement a validated alternative rather than pretending segmentation is successful.

Save the original image, Grad-CAM visualization, SAM mask and final overlay.

7. CONFIDENCE-BASED AI CASCADE

Implement an intelligent routing engine.

NORMAL:

- Continue monitoring.
- Do not invoke expensive AI APIs.
- Record predictions only when appropriate.

FIRE OR SMOKE CANDIDATE:

- Check temporal consistency.
- Select representative frames.
- Generate Grad-CAM.
- Invoke SAM segmentation.
- Prepare evidence for Muse Spark.

UNCERTAIN OR DISAGREEMENT:

- Escalate selected frames for additional visual reasoning.
- Preserve uncertainty.
- Request human review when appropriate.

Use configurable thresholds and minimum detection durations.

Avoid invoking Muse Spark for every frame.

8. META MUSE SPARK INTEGRATION

Integrate Meta Muse Spark through the officially supported API and documented authentication method.

Before implementation, verify:

- Exact model identifier.
- API endpoint.
- Authentication method.
- Supported image-input format.
- Request and response schemas.
- Rate limits.
- Error handling.

Do not assume that the API accepts entire video files. If it accepts images rather than videos, send selected representative frames.

Muse Spark should receive:

1. Original suspicious frame.
2. FireNetCNN prediction.
3. FireNetCNN class probabilities.
4. Grad-CAM visualization.
5. SAM segmentation overlay.
6. Frame timestamp.
7. Relevant temporal observations.

Ask Muse Spark to provide:

- Visual scene interpretation.
- Whether the evidence supports fire, smoke or normal conditions.
- Supporting visual evidence.
- Contradictory evidence.
- Agreement or disagreement with FireNetCNN.
- Short incident summary.
- Recommended human review action.

Require structured JSON responses validated by a backend schema.

Do not allow the LLM to fabricate confidence values, accuracy, precision, recall or other evaluation metrics.

Muse Spark is an AI reasoning and reporting layer, not a replacement for FireNetCNN.

9. TELEGRAM ALERTING SYSTEM

Integrate Telegram Bot API.

Generate a notification when a verified fire or smoke candidate meets the configured alert conditions.

The Telegram message must include:

- Incident ID.
- Detection date.
- Detection time.
- Event type: FIRE / SMOKE.
- FireNetCNN confidence.
- AI verification status.
- Source: Uploaded Video / Live Webcam.
- Relevant frame timestamp.
- Short Muse Spark-generated incident summary.
- Human confirmation status.

Attach:

1. Original suspicious frame.
2. Grad-CAM visualization.
3. SAM segmentation overlay.
4. Short incident video clip where available.

Include the following model evaluation information as separate, clearly labelled dataset-level metrics:

- Accuracy (%).
- Precision (%).
- Recall (%).
- F1-score (%).

Only use metrics calculated from a labelled evaluation dataset.

Provide a Telegram human-review workflow with options to confirm, reject or mark an alert for further investigation.

Avoid sending repeated notifications for the same incident.

Implement retry handling and duplicate-alert suppression.

10. ENVIRONMENTAL CONTEXT — OPTIONAL MODULE

Keep this module modular.

Explore integration with:

- NASA FIRMS for satellite fire observations.
- Weather information for environmental context.

Use location and timestamp information only when available and reliable.

Do not treat missing satellite observations or weather information as proof that a fire is absent.
Clearly distinguish external contextual information from direct visual evidence.

11. FRONTEND — FOREST FIRE THEME

Create a polished, modern, gradient-based forest-fire monitoring dashboard.

Design direction:

- Nature-inspired dark forest green.
- Deep charcoal.
- Controlled ember orange.
- Fire-inspired gradients.
- Subtle atmospheric effects.
- Modern typography.
- Clean cards and charts.
- Smooth but restrained transitions.

The interface should feel like a professional environmental intelligence and emergency monitoring platform.

Do not create a generic AI chatbot interface.

Required pages and components:

A. LANDING / DASHBOARD

- FireCascade AI branding.
- Monitoring overview.
- Total incidents.
- Fire events.
- Smoke events.
- Normal classifications.
- Current system status.

B. VIDEO ANALYSIS

- Video upload.
- Video player.
- Processing controls.
- Frame-level predictions.
- Event timeline.

C. LIVE MONITORING

- Webcam feed.
- Live classification.
- Confidence display.
- Monitoring status.
- Incident notifications.

D. EVIDENCE INVESTIGATION

- Original frame.
- Grad-CAM heatmap.
- SAM segmentation.
- Evidence comparison.
- Muse Spark interpretation.

E. INCIDENT HISTORY

- Incident list.
- Event timestamps.
- Event categories.
- Confidence values.
- Review status.
- Evidence access.

F. MODEL PERFORMANCE

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class performance.
- Average processing latency.
- P95 latency.
- API usage and cost.

G. SETTINGS

- Model configuration.
- Frame sampling settings.
- Confidence thresholds.
- API configuration status.
- Telegram integration status.

12. BACKEND ARCHITECTURE

Use modular Python architecture.

Separate:

- Video processing.
- FireNetCNN inference.
- Grad-CAM.
- SAM segmentation.
- Muse Spark integration.
- Decision engine.
- Telegram notification service.
- Evaluation.
- Event storage.

Use asynchronous processing where beneficial.

Avoid blocking webcam capture while waiting for an external API response.

Implement:

- Logging.
- Exception handling.
- API timeouts.
- Retry policies.
- Queue management.
- Configuration management.
- Secure environment variables.
- Input validation.

Do not expose API keys in frontend code or GitHub.

13. PERFORMANCE AND EVALUATION

Performance is a major project requirement.

Measure:

- FireNetCNN inference latency.
- SAM segmentation latency.
- Muse Spark response latency.
- Total end-to-end incident processing time.
- Average API calls per incident.
- API cost per incident.
- Webcam processing FPS.
- CPU/GPU utilization where available.

Evaluate classification with:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class metrics.

Pay special attention to smoke recall and false-negative detection.

Compare the original FireNetCNN pipeline against the enhanced cascade using the same labelled test set.

Do not claim improvements without experimental results.

14. DEVELOPMENT WORKFLOW

Follow these stages strictly.

PHASE 1 — REPOSITORY AUDIT

- Inspect every relevant project directory.
- Identify the existing model, weights, preprocessing and inference scripts.
- Understand the existing Grad-CAM implementation.
- Identify dependencies and compatibility problems.
- Produce an architecture report.
- List the files that need modification.

PHASE 2 — BACKEND PIPELINE

- Implement video upload and webcam input.
- Integrate frame processing.
- Connect FireNetCNN.
- Preserve Grad-CAM.
- Add temporal decision logic.

PHASE 3 — SAM INTEGRATION

- Verify SAM model availability.
- Implement segmentation.
- Generate masks and overlays.
- Measure inference latency.

PHASE 4 — MUSE SPARK INTEGRATION

- Implement the official API client.
- Add conditional escalation.
- Implement structured response validation.
- Handle API errors and timeouts.

PHASE 5 — TELEGRAM

- Implement Telegram notifications.
- Attach evidence.
- Include event metadata and summaries.
- Add human-review actions.

PHASE 6 — FRONTEND

- Build the gradient forest-fire dashboard.
- Integrate all backend endpoints.
- Implement upload and webcam workflows.
- Add evidence investigation and analytics.

PHASE 7 — TESTING AND OPTIMIZATION

- Test every module independently.
- Test the complete end-to-end pipeline.
- Measure latency and model performance.
- Fix integration issues.
- Verify Telegram delivery.
- Test API failure scenarios.

PHASE 8 — FINAL DEMONSTRATION

Prepare a reproducible demonstration using:

- Normal forest footage.
- Smoke footage.
- Fire footage.
- Uploaded video.
- Live webcam where supported.

Demonstrate the complete journey from video input to evidence extraction, AI interpretation and Telegram notification.

15. STRICT ENGINEERING RULES

1. Do not destroy or unnecessarily replace existing working code.
2. Do not retrain the existing classifier without a clear technical reason.
3. Do not fabricate API responses or model outputs.
4. Do not generate fake evaluation metrics.
5. Do not invoke expensive APIs for every video frame.
6. Do not treat SAM segmentation as fire classification.
7. Do not let Muse Spark silently override the original classifier.
8. Do not hardcode API keys.
9. Do not claim untested functionality is complete.
10. Maintain a working application at every development milestone.
11. Document all dependencies and installation commands.
12. Provide a clear README with setup, architecture and demonstration instructions.

If any API, model checkpoint or feature is unavailable, explain the limitation and propose an implementable alternative.

FINAL EXPECTATION

Deliver a fully integrated FireCascade AI application that combines existing CNN-based fire detection, Grad-CAM explainability, SAM segmentation, Meta Muse Spark visual reasoning and Telegram incident reporting.

The finished project must demonstrate a meaningful new capability beyond the original FireNetCNN repository.

Prioritize correctness, real-time responsiveness, evidence transparency, measurable performance and a professional user experience.

Start with PHASE 1. Do not immediately generate the entire application. First inspect the repository and present the technical audit, proposed file structure, dependencies, risks and implementation roadmap. Then proceed incrementally, implementing and testing each phase before moving to the next.