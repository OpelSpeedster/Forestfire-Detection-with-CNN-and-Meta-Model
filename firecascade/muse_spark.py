"""Meta Muse Spark visual-reasoning client.

Verified integration surface (Meta Model API, OpenAI-compatible):
  base URL : https://api.meta.ai/v1  (configurable via MUSE_SPARK_BASE_URL)
  endpoint : POST /chat/completions
  auth     : Authorization: Bearer $MODEL_API_KEY
  model    : muse-spark-1.3 (configurable via MUSE_SPARK_MODEL)
  images   : base64 data-URL content parts (representative frames only)
  output   : response_format {"type": "json_object"} + backend schema validation

Muse Spark is a reasoning/reporting layer, never the classifier: it cannot
override FireNetCNN, and metric fabrication is blocked by prompt + validation.
Without a key the client reports available=False and the pipeline logs a
dry-run instead of calling.
"""
import base64
import json
import time
import urllib.request

from . import video_engine as ve

SYSTEM_PROMPT = (
    "You are a wildfire visual-evidence reviewer. A CNN fire classifier "
    "(FireNetCNN) flagged a video frame as '%s' with confidence %.2f. You "
    "receive the original frame, its Grad-CAM overlay and a segmentation "
    "overlay. Describe what you see and whether the visual evidence supports "
    "fire, smoke, or normal conditions. Note supporting and contradictory "
    "evidence, say whether you agree with the classifier, give a one-paragraph "
    "incident summary and a recommended action (monitor / human-review / "
    "dispatch-review). Output ONLY the JSON object, alone: no markdown fences, no preamble, no trailing commentary. RULES: never invent numeric metrics (no accuracy, "
    "precision, recall, F1, confidence values); never output the classifier's "
    "numbers as your own; if the images are unclear, say so and recommend "
    "human-review. Respond with JSON ONLY, exactly these keys: "
    "scene, supports ('fire'|'smoke'|'normal'|'unclear'), "
    "supporting_evidence (string), contradictory_evidence (string), "
    "agrees_with_classifier (true|false), summary (string), "
    "recommendation ('monitor'|'human-review'|'dispatch-review').")

REQUIRED_KEYS = ("scene", "supports", "supporting_evidence",
                 "contradictory_evidence", "agrees_with_classifier",
                 "summary", "recommendation")
BANNED_SUBSTRINGS = ("accuracy", "precision", "recall", "f1",
                     "f1-score", "f1_score", "mAP")


def _post_json(url, payload, token, timeout):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class MuseSparkClient:
    def __init__(self, config):
        self.config = config

    @property
    def available(self):
        return self.config.muse_configured

    def status(self):
        return {"configured": self.available,
                "model": self.config.muse_model,
                "base_url": self.config.muse_base_url,
                "note": "" if self.available else
                "Set MODEL_API_KEY (Meta developer console) to enable."}

    def review_incident(self, frame, pred, evidence, decision,
                        timeout=45, retries=2):
        """Return validated verdict dict. Raises RuntimeError when unavailable."""
        if not self.available:
            raise RuntimeError("Muse Spark not configured (no MODEL_API_KEY)")
        images_b64 = []
        raw = ve.encode_jpeg(frame)
        if raw:
            images_b64.append(base64.b64encode(raw).decode("ascii"))
        for part in evidence.values():
            for p in (part.get("paths") or {}).values():
                if isinstance(p, str) and p.endswith(".jpg"):
                    try:
                        with open(p, "rb") as f:
                            images_b64.append(
                                base64.b64encode(f.read()).decode("ascii"))
                    except OSError:
                        pass
                    break
        content = [{"type": "text",
                    "text": "Classifier: %s (p=%.2f). Streak %.1fs. Evidence "
                    "images: original, Grad-CAM overlay, segmentation overlay."
                    % (pred["predicted"], pred["confidence"],
                       decision.get("streak_s", 0.0))}]
        for b64 in images_b64[:4]:  # representative frames only, never video
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + b64}})
        payload = {
            "model": self.config.muse_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT % (
                    pred["predicted"], pred["confidence"])},
                {"role": "user", "content": content}],
            "response_format": {"type": "json_object"},
            # reasoning models consume tokens thinking: keep headroom
            "max_tokens": 2500,
        }
        last_err = "unknown"
        for attempt in range(retries + 1):
            try:
                resp = _post_json(self.config.muse_base_url +
                                  "/chat/completions", payload,
                                  self.config.model_api_key, timeout)
                text = resp["choices"][0]["message"]["content"]
                return validate_verdict(text)
            except Exception as e:
                last_err = str(e)
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError("Muse Spark call failed: %s" % last_err)


def validate_verdict(text):
    """Parse + schema-validate the model response. Raises ValueError."""
    body = (text or "").strip()
    if body.startswith("```"):  # strip markdown fences some models add
        lines = body.split("\n")
        lines = lines[1:] if len(lines) > 1 else []
        body = "\n".join(lines)
        if "```" in body:
            body = body[:body.rfind("```")]
    try:
        obj = json.loads(body[body.index("{"):body.rindex("}") + 1])
    except Exception:
        raise ValueError("non-JSON response from Muse Spark: %r"
                         % (text or "")[:200])
    missing = [k for k in REQUIRED_KEYS if k not in obj]
    if missing:
        raise ValueError("missing keys: %s" % ", ".join(missing))
    if obj["supports"] not in ("fire", "smoke", "normal", "unclear"):
        raise ValueError("invalid 'supports' value")
    if obj["recommendation"] not in ("monitor", "human-review",
                                     "dispatch-review"):
        raise ValueError("invalid 'recommendation' value")
    blob = json.dumps(obj).lower()
    if any(b in blob for b in BANNED_SUBSTRINGS):
        raise ValueError("response contains fabricated metric language")
    return {
        "status": "ai-reviewed",
        "scene": str(obj["scene"])[:1000],
        "supports": obj["supports"],
        "supporting_evidence": str(obj["supporting_evidence"])[:1000],
        "contradictory_evidence": str(obj["contradictory_evidence"])[:1000],
        "agrees_with_classifier": bool(obj["agrees_with_classifier"]),
        "summary": str(obj["summary"])[:1000],
        "recommendation": obj["recommendation"],
    }
