"""Shared frame pipeline: classify -> temporal smooth -> escalate.

One path for uploaded video and live webcam frames. Never raises: every
stage degrades to a labelled result so capture loops never break.
"""
import time

from . import cascade as cascade_mod
from . import gradcam as gradcam_mod
from . import video_engine as ve
from .evaluation import LatencyTracker


class Pipeline:
    def __init__(self, config, store, classifier, sam, muse, telegram,
                 tracker=None, costs=None):
        self.config = config
        self.store = store
        self.classifier = classifier
        self.sam = sam
        self.muse = muse
        self.telegram = telegram
        self.tracker = tracker or LatencyTracker()
        self.costs = costs
        self.router = cascade_mod.CascadeRouter(config)
        self.handlers = []  # fn(event_dict) for server fan-out (SSE-style pulls)

    def on_event(self, fn):
        self.handlers.append(fn)

    def _emit(self, event):
        for fn in self.handlers:
            try:
                fn(event)
            except Exception:
                pass

    def process_frame(self, frame, frame_time=0.0, source="live"):
        """Full cascade for one frame. Returns the prediction record."""
        t0 = time.perf_counter()
        pred = self.classifier.predict(frame, frame_time, source)
        try:
            self.store.add_prediction(pred)
        except Exception:
            pass
        self.tracker.add("firenet", pred.get("latency_ms", 0) / 1000.0)

        decision = self.router.update(
            pred["predicted"], pred["confidence"], frame_time, source)
        pred["decision"] = decision["action"]
        if decision["action"] == "escalate":
            self._escalate(frame, pred, decision)
        self._emit({"type": "prediction", "prediction": pred})
        self.tracker.add("pipeline_total", time.perf_counter() - t0)
        return pred

    def process_image_bytes(self, data, frame_time=0.0, source="live"):
        frame = ve.decode_image_bytes(data)
        if frame is None:
            return {"predicted": "normal", "confidence": 0.0,
                    "frame_time": frame_time, "source": source,
                    "decision": "skip", "note": "undecodable frame",
                    "model_mode": getattr(self.classifier, "mode", "?")}
        return self.process_frame(frame, frame_time, source)

    # ---- escalation path (candidate frames only) ----
    def _escalate(self, frame, pred, decision):
        tag = "%s_%d" % (pred["source"], int(time.time() * 1000))
        t0 = time.perf_counter()
        evidence = {}
        try:
            evidence["gradcam"] = gradcam_mod.explain_frame(
                self.classifier, frame, pred["predicted"],
                self.config.evidence_dir, tag + "_fire")
        except Exception as e:
            evidence["gradcam"] = {"method": "error", "paths": {},
                                   "error": str(e)}
        self.tracker.add("gradcam", time.perf_counter() - t0)

        t0 = time.perf_counter()
        try:
            evidence["sam"] = self.sam.segment(
                frame, pred["predicted"], self.config.evidence_dir, tag)
        except Exception as e:
            evidence["sam"] = {"method": "error", "paths": {},
                               "error": str(e)}
        self.tracker.add("sam", time.perf_counter() - t0)

        paths = []
        for part in evidence.values():
            paths.extend((part.get("paths") or {}).values())
        iid = self.store.create_incident(
            pred["predicted"].upper(), pred["source"],
            pred["frame_time"], pred["confidence"], evidence=paths)
        self.store.update_incident(iid, verification="candidate")

        verdict = {"status": "pending", "summary": "Awaiting visual review.",
                   "recommendation": "human-review"}
        if self.muse.available:
            t0 = time.perf_counter()
            try:
                verdict = self.muse.review_incident(
                    frame, pred, evidence, decision)
                if self.costs is not None:
                    self.costs.record_call()
            except Exception as e:
                verdict = {"status": "muse-error", "summary": str(e),
                           "recommendation": "human-review"}
            self.tracker.add("muse_spark", time.perf_counter() - t0)
        self.store.update_incident(
            iid, verification="ai-reviewed" if verdict.get("status")
            not in ("pending", "muse-error") else "candidate",
            summary=verdict.get("summary", ""))
        if self.costs is not None:
            self.costs.record_incident()

        alert_info = {"sent": False}
        try:
            alert_info = self.telegram.send_incident_alert(
                self.store.get_incident(iid), self.store, verdict)
        except Exception as e:
            alert_info = {"sent": False, "error": str(e)}
        self.store.update_incident(
            iid, alert_sent=1 if alert_info.get("sent") else 0)
        self._emit({"type": "incident", "incident_id": iid,
                    "incident": self.store.get_incident(iid),
                    "verdict": verdict})
        return iid
