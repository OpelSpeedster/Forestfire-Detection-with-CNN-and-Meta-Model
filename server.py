"""FireCascade AI server: stdlib HTTP + REST API + dashboard.

Run:  python server.py            (optional: pip install -r requirements.txt first)
Open: http://localhost:8080

One shared Pipeline serves uploaded video (background job) and live webcam
frames (POST /api/frame). External calls (Muse Spark, Telegram) never block
capture: escalation runs inline per candidate frame but only for temporally
verified representatives, and failures degrade to labelled states.
"""
import base64
import collections
import io
import json
import mimetypes
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from firecascade import video_engine as ve
from firecascade.cascade import CascadeRouter  # noqa: F401 (re-exported path)
from firecascade.config import get_config
from firecascade.evaluation import LatencyTracker, CostTracker
from firecascade.firenet_cnn import FireNetClassifier
from firecascade.gradcam import explain_frame  # noqa: F401
from firecascade.muse_spark import MuseSparkClient
from firecascade.pipeline import Pipeline
from firecascade.reports import build_report
from firecascade.sam_engine import SAMEngine
from firecascade.storage import Store
from firecascade.telegram_alerts import TelegramAlerter

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

config = get_config()
config.ensure_dirs()
store = Store(config.db_path)
tracker = LatencyTracker()
costs = CostTracker()
classifier = FireNetClassifier(config)
sam = SAMEngine(config)
muse = MuseSparkClient(config)
telegram = TelegramAlerter(config)
pipeline = Pipeline(config, store, classifier, sam, muse, telegram,
                    tracker, costs)

events = collections.deque(maxlen=500)
events_lock = threading.Lock()
jobs = {}
jobs_lock = threading.Lock()
metrics_cache = {"eval": {"evaluated": False,
                          "reason": "no labelled evaluation run yet"}}


def push_event(ev):
    ev = dict(ev)
    ev.setdefault("t", time.time())
    with events_lock:
        events.append(ev)


pipeline.on_event(push_event)
telegram.start_review_poller(store)


def load_eval_results():
    p = os.path.join(config.data_dir, "eval_results.json")
    try:
        with open(p) as f:
            metrics_cache["eval"] = json.load(f)
    except (OSError, ValueError):
        pass


load_eval_results()

# ---------------- multipart (single file field, no cgi dependency) ----------------

def parse_multipart(body, content_type):
    """Return {field: (filename, bytes)}. Minimal parser for one file upload."""
    try:
        boundary = content_type.split("boundary=")[1].strip().strip('"')
    except IndexError:
        return {}
    parts = body.split(("--" + boundary).encode("latin1"))
    out = {}
    for part in parts:
        if b"Content-Disposition" not in part:
            continue
        head, _, data = part.partition(b"\r\n\r\n")
        if not head or not data:
            continue
        data = data.rsplit(b"\r\n", 1)[0]
        name, filename = None, None
        for token in head.decode("latin1", "replace").split(";"):
            token = token.strip()
            if token.startswith("name="):
                name = token[5:].strip('"')
            elif token.startswith("filename="):
                filename = token[9:].strip('"')
        if name:
            out[name] = (filename, data)
    return out


# ---------------- background upload jobs ----------------

def run_upload_job(job_id, path, source):
    job = jobs[job_id]
    try:
        meta = ve.video_metadata(path)
        job["meta"] = meta
        total = meta.get("frames") or 0
        processed, last_incidents = 0, []
        seen = set()

        def watch(ev):
            if ev.get("type") == "incident":
                iid = ev.get("incident_id")
                if iid and iid not in seen:
                    seen.add(iid)
                    last_incidents.append(iid)

        pipeline.on_event(watch)
        for frame, ft in ve.iter_video_frames(
                path, sample_every=config.frame_sample_every):
            pipeline.process_frame(frame, frame_time=ft, source=source)
            processed += 1
            job["processed"] = processed
            if total:
                job["progress"] = round(processed / max(1, total
                    // max(1, config.frame_sample_every)), 4)
        job.update({"status": "done", "progress": 1.0,
                    "incidents": last_incidents,
                    "finished": time.time()})
    except Exception as e:
        job.update({"status": "error", "error": str(e)})
    finally:
        pipeline.handlers = [h for h in pipeline.handlers
                             if getattr(h, "__name__", "") != "watch"]


# ---------------- HTTP layer ----------------

class Handler(BaseHTTPRequestHandler):
    server_version = "FireCascade/0.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = 0
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return {}

    # ----- GET -----
    def do_GET(self):
        parsed = urlparse(self.path)
        path, qs = parsed.path, parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            return self._file(os.path.join(STATIC, "index.html"))
        if path.startswith("/static/"):
            rel = path[len("/static/"):].replace("..", "")
            return self._file(os.path.join(STATIC, rel))
        if path.startswith("/api/evidence/"):
            name = path[len("/api/evidence/"):].replace("..", "").replace("/", "")
            return self._file(os.path.join(config.evidence_dir, name))
        if path == "/api/status":
            return self._send(200, {
                "ok": True, "time": time.time(),
                "cv2": ve.available(),
                "firenet": {"loaded": classifier.loaded,
                            "mode": classifier.mode},
                "sam": {"available": sam.available,
                        "limitation": sam.limitation},
                "muse": muse.status(), "telegram": telegram.status(),
                "eval": metrics_cache["eval"],
                "counts": store.counts(),
            })
        if path == "/api/jobs":
            with jobs_lock:
                return self._send(200, {"jobs": list(jobs.values())})
        if path.startswith("/api/jobs/"):
            jid = path[len("/api/jobs/"):]
            with jobs_lock:
                job = jobs.get(jid)
            return self._send(200 if job else 404, job or {"error": "no job"})
        if path == "/api/incidents":
            return self._send(200, {"incidents": store.list_incidents()})
        if path.startswith("/api/incidents/"):
            iid = path[len("/api/incidents/"):]
            inc = store.get_incident(iid)
            if not inc:
                return self._send(404, {"error": "no incident"})
            if qs.get("format") == ["report"]:
                ev = None
                return self._send(200, {"report": build_report(inc, ev)})
            return self._send(200, {"incident": inc})
        if path == "/api/events":
            since = float((qs.get("since") or [0])[0] or 0)
            with events_lock:
                out = [e for e in events if e.get("t", 0) > since]
            return self._send(200, {"events": out, "now": time.time()})
        if path == "/api/predictions":
            return self._send(200,
                              {"predictions": store.recent_predictions()})
        if path == "/api/metrics":
            return self._send(200, {
                "latency": tracker.report(), "cost": costs.report(),
                "eval": metrics_cache["eval"], "counts": store.counts()})
        if path == "/api/config":
            return self._send(200, {
                "fire_threshold": config.fire_threshold,
                "smoke_threshold": config.smoke_threshold,
                "min_sustained_seconds": config.min_sustained_seconds,
                "frame_sample_every": config.frame_sample_every})
        return self._send(404, {"error": "unknown route"})

    def _file(self, path):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except OSError:
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if path.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        return self._send(200, body, ctype)

    # ----- POST -----
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/upload":
            ctype = self.headers.get("Content-Type", "")
            try:
                n = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self._send(400, {"error": "missing length"})
            if n > 500 * 1024 * 1024:
                return self._send(413, {"error": "file too large (500MB cap)"})
            body = self.rfile.read(n)
            fields = parse_multipart(body, ctype)
            if "video" not in fields:
                return self._send(400, {"error": "field 'video' required"})
            filename, data = fields["video"]
            ext = os.path.splitext(filename or "upload.mp4")[1].lower()
            if ext not in ve.VIDEO_EXTENSIONS + (".mp4",):
                pass  # accept anyway; decoder validates
            updir = os.path.join(config.data_dir, "uploads")
            os.makedirs(updir, exist_ok=True)
            safe = "%s%s" % (uuid.uuid4().hex,
                             ext if ext.startswith(".") else ".mp4")
            fpath = os.path.join(updir, safe)
            with open(fpath, "wb") as f:
                f.write(data)
            jid = uuid.uuid4().hex[:8]
            with jobs_lock:
                jobs[jid] = {"id": jid, "filename": filename,
                             "status": "processing", "progress": 0.0,
                             "processed": 0, "incidents": [],
                             "started": time.time()}
            t = threading.Thread(target=run_upload_job,
                                 args=(jid, fpath, "upload"), daemon=True)
            t.start()
            return self._send(200, {"job_id": jid})

        if path == "/api/frame":
            payload = self._json_body()
            img = payload.get("image", "")
            if "," in img:
                img = img.split(",", 1)[1]
            try:
                raw = base64.b64decode(img)
            except Exception:
                return self._send(400, {"error": "invalid base64 image"})
            ft = float(payload.get("frame_time", time.time() % 3600))
            pred = pipeline.process_image_bytes(raw, ft, "webcam")
            return self._send(200, {"prediction": pred})

        if path.startswith("/api/incidents/") and path.endswith("/review"):
            iid = path[len("/api/incidents/"):-len("/review")]
            decision = self._json_body().get("decision", "")
            mapping = {"confirmed": "confirmed", "rejected": "rejected",
                       "investigating": "investigating",
                       "confirm": "confirmed", "reject": "rejected"}
            if decision not in mapping:
                return self._send(400, {"error": "decision must be one of %s"
                                        % sorted(mapping)})
            store.update_incident(iid, review=mapping[decision])
            return self._send(200, {"incident": store.get_incident(iid)})

        if path == "/api/config":
            body = self._json_body()
            for k in ("fire_threshold", "smoke_threshold",
                      "min_sustained_seconds", "frame_sample_every"):
                if k in body:
                    try:
                        v = float(body[k]) if k != "frame_sample_every" \
                            else max(1, int(body[k]))
                        setattr(config, k, v)
                    except (ValueError, TypeError):
                        pass
            return self._send(200, {"updated": True})

        if path == "/api/telegram/test":
            info = telegram.send_incident_alert(
                {"id": "TEST", "event_type": "FIRE", "source": "test",
                 "frame_time": 0, "confidence": 0.99,
                 "verification": "test", "review": "unreviewed",
                 "evidence": "[]"},
                store, {"recommendation": "human-review",
                        "summary": "Connectivity test."})
            return self._send(200, info)

        return self._send(404, {"error": "unknown route"})


def main():
    load_eval_results()
    srv = ThreadingHTTPServer(("127.0.0.1", config.port), Handler)
    print("FireCascade AI on http://localhost:%d" % config.port)
    print("modes: firenet=%s sam=%s muse=%s telegram=%s" % (
        classifier.mode, "on" if sam.available else "fallback",
        "on" if muse.available else "off",
        "on" if telegram.available else "off"))
    srv.serve_forever()


if __name__ == "__main__":
    main()
