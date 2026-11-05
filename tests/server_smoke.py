"""Live server + integration smoke: boots the real server in-thread and hits
every major route, including one real Muse Spark review call and the
Telegram /test endpoint (sends ONE 'Connectivity test' message).

Run:  DATA_DIR=<tmp> PORT=8089 python tests/server_smoke.py
Exit 0 only if every check passes.
"""
import base64
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import server as srv

BASE = "http://127.0.0.1:%s" % srv.config.port
FAILURES = []


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"},
        method="PUT" if False else ("POST" if body is not None or method == "POST" else "GET"))
    with urllib.request.urlopen(req, timeout=60) as r:
        ctype = r.headers.get("Content-Type", "")
        raw = r.read()
    if "json" in ctype:
        return r.status, json.loads(raw.decode())
    return r.status, raw


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name, extra)
    if not cond:
        FAILURES.append(name)


def main():
    http = srv.ThreadingHTTPServer(("127.0.0.1", srv.config.port), srv.Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    time.sleep(1.0)
    try:
        s, dash = call("GET", "/")
        check("dashboard html", s == 200 and b"FireCascade" in dash)

        s, st = call("GET", "/api/status")
        check("status", s == 200 and st.get("ok") is True,
              "firenet=%s sam=%s muse=%s telegram=%s" % (
                  st["firenet"]["mode"], st["sam"]["available"],
                  st["muse"]["configured"], st["telegram"]["configured"]))

        # synthetic fire frame -> live pipeline
        import cv2
        import numpy as np
        rng = np.random.default_rng(7)
        img = (rng.normal(90, 25, (240, 320, 3))).astype("uint8")
        img[60:200, 80:240] = (20, 140, 255)  # large block: robust via JPEG
        _, buf = cv2.imencode(".jpg", img)
        b64 = base64.b64encode(buf.tobytes()).decode()
        s, fr = call("POST", "/api/frame",
                     {"image": b64, "frame_time": 1.0, "source": "smoke"})
        p = fr.get("prediction", {})
        check("live frame", s == 200 and p.get("predicted") == "fire",
              str({k: p.get(k) for k in ("predicted", "confidence", "decision",
                                         "model_mode")}))

        s, ev = call("GET", "/api/events?since=0")
        check("events", s == 200 and isinstance(ev.get("events"), list),
              "%d events" % len(ev.get("events", [])))

        # ONE real Muse Spark reasoning call on the synthetic frame
        try:
            v = srv.muse.review_incident(
                img, {"predicted": "fire", "confidence": 0.8},
                {"gradcam": {"paths": {}}}, {"streak_s": 2.5}, timeout=60)
            check("muse review", v.get("status") == "ai-reviewed",
                  "supports=%s rec=%s" % (v.get("supports"),
                                          v.get("recommendation")))
        except Exception as e:
            check("muse review", False, "ERROR %s" % str(e)[:300])

        s, inc = call("GET", "/api/incidents")
        check("incidents", s == 200, "%d total" % len(inc.get("incidents", [])))

        s, tg = call("POST", "/api/telegram/test", {})
        check("telegram test", s == 200 and (tg.get("sent") or tg.get("dry_run")),
              str(tg))

        s, cfg = call("GET", "/api/config")
        check("config", s == 200 and "fire_threshold" in cfg)
        s, _ = call("POST", "/api/config", {"fire_threshold": 0.6})
        s, cfg2 = call("GET", "/api/config")
        check("config update", cfg2.get("fire_threshold") == 0.6)
        call("POST", "/api/config", {"fire_threshold": cfg["fire_threshold"]})

        s, m = call("GET", "/api/metrics")
        check("metrics", s == 200 and "latency" in m,
              "latency=%s cost=%s" % (m.get("latency"), m.get("cost")))
    finally:
        http.shutdown()
    print("FAILURES:", FAILURES if FAILURES else "none")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
