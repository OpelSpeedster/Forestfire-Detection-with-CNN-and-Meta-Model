"""Telegram Bot API alerting with human-review workflow.

Verified payload carries metadata + Muse summary; dataset-level metrics are
attached ONLY when an evaluated metrics bundle is supplied (else labelled
'not evaluated'). Duplicate alerts for one incident are suppressed; delivery
retries with backoff. Without a token everything is logged as a dry-run.
Inline buttons (confirm / reject / investigate) drive the review workflow via
long-polling; the server wires callbacks into the incident store.
"""
import json
import threading
import time
import urllib.parse
import urllib.request

REVIEW_ACTIONS = ("confirm", "reject", "investigate")


def _api(token, method, payload=None, files=None, timeout=30):
    url = "https://api.telegram.org/bot%s/%s" % (token, method)
    if files:
        boundary = "----firecascade%d" % int(time.time() * 1000)
        body = b""
        for k, v in payload.items():
            body += (("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                       % (boundary, k, v)).encode("utf-8"))
        for k, (fname, data) in files.items():
            body += (("--%s\r\nContent-Disposition: form-data; name=\"%s\"; "
                       "filename=\"%s\"\r\nContent-Type: image/jpeg\r\n\r\n"
                       % (boundary, k, fname)).encode("utf-8")) + data + b"\r\n"
        body += ("--%s--\r\n" % boundary).encode("utf-8")
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
    else:
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(url, data=data,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    if not out.get("ok"):
        raise RuntimeError("telegram error: %s" % out)
    return out.get("result")


class TelegramAlerter:
    def __init__(self, config):
        self.config = config
        self._sent = set()   # incident ids already alerted (dedup)
        self._lock = threading.Lock()
        self.dry_run_log = []

    @property
    def available(self):
        return self.config.telegram_configured

    def status(self):
        return {"configured": self.available,
                "note": "" if self.available else
                "Set TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID to enable."}

    def _send(self, method, payload, files=None, retries=3):
        last = "n/a"
        for attempt in range(retries):
            try:
                return _api(self.config.telegram_bot_token, method,
                            payload, files)
            except Exception as e:
                last = str(e)
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError("telegram send failed: %s" % last)

    def format_message(self, incident, verdict, metrics_text="not evaluated"):
        inc = incident or {}
        v = verdict or {}
        return (
            "\U0001F525 FireCascade alert %(id)s\n"
            "Event: %(event)s | Confidence: %(conf).2f\n"
            "Source: %(source)s | Frame t=%(ft).1fs\n"
            "AI verification: %(ver)s (%(rec)s)\n"
            "Summary: %(sum)s\n"
            "Review: %(rev)s\n"
            "Model metrics (dataset-level): %(met)s"
            % {"id": inc.get("id", "?"), "event": inc.get("event_type", "?"),
               "conf": inc.get("confidence", 0.0),
               "source": inc.get("source", "?"),
               "ft": inc.get("frame_time", 0.0),
               "ver": inc.get("verification", "?"),
               "rec": v.get("recommendation", "?"),
               "sum": (v.get("summary", "") or "")[:300],
               "rev": inc.get("review", "unreviewed"),
               "met": metrics_text})

    def _keyboard(self, incident_id):
        return {"inline_keyboard": [[
            {"text": "\u2705 Confirm", "callback_data": "confirm:" + incident_id},
            {"text": "\u274C Reject", "callback_data": "reject:" + incident_id},
            {"text": "\U0001F50D Investigate",
             "callback_data": "investigate:" + incident_id}]]}

    def send_incident_alert(self, incident, store, verdict,
                            metrics_text="not evaluated"):
        """Send (or dry-run) one alert per incident. Returns info dict."""
        if not incident:
            return {"sent": False, "error": "no incident"}
        iid = incident["id"]
        with self._lock:
            if iid in self._sent:
                return {"sent": False, "duplicate": True}
            self._sent.add(iid)
        text = self.format_message(incident, verdict, metrics_text)
        keyboard = self._keyboard(iid)
        if not self.available:
            entry = {"dry_run": True, "incident_id": iid, "text": text,
                     "time": time.time()}
            self.dry_run_log.append(entry)
            return {"sent": False, "dry_run": True}
        photos = []
        try:
            evidence = json.loads(incident.get("evidence", "[]") or "[]")
        except Exception:
            evidence = []
        for p in evidence[:3]:
            try:
                with open(p, "rb") as f:
                    photos.append(f.read())
            except OSError:
                pass
        try:
            if photos:
                for i, photo in enumerate(photos):
                    self._send("sendPhoto",
                               {"chat_id": self.config.telegram_chat_id,
                                "caption": text if i == 0 else "Evidence %d/%d"
                                % (i + 1, len(photos)),
                                "reply_markup": json.dumps(keyboard)
                                if i == 0 else "{}"},
                               files={"photo": ("evidence%d.jpg" % i, photo)})
            else:
                self._send("sendMessage",
                           {"chat_id": self.config.telegram_chat_id,
                            "text": text,
                            "reply_markup": keyboard})
            return {"sent": True}
        except Exception as e:
            with self._lock:
                self._sent.discard(iid)  # allow retry of genuinely failed send
            return {"sent": False, "error": str(e)}

    # ---- review workflow: long-poll callback queries -> store ----
    def start_review_poller(self, store, interval=5):
        if not self.available:
            return None
        stop = threading.Event()

        def loop():
            offset = 0
            while not stop.is_set():
                try:
                    updates = _api(self.config.telegram_bot_token,
                                   "getUpdates",
                                   {"offset": offset, "timeout": 20,
                                    "allowed_updates": ["callback_query"]},
                                   timeout=30) or []
                    for u in updates:
                        offset = max(offset, u.get("update_id", 0) + 1)
                        q = u.get("callback_query") or {}
                        data = q.get("data", "")
                        action, _, iid = data.partition(":")
                        if action in REVIEW_ACTIONS and iid:
                            store.update_incident(
                                iid, review={"confirm": "confirmed",
                                             "reject": "rejected"}.get(
                                                 action, "investigating"))
                            try:
                                _api(self.config.telegram_bot_token,
                                     "answerCallbackQuery",
                                     {"callback_query_id": q.get("id"),
                                      "text": "Marked %s" % action})
                            except Exception:
                                pass
                except Exception:
                    time.sleep(interval)

        t = threading.Thread(target=loop, daemon=True)
        t.start()
        return stop
