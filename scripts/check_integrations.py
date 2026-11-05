"""Pre-demo integration checker: validates Muse Spark + Telegram WITHOUT
sending any alert or test message (read-only), plus an optional single
live reasoning call.

Usage:
  python scripts/check_integrations.py            # read-only: key validity, model ids
  python scripts/check_integrations.py --live    # + one text-only completion
Run from the project root so .env is loaded.
"""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from firecascade.config import get_config


def post(base, key, path, payload, timeout=60):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path, data=data,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def main():
    live = "--live" in sys.argv
    tokens = 100
    for a in sys.argv:
        if a.startswith("--tokens="):
            tokens = int(a.split("=", 1)[1])
    c = get_config()
    print("muse configured:", c.muse_configured, "| model:", c.muse_model)
    print("telegram configured:", c.telegram_configured)
    if not c.muse_configured:
        print("SKIP: no MODEL_API_KEY")
        return 0
    _, models = post(c.muse_base_url, c.model_api_key, "/models", None)
    ids = [m.get("id") for m in models.get("data", [])]
    print("muse models:", ids)
    print("configured model valid:", c.muse_model in ids)
    if live:
        st, resp = post(c.muse_base_url, c.model_api_key,
                        "/chat/completions",
                        {"model": c.muse_model,
                         "messages": [{"role": "user",
                                       "content": "Reply with: {\"probe\": true}"}],
                         "max_tokens": tokens})
        ch = (resp.get("choices") or [{}])[0]
        print("live http:", st, "| finish:", ch.get("finish_reason"),
              "| keys:", list(ch.get("message", {}).keys()))
        print("content:", repr(ch.get("message", {}).get("content"))[:500])
    else:
        print("(pass --live for one text-only completion)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
