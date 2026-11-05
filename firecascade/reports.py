"""Structured incident report generation (rendered from stored evidence)."""
import datetime


def build_report(incident, verdict, metrics_summary="not evaluated"):
    inc = incident or {}
    created = inc.get("created", 0)
    when = datetime.datetime.fromtimestamp(created).strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "FIRE INCIDENT REPORT %s" % inc.get("id", "?"),
        "Date: %s | Source: %s | Frame t=%.1fs" % (
            when, inc.get("source", "?"), inc.get("frame_time", 0.0)),
        "Event: %s | Classifier confidence: %.2f | AI: %s | Review: %s" % (
            inc.get("event_type", "?"), inc.get("confidence", 0.0),
            inc.get("verification", "?"), inc.get("review", "?")),
        "",
        "Muse Spark summary:",
        (verdict or {}).get("summary", "No AI review available."),
        "Recommendation: %s" % (verdict or {}).get("recommendation", "?"),
        "",
        "Dataset-level model metrics: %s" % metrics_summary,
        "(Metrics are reported only from labelled evaluation data.)",
    ]
    return "\n".join(lines)
