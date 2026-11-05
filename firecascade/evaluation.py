"""Classification + latency metrics.

Dataset-level metrics (accuracy/precision/recall/F1, confusion matrix) are
computed ONLY from a labelled evaluation set. With no evaluation data the
module reports evaluated:false — the dashboard must show "not evaluated",
never a fabricated number.
"""
import time


def classify_metrics(y_true, y_pred, labels=("fire", "smoke", "normal")):
    """Return per-class + aggregate metrics from parallel label lists."""
    n = len(y_true)
    if n == 0 or len(y_pred) != n:
        return {"evaluated": False, "reason": "empty evaluation set"}
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
    per_class, correct = {}, 0
    for c in labels:
        tp = matrix[c][c]
        fp = sum(matrix[t][c] for t in labels if t != c)
        fn = sum(matrix[c][p] for p in labels if p != c)
        correct += tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        per_class[c] = {
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0,
            "support": sum(matrix[c].values()),
        }
    return {
        "evaluated": True,
        "n": n,
        "accuracy": round(correct / n, 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


class LatencyTracker:
    """Running average + p95 latency stats per stage."""

    def __init__(self):
        self.samples = {}

    def add(self, stage, seconds):
        self.samples.setdefault(stage, []).append(float(seconds))

    def report(self):
        out = {}
        for stage, vals in self.samples.items():
            s = sorted(vals)
            out[stage] = {
                "count": len(s),
                "avg_ms": round(sum(s) / len(s) * 1000, 2),
                "p95_ms": round(s[max(0, int(len(s) * 0.95) - 1)] * 1000, 2),
            }
        return out


class CostTracker:
    """Counts billable API calls per incident (Muse Spark)."""

    def __init__(self):
        self.calls = 0
        self.incidents = 0

    def record_call(self):
        self.calls += 1

    def record_incident(self):
        self.incidents += 1

    def report(self):
        return {
            "muse_spark_calls": self.calls,
            "incidents": self.incidents,
            "avg_calls_per_incident":
                round(self.calls / self.incidents, 2) if self.incidents else 0.0,
        }


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
