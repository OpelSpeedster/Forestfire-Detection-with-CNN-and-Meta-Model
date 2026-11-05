"""End-to-end demo without a camera: pushes synthetic frames through the
shared pipeline (upload path semantics) and prints predictions + incidents.

Usage: python scripts/demo.py
Requires: numpy + opencv (pip install -r requirements.txt). With stdlib only,
falls back to running the smoke suite instead.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    try:
        import numpy as np
        from firecascade import video_engine as ve
    except ImportError:
        print("cv2/numpy missing — running stdlib smoke tests instead.")
        import unittest
        loader = unittest.TestLoader()
        suite = loader.discover("tests", pattern="smoke_test.py")
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        return 0 if result.wasSuccessful() else 1
    if not ve.available():
        print("opencv not installed — pip install -r requirements.txt")
        return 2

    from firecascade.config import get_config
    from firecascade.evaluation import LatencyTracker, CostTracker
    from firecascade.firenet_cnn import FireNetClassifier
    from firecascade.muse_spark import MuseSparkClient
    from firecascade.pipeline import Pipeline
    from firecascade.sam_engine import SAMEngine
    from firecascade.storage import Store
    from firecascade.telegram_alerts import TelegramAlerter

    import tempfile
    tmp = tempfile.mkdtemp()
    config = get_config()
    config.evidence_dir = os.path.join(tmp, "evidence")
    config.ensure_dirs()
    store = Store(os.path.join(tmp, "demo.db"))
    pipe = Pipeline(config, store, FireNetClassifier(config),
                    SAMEngine(config), MuseSparkClient(config),
                    TelegramAlerter(config), LatencyTracker(), CostTracker())
    rng = np.random.default_rng(7)

    def frame(kind):
        img = (rng.normal(90, 25, (240, 320, 3))).astype("uint8")
        if kind == "fire":  # orange-hot core
            img[90:170, 120:200] = (20, 140, 255)
        elif kind == "smoke":  # gray wash
            img[:] = np.clip(img.astype(int) + 60, 0, 255).astype("uint8")
        return img

    seq = (["normal"] * 3 + ["fire"] * 8 + ["normal"] * 2
           + ["smoke"] * 8 + ["normal"] * 2)
    for i, kind in enumerate(seq):
        p = pipe.process_frame(frame(kind), frame_time=i * 0.5, source="demo")
        print("t=%.1fs want=%-6s got=%-6s conf=%.2f decision=%s mode=%s" % (
            p["frame_time"], kind, p["predicted"], p["confidence"],
            p["decision"], p["model_mode"]))
    print("incidents:", [(x["id"], x["event_type"], x["verification"])
                         for x in store.list_incidents()])
    print("telegram dry-runs:", len(pipe.telegram.dry_run_log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
