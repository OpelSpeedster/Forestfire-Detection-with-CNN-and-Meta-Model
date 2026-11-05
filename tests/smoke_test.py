"""Stdlib-only smoke tests: config, storage, metrics honesty, cascade,
Muse verdict validation, Telegram formatting/dedup. No cv2/TF/numpy needed.
Run: python tests/smoke_test.py
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from firecascade import cascade as cascade_mod
from firecascade import config as config_mod
from firecascade import evaluation as ev
from firecascade import muse_spark as ms
from firecascade import storage as storage_mod
from firecascade import telegram_alerts as tg


class TestConfig(unittest.TestCase):
    def setUp(self):
        self._saved = {}
        for k in ("MODEL_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
            self._saved[k] = os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is not None:
                os.environ[k] = v

    def test_defaults_safe(self):
        c = config_mod.Config()
        self.assertGreater(c.fire_threshold, 0)
        self.assertGreater(c.frame_sample_every, 0)
        self.assertFalse(c.muse_configured)
        self.assertFalse(c.telegram_configured)

    def test_env_override(self):
        os.environ["FIRE_THRESHOLD"] = "0.9"
        try:
            self.assertEqual(config_mod.Config().fire_threshold, 0.9)
        finally:
            del os.environ["FIRE_THRESHOLD"]


class TestStorage(unittest.TestCase):
    def test_prediction_and_incident_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            s = storage_mod.Store(os.path.join(d, "t.db"))
            s.add_prediction({"frame_time": 1.5, "source": "upload",
                              "predicted": "fire", "fire_p": 0.8,
                              "smoke_p": 0.1, "normal_p": 0.1,
                              "confidence": 0.8, "latency_ms": 3.0,
                              "model_mode": "test"})
            self.assertEqual(s.counts().get("fire"), 1)
            iid = s.create_incident("FIRE", "upload", 1.5, 0.8)
            s.update_incident(iid, review="confirmed")
            inc = s.get_incident(iid)
            self.assertEqual(inc["review"], "confirmed")
            self.assertEqual(len(s.list_incidents()), 1)


class TestEvaluationHonesty(unittest.TestCase):
    def test_empty_refuses_metrics(self):
        r = ev.classify_metrics([], [])
        self.assertFalse(r["evaluated"])

    def test_known_values(self):
        y = ["fire", "fire", "smoke", "normal"]
        p = ["fire", "smoke", "smoke", "normal"]
        r = ev.classify_metrics(y, p)
        self.assertTrue(r["evaluated"])
        self.assertAlmostEqual(r["accuracy"], 0.75)
        self.assertEqual(r["confusion_matrix"]["fire"]["fire"], 1)

    def test_latency_and_cost(self):
        t = ev.LatencyTracker()
        t.add("firenet", 0.01)
        self.assertEqual(t.report()["firenet"]["count"], 1)
        c = ev.CostTracker()
        c.record_call()
        c.record_incident()
        self.assertEqual(c.report()["avg_calls_per_incident"], 1.0)


class TestCascade(unittest.TestCase):
    def mk(self):
        c = config_mod.Config()
        c.min_sustained_seconds = 2.0
        c.fire_threshold = 0.55
        c.smoke_threshold = 0.55
        return cascade_mod.CascadeRouter(c)

    def test_normal_is_silent(self):
        r = self.mk().update("normal", 0.99, 0.0)
        self.assertEqual(r["action"], "monitor")

    def test_sustained_fire_escalates_once(self):
        r = self.mk()
        self.assertEqual(r.update("fire", 0.9, 0.0)["action"], "candidate")
        second = r.update("fire", 0.9, 2.5)
        self.assertEqual(second["action"], "escalate")
        third = r.update("fire", 0.9, 5.0)
        self.assertEqual(third["action"], "monitor")  # dedup episode


class TestMuseValidation(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.pop("MODEL_API_KEY", None)

    def tearDown(self):
        if self._saved is not None:
            os.environ["MODEL_API_KEY"] = self._saved

    GOOD = json.dumps({
        "scene": "dense pine with orange glow", "supports": "fire",
        "supporting_evidence": "bright region", "contradictory_evidence": "none",
        "agrees_with_classifier": True, "summary": "Likely fire.",
        "recommendation": "human-review"})

    def test_accepts_valid(self):
        v = ms.validate_verdict(self.GOOD)
        self.assertEqual(v["status"], "ai-reviewed")

    def test_rejects_missing_keys(self):
        with self.assertRaises(ValueError):
            ms.validate_verdict('{"scene": "x"}')

    def test_rejects_fabricated_metrics(self):
        bad = self.GOOD.replace("Likely fire.",
                                "Likely fire with 95% accuracy.")
        with self.assertRaises(ValueError):
            ms.validate_verdict(bad)

    def test_keyless_client_reports_disabled(self):
        c = config_mod.Config()
        self.assertFalse(ms.MuseSparkClient(c).available)


class TestTelegram(unittest.TestCase):
    def setUp(self):
        self._saved = {}
        for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
            self._saved[k] = os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is not None:
                os.environ[k] = v

    def test_format_and_dedup(self):
        c = config_mod.Config()
        a = tg.TelegramAlerter(c)
        self.assertFalse(a.available)
        inc = {"id": "INC-1", "event_type": "FIRE", "source": "upload",
               "frame_time": 3.0, "confidence": 0.8, "verification": "x",
               "review": "unreviewed", "evidence": "[]"}
        with tempfile.TemporaryDirectory() as d:
            s = storage_mod.Store(os.path.join(d, "t.db"))
            first = a.send_incident_alert(inc, s, {"recommendation": "human-review",
                                                   "summary": "s"})
            self.assertTrue(first.get("dry_run"))
            text = a.format_message(inc, {}, "not evaluated")
            self.assertIn("not evaluated", text)
            second = a.send_incident_alert(inc, s, {})
            self.assertTrue(second.get("duplicate"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
