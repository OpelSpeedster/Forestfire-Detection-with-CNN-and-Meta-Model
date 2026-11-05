"""Confidence-based cascade router with temporal verification.

NORMAL        -> keep monitoring, no external calls.
FIRE/SMOKE    -> must persist (sustained window) before a single escalation.
UNCERTAIN     -> sustained disagreement/low-margin frames go to human review.

One escalation per incident episode: after escalating, the router suppresses
until the candidate class clears for `cooldown` seconds (dedup).
"""
import time


class CascadeRouter:
    def __init__(self, config):
        self.config = config
        self._streak_class = None
        self._streak_start = 0.0
        self._last_escalation = 0.0
        self._escalated_class = None

    def update(self, predicted, confidence, frame_time, source="?",
               now=None):
        """Return {action: monitor|candidate|escalate|review, reason, ...}."""
        now = time.time() if now is None else now
        sustained = self.config.min_sustained_seconds
        margin = confidence - max(self.config.fire_threshold,
                                  self.config.smoke_threshold)

        if predicted == "normal":
            self._streak_class, self._streak_start = None, 0.0
            if self._escalated_class and now - self._last_escalation > sustained:
                self._escalated_class = None  # episode over -> re-arm
            return {"action": "monitor", "reason": "normal frame"}

        # candidate class seen: maintain streak on video-clock
        if predicted != self._streak_class:
            self._streak_class, self._streak_start = predicted, frame_time
        start = (self._streak_start if self._streak_start is not None
                 else frame_time)
        streak_len = frame_time - start

        if self._escalated_class == predicted:
            return {"action": "monitor",
                    "reason": "episode already escalated (dedup)"}

        if streak_len < sustained:
            if margin < 0.05:
                return {"action": "review",
                        "reason": "low-margin uncertain frame",
                        "streak_s": round(streak_len, 2)}
            return {"action": "candidate",
                    "reason": "awaiting temporal confirmation",
                    "streak_s": round(streak_len, 2)}

        self._last_escalation = now
        self._escalated_class = predicted
        return {"action": "escalate", "reason": "sustained candidate",
                "streak_s": round(streak_len, 2),
                "representative": True}
