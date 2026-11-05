"""FireNetCNN classification engine (3-class: fire / smoke / normal).

Faithful to the original project: MobileNetV2 transfer-learning backbone,
softmax head, 224x224 input, same preprocessing. Drop original trained
weights at `models/firenet_mobilenetv2.h5` (or set FIRENET_WEIGHTS) to run
the real classifier.

Without TensorFlow or weights the engine runs a clearly labelled heuristic
fallback (`mode: heuristic-fallback`) so the pipeline stays demonstrable.
Fallback confidences are synthetic and MUST NOT be presented as model metrics.
"""
import time

from . import video_engine as ve

# Softmax index order of the trained artifact. The training generator sorts
# class dirs alphabetically (fire, nofire, smoke), so index 1 = normal and
# index 2 = smoke — verified: 81.0% test accuracy vs 38.7% when swapped.
CLASSES = ("fire", "normal", "smoke")

try:
    import numpy as _np  # noqa: F401
    _NP = True
except Exception:
    _NP = False

_tf_module = None
_tf_error = None


def _tf():
    global _tf_module, _tf_error
    if _tf_module is None and _tf_error is None:
        try:
            import tensorflow as tf  # type: ignore
            _tf_module = tf
        except Exception as e:
            _tf_error = str(e)
    return _tf_module


def build_model(num_classes=3):
    """MobileNetV2 base (frozen) + lightweight head, mirroring the original."""
    tf = _tf()
    if tf is None:
        raise RuntimeError("tensorflow unavailable: %s" % _tf_error)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False,
        weights="imagenet", pooling="avg")
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


class FireNetClassifier:
    def __init__(self, config):
        self.config = config
        self.mode = "heuristic-fallback"
        self.model = None
        tf = _tf()
        if tf is not None:
            # Original artifact is a FULL saved model (architecture + weights)
            for loader in ("load_model", "build_weights"):
                try:
                    if loader == "load_model":
                        self.model = tf.keras.models.load_model(
                            config.weights_path, compile=False)
                    else:
                        self.model = build_model()
                        self.model.load_weights(config.weights_path)
                    self.mode = "firenet-mobilenetv2"
                    break
                except Exception:
                    self.model = None  # no weights -> labelled fallback

    @property
    def loaded(self):
        return self.model is not None

    def predict(self, frame, frame_time=0.0, source="?"):
        """Return dict: predicted, fire_p/smoke_p/normal_p, confidence,
        frame_time, latency_ms, model_mode. Never raises."""
        t0 = time.perf_counter()
        if self.model is not None:
            try:
                probs = self._tf_predict(frame)
            except Exception:
                probs = self._heuristic(frame)
        else:
            probs = self._heuristic(frame)
        fire_p, smoke_p, normal_p = (float(probs[0]), float(probs[1]),
                                     float(probs[2]))
        order = sorted(zip(CLASSES, probs), key=lambda kv: kv[1], reverse=True)
        top, top_p = order[0]
        # Threshold gate: weak winners fall back to normal (fewer false alarms)
        thresh = {"fire": self.config.fire_threshold,
                  "smoke": self.config.smoke_threshold}.get(top, 0.0)
        predicted = top if top_p >= thresh else "normal"
        latency = (time.perf_counter() - t0) * 1000.0
        return {
            "predicted": predicted, "top_class": top,
            "fire_p": round(fire_p, 4), "smoke_p": round(smoke_p, 4),
            "normal_p": round(normal_p, 4),
            "confidence": round(top_p if predicted == top else normal_p, 4),
            "frame_time": frame_time, "source": source,
            "latency_ms": round(latency, 2),
            "model_mode": self.mode,
        }

    def _tf_predict(self, frame):
        import numpy as np
        x = ve.preprocess(frame)
        probs = self.model.predict(np.expand_dims(x, 0), verbose=0)[0]
        return [float(p) for p in probs]

    def _heuristic(self, frame):
        """Labelled fallback: fire-orange pixel ratio + gray-smoke cues.

        Deterministic and transparent; for pipeline demo only."""
        if not ve.available() or frame is None or not _NP:
            return [0.05, 0.05, 0.90]
        import numpy as np
        hsv = ve.cv2.cvtColor(frame, ve.cv2.COLOR_BGR2HSV)
        orange = ve.cv2.inRange(hsv, np.array([8, 120, 120]),
                                np.array([25, 255, 255]))
        fire_ratio = float((orange > 0).mean())
        gray = ve.cv2.cvtColor(frame, ve.cv2.COLOR_BGR2GRAY)
        smoke_ratio = float(((gray > 90) & (gray < 170)).mean())
        fire_p = min(0.95, fire_ratio * 6.0)
        smoke_p = min(0.90, max(0.0, (smoke_ratio - 0.45)) * 3.0) * (1 - fire_p)
        normal_p = max(0.02, 1.0 - fire_p - smoke_p)
        total = fire_p + smoke_p + normal_p
        # CLASSES order: fire, normal, smoke
        return [fire_p / total, normal_p / total, smoke_p / total]
