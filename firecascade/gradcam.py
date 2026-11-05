"""Grad-CAM explainability for FireNetCNN + evidence rendering.

Real Grad-CAM runs against the loaded MobileNetV2 model. In fallback mode a
labelled saliency visualization is produced instead (honest overlay, never
presented as Grad-CAM output — callers must check `method`).
"""
import os

from . import video_engine as ve


def gradcam_heatmap(classifier, frame, class_index):
    """Return (heatmap_0_1, method). heatmap is None when impossible."""
    if (classifier.model is None or not ve.available()
            or frame is None):
        return None, "unavailable-no-model"
    try:
        import numpy as np
        import tensorflow as tf
        x = ve.preprocess(frame)
        inp = np.expand_dims(x, 0)

        def _collect(layer, out):
            for sub in getattr(layer, "layers", []):
                _collect(sub, out)
            if isinstance(layer, tf.keras.layers.Conv2D):
                out.append(layer)

        convs = []
        _collect(classifier.model, convs)
        if not convs:
            return None, "gradcam-no-conv-layer"
        last_conv = convs[-1]
        grad_model = tf.keras.Model([classifier.model.input],
                                    [last_conv.output,
                                     classifier.model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(inp)
            loss = preds[:, class_index]
        grads = tape.gradient(loss, conv_out)[0].numpy()
        weights = grads.mean(axis=(0, 1))
        cam = (conv_out[0].numpy() * weights).sum(axis=-1)
        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-8)
        heat = ve.cv2.resize(cam, (frame.shape[1], frame.shape[0]))
        return heat, "gradcam"
    except Exception:
        return None, "gradcam-error"


def fallback_saliency(frame, class_index):
    """Transparent fallback attention: orange/gray region emphasis."""
    if not ve.available() or frame is None:
        return None
    import numpy as np
    hsv = ve.cv2.cvtColor(frame, ve.cv2.COLOR_BGR2HSV)
    if class_index == 0:  # fire
        mask = ve.cv2.inRange(hsv, np.array([8, 100, 100]),
                              np.array([25, 255, 255]))
    elif class_index == 1:  # smoke
        gray = ve.cv2.cvtColor(frame, ve.cv2.COLOR_BGR2GRAY)
        mask = ve.cv2.inRange(gray, 90, 175)
    else:
        gray = ve.cv2.cvtColor(frame, ve.cv2.COLOR_BGR2GRAY)
        mask = ve.cv2.inRange(gray, 0, 60)
    mask = ve.cv2.GaussianBlur(mask, (31, 31), 0)
    return mask.astype("float32") / 255.0


CLASS_INDEX = {"fire": 0, "normal": 1, "smoke": 2}  # matches CLASSES order


def overlay_heatmap(frame, heat, alpha=0.45):
    if not ve.available() or frame is None or heat is None:
        return frame
    import numpy as np
    colored = ve.cv2.applyColorMap((heat * 255).astype(np.uint8),
                                   ve.cv2.COLORMAP_JET)
    return ve.cv2.addWeighted(frame, 1 - alpha, colored, alpha, 0)


def side_by_side(frame, overlay):
    if not ve.available() or frame is None or overlay is None:
        return frame
    h = min(frame.shape[0], overlay.shape[0])
    a = ve.cv2.resize(frame, (int(frame.shape[1] * h / frame.shape[0]), h))
    b = ve.cv2.resize(overlay, (int(overlay.shape[1] * h / overlay.shape[0]), h))
    return ve.cv2.hconcat([a, b])


def explain_frame(classifier, frame, predicted, evidence_dir, tag):
    """Save original, heatmap overlay, and side-by-side. Returns artifact dict."""
    os.makedirs(evidence_dir, exist_ok=True)
    heat, method = gradcam_heatmap(
        classifier, frame, CLASS_INDEX.get(predicted, 2))
    if heat is None:
        heat = fallback_saliency(frame, CLASS_INDEX.get(predicted, 2))
        if method.startswith("gradcam"):
            method = "fallback-saliency"
        elif method == "unavailable-no-model":
            method = "fallback-saliency"
    overlay = overlay_heatmap(frame, heat)
    combo = side_by_side(frame, overlay)
    paths = {}
    for name, img in (("original", frame), ("gradcam", overlay),
                      ("comparison", combo)):
        if img is None:
            continue
        data = ve.encode_jpeg(img)
        if data is None:
            continue
        p = os.path.join(evidence_dir, "%s_%s.jpg" % (tag, name))
        with open(p, "wb") as f:
            f.write(data)
        paths[name] = p
    return {"method": method, "paths": paths}
