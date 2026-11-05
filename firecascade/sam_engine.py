"""SAM 3.1 segmentation engine: fire/smoke region masks as evidence.

SAM is a segmentation assistant, NEVER the classifier: it only segments
regions proposed by the FireNetCNN cascade via box prompts. Uses Ultralytics
when installed and a checkpoint is resolvable; otherwise a validated
color-prior fallback, always labelled via `method` + `limitation`.
"""
import os

from . import video_engine as ve

_sam_model = None
_sam_error = "not probed"


def _probe():
    global _sam_model, _sam_error
    if _sam_model is not None or _sam_error != "not probed":
        return _sam_model
    try:
        from ultralytics import SAM  # type: ignore
        for ckpt in ("sam3.1b.pt", "sam_b.pt", "mobile_sam.pt"):
            try:
                _sam_model = SAM(ckpt)
                _sam_error = ""
                break
            except Exception:
                continue
        if _sam_model is None:
            _sam_error = "no downloadable SAM checkpoint resolved"
    except Exception as e:
        _sam_error = "ultralytics unavailable: %s" % e
    return _sam_model


class SAMEngine:
    def __init__(self, config):
        self.config = config
        self.model = _probe()

    @property
    def available(self):
        return self.model is not None

    @property
    def limitation(self):
        if self.available:
            return ""
        return ("SAM checkpoint unavailable (%s); using validated color-prior "
                "region masks instead of learned segmentation." % _sam_error)

    def _prompt_boxes(self, frame, predicted):
        """Derive box prompts from the cascade's candidate cue regions."""
        if not ve.available() or frame is None:
            return []
        import numpy as np
        h, w = frame.shape[:2]
        hsv = ve.cv2.cvtColor(frame, ve.cv2.COLOR_BGR2HSV)
        if predicted == "fire":
            mask = ve.cv2.inRange(hsv, np.array([8, 120, 120]),
                                  np.array([25, 255, 255]))
        else:
            gray = ve.cv2.cvtColor(frame, ve.cv2.COLOR_BGR2GRAY)
            mask = ve.cv2.inRange(gray, 90, 175)
        cnts, _ = ve.cv2.findContours(mask, ve.cv2.RETR_EXTERNAL,
                                       ve.cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in sorted(cnts, key=ve.cv2.contourArea, reverse=True)[:3]:
            if ve.cv2.contourArea(c) < 200:
                continue
            x, y, bw, bh = ve.cv2.boundingRect(c)
            boxes.append([x / w, y / h, (x + bw) / w, (y + bh) / h])
        return boxes

    def segment(self, frame, predicted, evidence_dir, tag):
        """Return {method, limitation, mask_path, overlay_path, crop_paths}."""
        os.makedirs(evidence_dir, exist_ok=True)
        if self.model is not None:
            try:
                return self._sam_segment(frame, evidence_dir, tag)
            except Exception as e:
                return self._fallback(frame, predicted, evidence_dir, tag,
                                      "sam-runtime-error: %s" % e)
        return self._fallback(frame, predicted, evidence_dir, tag,
                              self.limitation)

    def _sam_segment(self, frame, evidence_dir, tag):
        import numpy as np
        boxes = self._prompt_boxes(frame, "fire")
        results = self.model.predict(frame, bboxes=boxes or None, verbose=False)
        masks = results[0].masks
        if masks is None:
            raise RuntimeError("SAM returned no masks")
        m = masks.data.cpu().numpy().max(axis=0)
        return self._render(frame, (m > 0.5).astype(np.uint8) * 255,
                            evidence_dir, tag, "sam-3.1", "")

    def _fallback(self, frame, predicted, evidence_dir, tag, limitation):
        import numpy as np
        boxes = self._prompt_boxes(frame, predicted)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        h, w = frame.shape[:2]
        for x1, y1, x2, y2 in boxes:
            mask[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 255
        mask = ve.cv2.GaussianBlur(mask, (15, 15), 0)
        return self._render(frame, mask, evidence_dir, tag,
                            "color-prior-fallback", limitation)

    def _render(self, frame, mask, evidence_dir, tag, method, limitation):
        import numpy as np
        tint = np.zeros_like(frame)
        tint[:, :, 2] = mask  # ember-red mask overlay
        overlay = ve.cv2.addWeighted(frame, 0.65, tint, 0.35, 0)
        contours, _ = ve.cv2.findContours(mask, ve.cv2.RETR_EXTERNAL,
                                          ve.cv2.CHAIN_APPROX_SIMPLE)
        ve.cv2.drawContours(overlay, contours, -1, (0, 140, 255), 2)
        paths = {}
        for name, img in (("sam_mask", mask), ("sam_overlay", overlay)):
            data = ve.encode_jpeg(img if len(img.shape) == 3 else
                                  ve.cv2.cvtColor(img, ve.cv2.COLOR_GRAY2BGR))
            if data is None:
                continue
            p = os.path.join(evidence_dir, "%s_%s.jpg" % (tag, name))
            with open(p, "wb") as f:
                f.write(data)
            paths[name] = p
        crops = []
        for i, c in enumerate(sorted(contours, key=ve.cv2.contourArea,
                                     reverse=True)[:2]):
            x, y, bw, bh = ve.cv2.boundingRect(c)
            crop = frame[max(0, y - 8):y + bh + 8, max(0, x - 8):x + bw + 8]
            data = ve.encode_jpeg(crop)
            if data is None:
                continue
            p = os.path.join(evidence_dir, "%s_crop%d.jpg" % (tag, i))
            with open(p, "wb") as f:
                f.write(data)
            crops.append(p)
        paths["crops"] = crops
        return {"method": method, "limitation": limitation,
                "mask_pixels": int((mask > 0).sum()), "paths": paths}
