"""Video processing engine: decode, sample, timestamp, preprocess, metadata.

One shared path for uploaded files and live frames. Heavy work (OpenCV) is
optional: without cv2 the engine still handles image bytes, so the pipeline
and dashboard stay functional in degraded mode.
"""
import time

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    _CV2 = True
except Exception:
    cv2 = None
    np = None
    _CV2 = False

TARGET_SIZE = (224, 224)  # MobileNetV2 input, matches original preprocessing
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def available():
    return _CV2


def decode_image_bytes(data):
    """Decode JPEG/PNG bytes -> BGR array. Returns None when undecodable."""
    if not _CV2 or not data:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def preprocess(frame):
    """Resize + normalize to MobileNetV2 input (float32, [-1, 1])."""
    if not _CV2 or frame is None:
        return None
    small = cv2.resize(frame, TARGET_SIZE)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype("float32")
    return (rgb / 127.5) - 1.0


def frame_signature(frame):
    """Cheap hash for duplicate-frame suppression (None-safe)."""
    if not _CV2 or frame is None:
        return None
    small = cv2.resize(frame, (32, 32)).tobytes()
    return hash(small)


def video_metadata(path):
    meta = {"path": path, "fps": 0.0, "frames": 0, "seconds": 0.0,
            "width": 0, "height": 0, "decodable": False}
    if not _CV2:
        return meta
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return meta
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        meta.update({
            "fps": round(fps, 2), "frames": frames,
            "seconds": round(frames / fps, 2) if fps else 0.0,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "decodable": True,
        })
    finally:
        cap.release()
    return meta


def iter_video_frames(path, sample_every=5, max_frames=0):
    """Yield (frame, frame_time_seconds) with sampling + timestamp sync.

    frame_time comes from the container (POS_MSEC), so predictions keep the
    original video timestamp even when frames are skipped.
    """
    if not _CV2:
        raise RuntimeError("opencv-python is not installed; cannot decode video")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("cannot open video: %s" % path)
    idx, kept, last_sig = 0, 0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if (idx - 1) % max(1, sample_every):
                continue
            sig = frame_signature(frame)
            if sig is not None and sig == last_sig:
                continue  # duplicate-frame suppression
            last_sig = sig
            msec = cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0
            yield frame, msec / 1000.0
            kept += 1
            if max_frames and kept >= max_frames:
                break
    finally:
        cap.release()


def encode_jpeg(frame, quality=85):
    if not _CV2 or frame is None:
        return None
    ok, buf = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None
