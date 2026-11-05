"""Env-driven configuration with safe defaults. No hard dependency on .env files."""
import os


def _get_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _get_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _load_dotenv():
    """Load .env from the project root (real env vars always win)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        with open(os.path.join(root, ".env"), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key, val = key.strip(), val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except OSError:
        pass


_load_dotenv()


class Config:
    def __init__(self):
        # Classification thresholds (probability required to accept a class)
        self.fire_threshold = _get_float("FIRE_THRESHOLD", 0.55)
        self.smoke_threshold = _get_float("SMOKE_THRESHOLD", 0.55)
        # Temporal verification: candidate must persist this long before escalation
        self.min_sustained_seconds = _get_float("MIN_SUSTAINED_SECONDS", 2.0)
        # Process 1 of every N frames (latency control; never every frame via APIs)
        self.frame_sample_every = max(1, _get_int("FRAME_SAMPLE_EVERY", 5))
        # Evidence / storage locations
        self.data_dir = os.environ.get("DATA_DIR", "data")
        self.evidence_dir = os.path.join(self.data_dir, "evidence")
        self.db_path = os.path.join(self.data_dir, "firecascade.db")
        # Integrations (empty string = not configured -> dry-run / disabled)
        self.model_api_key = os.environ.get("MODEL_API_KEY", "")
        self.muse_model = os.environ.get("MUSE_SPARK_MODEL", "muse-spark-1.3")
        self.muse_base_url = os.environ.get(
            "MUSE_SPARK_BASE_URL", "https://api.meta.ai/v1").rstrip("/")
        self.telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.telegram_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
        # Model weights drop-in (original trained weights go here)
        self.weights_path = os.environ.get(
            "FIRENET_WEIGHTS", os.path.join("models", "firenet_mobilenetv2.h5"))
        self.port = _get_int("PORT", 8080)

    @property
    def muse_configured(self):
        return bool(self.model_api_key)

    @property
    def telegram_configured(self):
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    def ensure_dirs(self):
        os.makedirs(self.evidence_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)


_config = None


def get_config():
    global _config
    if _config is None:
        _config = Config()
    return _config
