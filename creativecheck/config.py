from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CC_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///creativecheck.db"
    redis_url: str = "redis://localhost:6379/0"
    admin_token: str = "change-me"
    model_path: str = "models/creativecheck-v1.onnx"
    policies_dir: str = "policies"
    # image safety limits (see ADR-0003)
    max_bytes: int = 5 * 1024 * 1024
    max_pixels: int = 25_000_000
    max_side: int = 8192
    # batch mode
    max_batch_items: int = 50
    batch_size: int = 16  # micro-batch size for the worker
    batch_wait_ms: int = 50  # how long a worker waits to fill a micro-batch
    image_ttl_s: int = 3600
    worker_id: str = "w1"
    worker_metrics_port: int = 9101
    # webhooks
    webhook_secret: str = "change-me-too"
    allow_private_webhooks: bool = False
    # optional OCR for disallowed-claims check (needs the tesseract binary)
    ocr: str = "auto"  # auto | tesseract | off


def get_settings() -> Settings:
    return Settings()
