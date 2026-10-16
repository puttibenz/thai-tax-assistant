"""Configuration Settings for ThaiTax Assistant Serving Service."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """การตั้งค่าระบบผ่านตัวแปรสภาพแวดล้อม (Environment Variables)."""

    app_name: str = "ThaiTax Assistant Service"
    version: str = "1.0.0"
    environment: str = os.getenv("ENVIRONMENT", "development")
    debug: bool = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes")

    # Serving & LLM Engine Settings
    ollama_base_url: str = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    ).rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "thaitax-agent:3b-q4_K_M")
    request_timeout_seconds: float = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60.0"))

    # Vector Store & Knowledge Base
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "tax_chunks")


settings = Settings()
