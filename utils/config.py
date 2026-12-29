import os
from datetime import datetime, timezone
from typing import Optional
from dotenv import load_dotenv

load_dotenv(override=False)


def get_gemini_api_key(override: Optional[str] = None) -> str:
    """Resolve Gemini API key from explicit override or .env / environment."""
    if override and override.strip() and override.strip() != "Enter_your_gemini_api_key":
        return override.strip()
    load_dotenv(override=False)
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_gemini_model(override: Optional[str] = None) -> str:
    """Resolve Gemini model name from override or .env / environment."""
    if override and override.strip():
        return override.strip()
    load_dotenv(override=False)
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()


def now_iso() -> str:
    """Return current local-aware ISO-8601 timestamp."""
    return datetime.now().astimezone().isoformat(timespec="seconds")
