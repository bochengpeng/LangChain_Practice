"""Shared configuration: environment loading and the LLM factory."""
import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
load_dotenv(ROOT / ".env")

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def model_name() -> str:
    raw = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    return raw or DEFAULT_MODEL


def fallback_model_names(primary: Optional[str] = None) -> List[str]:
    """Return optional fallback model IDs from GEMINI_FALLBACK_MODELS (excluding primary)."""
    active_primary = primary or model_name()
    raw = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()
    if not raw:
        return []
    ordered: List[str] = []
    for candidate in raw.split(","):
        name = candidate.strip()
        if name and name != active_primary and name not in ordered:
            ordered.append(name)
    return ordered


def get_llm(model: Optional[str] = None, max_retries: int = 3, timeout: int = 60):
    """Create a Gemini chat model for the configured model ID."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set. Please go to file .env and add your key.")
    return ChatGoogleGenerativeAI(model=model or model_name(), max_retries=max_retries, timeout=timeout)


def get_fallback_llms(primary: Optional[str] = None) -> List:
    """Create optional fallback Gemini chat models when GEMINI_FALLBACK_MODELS is set."""
    return [get_llm(model=name) for name in fallback_model_names(primary)]
