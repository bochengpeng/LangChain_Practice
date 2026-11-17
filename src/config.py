"""Shared configuration: environment loading and the LLM factory."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

load_dotenv(ROOT / ".env")

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def model_name() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def get_llm():
    """Gemini chat model (temperature 0 so evaluation runs are repeatable)."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatGoogleGenerativeAI(model=model_name(), temperature=0, max_retries=3, timeout=60)
