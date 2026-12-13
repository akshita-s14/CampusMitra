"""Configuration and constants for CampusMitra."""

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

DOCS_DIR = BASE_DIR / "docs"
DATA_DIR = BASE_DIR / "data"
INDEX_PATH = DATA_DIR / "index.npz"

# Chunking & retrieval defaults
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
TOP_K = 3
SIMILARITY_THRESHOLD = 0.30
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# LLM configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_TEMPERATURE = 0.1
LLM_TIMEOUT = 30
LLM_MAX_RETRIES = 2

# Agent configuration
MAX_AGENT_STEPS = 5


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging format once for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
