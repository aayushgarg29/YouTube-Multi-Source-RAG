"""
config.py - Global Configuration
=================================
Central place for all configurable settings.
Change values here to tune the RAG pipeline behaviour.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ---------------------------------------------------------
# API KEYS
# ---------------------------------------------------------
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ---------------------------------------------------------
# MODEL NAMES
# ---------------------------------------------------------
GEMINI_LLM_MODEL: str = os.getenv("GEMINI_LLM_MODEL", "gemini-flash-latest")
GEMINI_EMBEDDING_MODEL: str = "models/gemini-embedding-001"
WHISPER_MODEL_SIZE: str = "base"

# ---------------------------------------------------------
# CHUNKING SETTINGS
# ---------------------------------------------------------
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50

# ---------------------------------------------------------
# RETRIEVAL SETTINGS
# ---------------------------------------------------------
TOP_K_RESULTS: int = 5

# ---------------------------------------------------------
# CONVERSATION MEMORY
# ---------------------------------------------------------
MAX_MEMORY_TURNS: int = 6

# ---------------------------------------------------------
# FFMPEG (used only for the Faster-Whisper fallback pipeline)
# ---------------------------------------------------------
# Leave empty to auto-provision ffmpeg via the `imageio-ffmpeg` pip
# package (no system install needed). Set this only if you want to
# force a specific system ffmpeg binary/folder.
FFMPEG_LOCATION: str = os.getenv("FFMPEG_LOCATION", "")

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH: str = os.path.join(BASE_DIR, "chroma_db")
DOWNLOADS_PATH: str = os.path.join(BASE_DIR, "downloads")
TRANSCRIPTS_PATH: str = os.path.join(BASE_DIR, "transcripts")
EXPORTS_PATH: str = os.path.join(BASE_DIR, "exports")
CACHE_PATH: str = os.path.join(BASE_DIR, "cache")

# ---------------------------------------------------------
# CHROMADB SETTINGS
# ---------------------------------------------------------
CHROMA_COLLECTION_NAME: str = "youtube_rag"

# ---------------------------------------------------------
# EMBEDDING SETTINGS
# ---------------------------------------------------------
EMBEDDING_RETRY_DELAY: float = 1.0
EMBEDDING_MAX_RETRIES: int = 3

# ---------------------------------------------------------
# EXPORT SETTINGS
# ---------------------------------------------------------
PROJECT_TITLE: str = "YouTube Multi-Source Conversational RAG"
PDF_AUTHOR: str = "YouTube RAG App"
