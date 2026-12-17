import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))

DATABASE_URL = f"sqlite:///{DATA_DIR / 'documind.db'}"
CHROMA_PATH = str(DATA_DIR / "chroma")

CHUNK_WORDS = 600      # roughly 800 tokens
CHUNK_OVERLAP = 100
TOP_K = 5
