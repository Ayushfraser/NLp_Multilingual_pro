import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("DB_PATH", BASE_DIR / "history.db"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "300000"))
ENABLE_ML = os.getenv("ENABLE_ML", "1") == "1"          # set 0 for the lightweight path
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "csebuetnlp/mT5_multilingual_XLSum")
EMBED_MODEL = os.getenv("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
UNICODE_FONT_PATH = os.getenv("UNICODE_FONT_PATH", "")  # e.g. NotoSansDevanagari-Regular.ttf for Hindi PDFs