import os
import sys
import tempfile
from pathlib import Path

os.environ["ENABLE_ML"] = "0"  # tests exercise the lightweight fallback path
os.environ.setdefault("DB_PATH", str(Path(tempfile.mkdtemp()) / "test_history.db"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))