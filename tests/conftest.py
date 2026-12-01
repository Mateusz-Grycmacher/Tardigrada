import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import easyocr  # noqa: F401
except ImportError:  # the parsing tests don't need the OCR models
    sys.modules["easyocr"] = types.SimpleNamespace(Reader=None)
try:
    import ujson  # noqa: F401
except ImportError:  # the app reads and writes json with ujson; json has the same interface
    sys.modules["ujson"] = json
