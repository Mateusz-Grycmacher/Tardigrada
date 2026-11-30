import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import easyocr  # noqa: F401
except ImportError:  # the parsing tests don't need the OCR models
    sys.modules["easyocr"] = types.SimpleNamespace(Reader=None)
