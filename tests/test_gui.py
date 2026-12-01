"""The application window, offscreen (needs PyQt5 with QtWebEngine)."""
import json
import os
import sys
import types

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
pytest.importorskip("PyQt5.QtWebEngineWidgets")
try:
    import report.report  # noqa: F401
except ImportError:  # the report needs fpdf2, not the window
    sys.modules["report.report"] = types.SimpleNamespace(generate_report=lambda *args: None)
try:
    import estimate_biomass  # noqa: F401
except ImportError:  # the models (torch, ultralytics) are not needed for the window
    sys.modules["estimate_biomass"] = types.SimpleNamespace(run_inference=lambda *args: None,
                                                            run_calc_mass=lambda *args: None)

from PyQt5.QtWidgets import QApplication, QFileDialog  # noqa: E402


@pytest.fixture(scope="module")
def window():
    cv2 = pytest.importorskip("cv2")
    os.chdir(os.path.join(os.path.dirname(__file__), "..", "src"))  # the app is started from src/
    import run_gui_app
    app = QApplication.instance() or QApplication(sys.argv)
    w = run_gui_app.MainWindow()
    yield w, run_gui_app, cv2
    w.close()
    app.processEvents()


def test_models(window):
    w, *_ = window
    names = [w.detectionComboBox.itemText(i) for i in range(w.detectionComboBox.count())]
    assert [w.models_names[n] for n in names] == ["yolo", "kpt_rcnn", "yolo_hrnet"]


def test_nothing_to_save_before_an_image_is_opened(window):
    w, *_ = window
    w.next_image()
    w.previous_image()
    w.save_points()


def test_correction_tool_uses_the_save_directory(window, tmp_path, monkeypatch):
    w, _, cv2 = window
    img_dir, out_dir = tmp_path / "images", tmp_path / "out"
    img_dir.mkdir()
    out_dir.mkdir()
    for k in range(2):
        cv2.imwrite(str(img_dir / f"{k}.jpg"), np.zeros((300, 400, 3), dtype=np.uint8))
        scale = {"scale_bbox": [10, 10, 110, 20], "scale_value": 200.0} if k else {"scale_bbox": [], "scale_value": 0.0}
        ann = {"label": 1, "bbox": [50, 50, 150, 100], "keypoints": [[60 + 20 * i, 75] for i in range(5)] + [[110, 60], [110, 90]]}
        (out_dir / f"{k}.json").write_text(json.dumps({"path": str(img_dir / f"{k}.jpg"), **scale, "annotations": [ann]}))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(img_dir)))
    w.select_folder_in()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(out_dir)))
    w.select_folder_out()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    w.select_folder_in()  # cancelled: the directories stay
    assert w._folder_path_in == img_dir and w._folder_path_out == out_dir and len(w.images_paths) == 2
    from gui.utils import TardigradeItem
    for row in range(2):  # the first one without a scale
        w.imagesListWidget.setCurrentRow(row)
        w.open_image()
        assert sum(isinstance(i, TardigradeItem) for i in w.scene.items()) == 1
        w.save_points()
        saved = json.loads((out_dir / f"{row}.json").read_text())
        assert len(saved["annotations"]) == 1 and "scale_value" in saved and "scale_bbox" in saved
    assert not list(img_dir.glob("*.json"))


def test_worker_error_frees_the_buttons(window, monkeypatch):
    w, run_gui_app, _ = window

    def fail(*args):
        raise RuntimeError("weights not found")
    monkeypatch.setattr(run_gui_app, "run_inference", fail)
    w.stop_flag = False
    w.inference_worker(lambda: False)
    assert w.stop_flag and not w.stop_proc_threads_flag


def test_colours_stay_in_the_palette(window):
    w, *_ = window
    for _ in range(5000):
        w.random_qt_colour()
