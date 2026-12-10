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

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtGui import QColor, QImage, QPainter  # noqa: E402
from PyQt5.QtWidgets import QApplication, QFileDialog, QStyleOptionGraphicsItem  # noqa: E402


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
    assert [w.models_names[n] for n in names] == ["yolo", "yolo_hrnet", "yolo_dinov2"]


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


def test_every_class_has_a_colour(window):
    w, *_ = window
    from gui.theme import PALETTES
    assert all(set(palette) == set(w.category_names.values()) for palette in PALETTES.values())
    assert all(len(set(palette.values())) == len(palette) for palette in PALETTES.values())


def test_names_in_the_lists_are_known(window):
    w, *_ = window
    for box, names in ((w.scaleComboBox, w.scale_methods), (w.interpolationComboBox, w.interpolation_methods),
                       (w.detectionComboBox, w.models_names)):
        assert [box.itemText(i) for i in range(box.count())] == list(names)
    from gui.utils import InstanceWindow
    dialog = InstanceWindow(str(w.find_file_dir("src/gui/instance_window.ui")))
    box = dialog.comboBox
    assert {box.itemText(i) for i in range(box.count())} == set(w.category_names)
    assert w.spline_interpolation_algorithm == "quadratic" and w.scale_method == "classifier"


def test_buttons_and_progress_follow_the_work(window):
    w, *_ = window
    w.set_running("Measuring")
    assert not w.calculateButton.isEnabled() and w.stopButton.isEnabled()
    w.textbox_print_msg("[2/5] Mass calculated: a.jpg\n")
    assert (w.progress_bar.value(), w.progress_bar.maximum()) == (2, 5)
    w.calc_mass_worker(lambda: False)  # ends, with an error or not
    QApplication.processEvents()
    assert w.calculateButton.isEnabled() and not w.stopButton.isEnabled() and w.status_label.text() == "Ready"


def test_label_change_recolours_the_object(window):
    w, *_ = window
    rect = w.create_tardigrade("eutar_bla", [10, 10, 60, 60], [[20 + 5 * i, 30] for i in range(7)], 1)
    label = rect.data(1).get_label()
    w.recolour(label, "heter_ech")
    colour = w.colours["heter_ech"].lower()
    assert rect.pen().color().name() == colour and label.defaultTextColor().name() == colour
    assert all(pt.childItems()[0].brush().color().name() == colour for pt in rect.data(1).get_keypoints())


def test_next_opens_the_first_photo_first(window, tmp_path, monkeypatch):
    w, _, cv2 = window
    for k in range(2):
        cv2.imwrite(str(tmp_path / f"{k}.jpg"), np.zeros((30, 40, 3), dtype=np.uint8))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path)))
    w.select_folder_in()
    w.next_image()
    assert w.current_image == 0 and not w.first_image and w.photosCountLabel.text() == "1 / 2"
    w.next_image()
    assert w.photosCountLabel.text() == "2 / 2"


def test_scale_pixels(window, tmp_path, monkeypatch):
    w, _, cv2 = window
    for k in range(2):
        cv2.imwrite(str(tmp_path / f"{k}.jpg"), np.zeros((300, 400, 3), dtype=np.uint8))
        bbox = [10.5, 10, 110.5, 20] if k else []  # the first photo without a scale
        (tmp_path / f"{k}.json").write_text(json.dumps({"path": str(tmp_path / f"{k}.jpg"), "scale_bbox": bbox,
                                                        "scale_value": 200.0 if k else 0.0, "annotations": []}))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path)))
    w.select_folder_in()
    w.select_folder_out()

    def saved(k):
        w.save_points()
        data = json.loads((tmp_path / f"{k}.json").read_text())
        x1, y1, x2, y2 = data["scale_bbox"] or [0, 0, 0, 0]
        return data["scale_value"], max(x2 - x1, y2 - y1)

    w.next_image()
    assert w.scalePixelsSpinBox.value() == 0 and saved(0)[1] == 0
    w.scaleSpinBox.setValue(500)
    w.scalePixelsSpinBox.setValue(120)
    assert saved(0) == (500, pytest.approx(120))
    w.scaleSpinBox.setValue(0.25)
    w.scaleUnitComboBox.setCurrentText("mm")
    assert saved(0)[0] == pytest.approx(250)
    w.next_image()
    assert w.scaleUnitComboBox.currentText() == "µm" and w.scaleSpinBox.value() == 200
    assert w.scalePixelsSpinBox.value() == 100 and saved(1) == (200, pytest.approx(100))  # opening changes nothing
    w.scalePixelsSpinBox.setValue(6)  # shorter than the height of the box
    assert saved(1)[1] == pytest.approx(6)
    w.scalePixelsSpinBox.setValue(0)
    assert saved(1)[1] == 0 and w.scale_item() is None


def test_number_box_takes_a_point_and_a_comma(window):
    from gui.utils import NumberSpinBox
    box = NumberSpinBox()
    box.setDecimals(4)
    box.setMaximum(1000)
    for text in ("0.5", "0,5"):
        box.setValue(0)
        assert box.validate(text, 3)[0] == 2
        assert box.valueFromText(text) == 0.5
    box.setValue(500)
    assert box.text() == "500"


def test_classes_of_the_window_are_the_annotation_classes(window):
    w, *_ = window
    import keypoints_detector.config as cfg
    from gui.theme import CLASS_COLOURS
    names = list(w.category_names.values())
    assert names[:-1] == cfg.ANNOTATION_CLASSES[1:] and names[-1] == "scale"
    assert all(name in CLASS_COLOURS for name in names)


def test_class_label_is_black_or_white_on_the_colour_of_the_class(window):
    w, *_ = window
    from gui.theme import halo_colour
    from gui.utils import LabelItem
    rect = w.create_tardigrade("heter_ech", [10, 10, 60, 60], [[20 + 5 * i, 30] for i in range(7)], 1)
    label = rect.data(1).get_label()
    assert isinstance(label, LabelItem)
    image = QImage(200, 60, QImage.Format_RGB32)
    image.fill(Qt.white)
    painter = QPainter(image)
    label.paint(painter, QStyleOptionGraphicsItem())
    painter.end()
    box = label.boundingRect()
    colour = w.colours["heter_ech"]
    assert image.pixelColor(3, int(box.height() / 2)).name() == colour.lower()
    text = halo_colour(colour).name()  # black on the bright red
    assert any(image.pixelColor(x, int(box.height() / 2)).name() == text for x in range(int(box.width())))


def test_logo_in_the_menu_bar(window):
    w, *_ = window
    assert w.menuBar().cornerWidget(Qt.TopLeftCorner) is w.logo and not w.logo.pixmap().isNull()


def test_skeleton_prior_box_only_for_top_down_models_and_passed_to_the_inference(window, monkeypatch):
    w, run_gui_app, _ = window
    for name, model in w.models_names.items():
        w.detectionComboBox.setCurrentText(name)
        assert w.structuredBox.isHidden() == (model not in ("yolo_hrnet", "yolo_dinov2"))
    w.detectionComboBox.setCurrentText("YOLO26 + HRNet")
    assert w.structuredBox.isChecked() and w.structured_decoding
    calls = []
    monkeypatch.setattr(run_gui_app, "run_inference", lambda *args: calls.append(args))
    w.structuredBox.setChecked(False)
    w.stop_flag = False
    w.inference_worker(lambda: False)
    assert calls[0][3] == "yolo_hrnet" and calls[0][-1] is False
    w.structuredBox.setChecked(True)
    w.detectionComboBox.setCurrentIndex(0)


def drawing_started(w, monkeypatch):
    """'Add object' and the first click: the new tardigrade follows the mouse."""
    from PyQt5.QtCore import QEvent, QPoint, QPointF
    from PyQt5.QtGui import QMouseEvent
    click = QMouseEvent(QEvent.MouseButtonPress, QPointF(QPoint(60, 60)), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    w.window = types.SimpleNamespace(comboBox=types.SimpleNamespace(currentText=lambda: "Eutardigrada"))
    w.create_instance_flag, w.follow_mouse_flag = True, False
    w.eventFilter(w.graphicsView.viewport(), click)
    assert w.follow_mouse_flag and w.memory_item is not None


def mouse_move(w):
    from PyQt5.QtCore import QEvent, QPoint, QPointF
    from PyQt5.QtGui import QMouseEvent
    move = QMouseEvent(QEvent.MouseMove, QPointF(QPoint(90, 80)), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    w.eventFilter(w.graphicsView.viewport(), move)


@pytest.mark.parametrize("interrupt", ["next image", "delete"])
def test_drawing_interrupted_by_another_image_or_delete(window, tmp_path, monkeypatch, interrupt):
    w, _, cv2 = window
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for k in range(2):
        cv2.imwrite(str(img_dir / f"{k}.jpg"), np.zeros((300, 400, 3), dtype=np.uint8))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(img_dir)))
    w.select_folder_in()
    w.select_folder_out()
    w.imagesListWidget.setCurrentRow(0)
    w.open_image()
    drawing_started(w, monkeypatch)
    import gc
    if interrupt == "next image":
        w.next_image()
        gc.collect()  # the scene of the previous image and its objects are gone
    else:
        w.memory_item.get_rectangle().setSelected(True)
        w.delete_selected()
    mouse_move(w)  # was: RuntimeError: wrapped C/C++ object of type QGraphicsRectItem has been deleted
    assert not w.follow_mouse_flag and not w.create_instance_flag and w.memory_item is None


def test_outline_contrasts_with_the_colour():
    from gui.theme import PALETTES, halo_colour
    from PyQt5.QtGui import QColor
    for palette in PALETTES.values():
        for colour in palette.values():
            assert abs(halo_colour(colour).lightnessF() - QColor(colour).lightnessF()) >= 0.4


def test_palette_choice_recolours_the_photo(window, tmp_path, monkeypatch):
    w, _, cv2 = window
    from gui.theme import PALETTES
    from gui.utils import TardigradeItem
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for k in range(2):
        cv2.imwrite(str(img_dir / f"{k}.jpg"), np.zeros((300, 400, 3), np.uint8))
        ann = {"label": 3, "bbox": [50, 50, 150, 100],
               "keypoints": [[60 + 20 * i, 75] for i in range(5)] + [[110, 60], [110, 90]]}
        (img_dir / f"{k}.json").write_text(json.dumps({"path": str(img_dir / f"{k}.jpg"), "scale_bbox": [10, 10, 110, 20],
                                                       "scale_value": 200.0, "annotations": [ann]}))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(img_dir)))
    w.select_folder_in()
    w.select_folder_out()
    assert [w.colourComboBox.itemText(i) for i in range(w.colourComboBox.count())] == list(PALETTES)
    assert w.colourComboBox.currentText() == "Bright" and w.colours is PALETTES["Bright"]
    w.imagesListWidget.setCurrentRow(0)
    w.open_image()
    try:
        for name in PALETTES:
            w.colourComboBox.setCurrentText(name)
            tard = next(i for i in w.scene.items() if isinstance(i, TardigradeItem))
            colour = PALETTES[name][tard.get_label().toPlainText()].lower()
            assert tard.get_rectangle().pen().color().name() == colour
            assert all(pt.childItems()[0].brush().color().name() == colour for pt in tard.get_keypoints())
            assert w.scale_item().pen().color().name() == PALETTES[name]["scale"].lower()
            assert PALETTES[name]["eutar_tra"].lower() in w.legend.text().lower()
        w.next_image()  # the chosen palette stays for the other photos
        tard = next(i for i in w.scene.items() if isinstance(i, TardigradeItem))
        assert tard.get_rectangle().pen().color().name() == PALETTES[name]["eutar_tra"].lower()
    finally:
        w.colourComboBox.setCurrentText("Bright")


def test_objects_are_drawn_in_two_colours(window):
    """Every line and keypoint has the colour of its class and black or white, seen on any photo."""
    w, *_ = window
    rect = w.create_tardigrade("eutar_tra", [20, 20, 180, 60], [[40 + 25 * i, 40] for i in range(5)] + [[120, 28], [120, 52]], 1)
    tard = rect.data(1)
    colour = w.colours["eutar_tra"].lower()
    for background in (Qt.white, Qt.black):
        image = QImage(200, 80, QImage.Format_RGB32)
        image.fill(background)
        painter = QPainter(image)
        rect.paint(painter, QStyleOptionGraphicsItem())
        tard.get_keypoints()[0].childItems()[0].paint(painter, QStyleOptionGraphicsItem())
        painter.end()
        top = {image.pixelColor(x, 20).name() for x in range(25, 175)}
        assert colour in top and len(top - {colour, QColor(background).name()}) <= 3  # its colour and black or white
        assert {"#000000", colour} <= top or {"#ffffff", colour} <= top
        ring = [image.pixelColor(int(40 + dx), 40).lightness() for dx in (-4, -3, -2, 2, 3, 4)]
        assert min(ring) < 40 or max(ring) > 215  # black or white around the keypoint


def test_window_fits_a_small_screen(window):
    w, *_ = window
    assert w.minimumSizeHint().width() <= 1280  # the default width of the window


def test_manual_page_from_the_disk_or_online(tmp_path):
    from gui.help_window import ONLINE, manual_url
    (tmp_path / "correcting.html").write_text("<html></html>")
    url = manual_url("correcting", "the-scale", [tmp_path / "missing", tmp_path])
    assert url.isLocalFile() and url.toLocalFile() == str(tmp_path / "correcting.html") and url.fragment() == "the-scale"
    assert manual_url("models", dirs=[tmp_path]).toString() == ONLINE + "models.md"  # not built


def test_every_page_of_the_manual_is_in_its_navigation():
    yaml = pytest.importorskip("yaml")
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "mkdocs.yml").read_text().replace("!!python", "#"))
    nav = {page for item in config["nav"] for page in item.values()}
    assert nav == {p.name for p in (root / "docs/manual").glob("*.md")}
    for page in ("quick-start", "correcting"):  # opened by F1
        assert f"{page}.md" in nav


def test_f1_opens_the_page_of_the_bookmark(window, monkeypatch):
    w, *_ = window
    pages = []
    monkeypatch.setattr(w.help_window, "open", lambda page="index", anchor="": pages.append(page))
    for tab in (w.controlTab, w.correctionToolTab):
        w.tabWidget.setCurrentWidget(tab)
        w.open_context_help()
    w.open_help()
    assert pages == ["quick-start", "correcting", "index"]
    w.tabWidget.setCurrentWidget(w.controlTab)


def test_folder_dialogs_open_in_the_chosen_folder_or_the_users_folder(window, tmp_path):
    """Never in the current directory, which is the folder of the program when the app is installed"""
    w, _, _ = window
    from pathlib import Path
    assert w.dialog_dir(tmp_path, None) == str(tmp_path)
    assert w.dialog_dir(None, tmp_path) == str(tmp_path)
    assert w.dialog_dir(tmp_path / "removed", None) != str(tmp_path / "removed")
    start = Path(w.dialog_dir(None, None))
    assert start.is_dir() and start != Path.cwd()


def test_splash_screen_before_the_main_window():
    from gui.splash import create_app, icon_path, show_splash
    app = create_app()
    assert create_app() is app  # created once
    splash = show_splash(app, "1.1.0")
    assert splash.isVisible() and icon_path().name == "tarmass_icon.png"
    splash.close()
    # as in packaging/tarmass_entry.py: the app is not kept by the caller, and the splash screen must survive it
    import gc
    from PyQt5 import sip
    splash = show_splash(create_app(), "1.1.0")
    gc.collect()
    assert not sip.isdeleted(splash) and splash.isVisible()
    splash.close()
