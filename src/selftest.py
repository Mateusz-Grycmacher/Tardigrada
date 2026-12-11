"""Self-test of a build: ``tarmass-cli selftest`` (or ``python selftest.py`` in src/).

Checks that the installed app can run its parts: Qt and the main window, the three models (ONNX Runtime, on a
synthetic photo and a box), the scale reading (EasyOCR models and the bar classifier), the report and the user manual.
Every check is imported and run on its own, so a broken part is one failed check and not a crash. Exit code 0 when
all pass.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np


def _photo():
    """A light photo with a dark tardigrade-like ellipse in the middle and a 100 um scale bar"""
    import cv2
    img = np.full((720, 960, 3), 210, np.uint8)
    cv2.ellipse(img, (480, 360), (180, 60), 20, 0, 360, (90, 110, 120), -1)
    cv2.rectangle(img, (700, 650), (900, 658), (0, 0, 0), -1)
    cv2.putText(img, "100 um", (740, 635), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return img


def check_version():
    from version import VERSION
    return VERSION


def check_qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtWebEngineWidgets import QWebEngineView  # noqa: F401  the help window
    from gui.main_window import UI
    app = QApplication.instance() or QApplication([])
    window = UI()
    combo = [window.detectionComboBox.itemText(i) for i in range(window.detectionComboBox.count())]
    window.close()
    app.processEvents()
    return ", ".join(combo)


def check_yolo():
    import keypoints_detector.config as cfg
    from keypoints_detector.yolo.predict import load_model
    path = cfg.inference_model_path(cfg.YOLO_MODEL_PATH)
    model = load_model()
    model.predict(_photo(), imgsz=1280, verbose=False)
    return Path(path).name


def _top_down(model_path):
    from keypoints_detector.hrnet.predict import TopDownKeypointDetector, default_pose_model_path
    path = default_pose_model_path(model_path)
    detector = TopDownKeypointDetector(pose_model_path=path)
    keypoints, _ = detector.keypoints(_photo(), np.array([[280, 270, 680, 450]], np.float32))
    if np.asarray(keypoints).shape != (1, 7, 2):
        raise ValueError(f"keypoints of shape {np.asarray(keypoints).shape}")
    return Path(path).name


def check_hrnet():
    import keypoints_detector.config as cfg
    return _top_down(cfg.HRNET_MODEL_PATH)


def check_dinov2():
    import keypoints_detector.config as cfg
    return _top_down(cfg.DINOV2_MODEL_PATH)


def check_scale():
    from scale_detector.bar_detector import BarClassifier, CLASSIFIER_PATH
    from scale_detector.scale_detector import read_scale
    BarClassifier(CLASSIFIER_PATH)
    scale, _ = read_scale(_photo())
    if scale["um"] != 100:
        raise ValueError(f"read {scale['um']} um instead of 100")
    return f"100 um read, {CLASSIFIER_PATH.name}"


def check_report():
    """A one-page PDF with a chart and the font of the report (from the data of matplotlib), as report/pdf.py"""
    import io
    import fpdf
    import matplotlib
    from matplotlib.figure import Figure
    figure = Figure(figsize=(3, 2))
    figure.add_subplot().plot([0, 1], [0, 1])
    png = io.BytesIO()
    figure.savefig(png, format="png")
    pdf = fpdf.FPDF()
    pdf.add_page()
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdf.add_font("DejaVu", "", str(fonts / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(fonts / "DejaVuSans-Bold.ttf"))
    pdf.set_font("DejaVu", "B", size=10)
    pdf.cell(text="TarMass selftest, 10 µm")
    pdf.image(png, w=60)
    return f"fpdf2 {fpdf.FPDF_VERSION}, {len(bytes(pdf.output()))} B"


def check_manual():
    from gui.help_window import manual_dirs
    index = [d / "index.html" for d in manual_dirs(Path(__file__).resolve().parents[1]) if (d / "index.html").is_file()]
    if not index:
        raise FileNotFoundError("no built user manual")
    return str(index[0].parent.name)


CHECKS = [("version", check_version), ("qt", check_qt), ("yolo", check_yolo), ("hrnet", check_hrnet),
          ("dinov2", check_dinov2), ("scale", check_scale), ("report", check_report), ("manual", check_manual)]


def main(names=()):
    failed = 0
    for name, check in CHECKS:
        if names and name not in names:
            continue
        start = time.perf_counter()
        try:
            detail = check()
        except Exception as e:  # every failure is reported, none stops the others
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
        else:
            print(f"ok   {name}: {detail} ({time.perf_counter() - start:.1f} s)", flush=True)
    print("selftest passed" if not failed else f"selftest failed: {failed} check(s)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
