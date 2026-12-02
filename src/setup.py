"""Standalone executable of the app (cx_Freeze 7): python setup.py build -> build/exe.<platform>/TarMass.
The trained models found at the config.py paths are copied to models/ next to the executable (HRNet only as
ONNX, MMPose is not included), together with the EasyOCR models of the scale detector (~/.EasyOCR/model)."""
import sys
import zipfile
from pathlib import Path

from cx_Freeze import Executable, setup

import keypoints_detector.config as cfg

sys.setrecursionlimit(5000)

VERSION = "2.0.0"

if not Path("gui/icons").is_dir():  # the icons are kept in the repository as a zip
    with zipfile.ZipFile("gui/icons.zip") as icons:
        icons.extractall("gui")


def model_files():
    """(source, models/<name>) of the weights and ONNX exports that exist"""
    files = []
    for path, name in ((cfg.RCNN_MODEL_PATH, "keypoints_detector_best"), (cfg.YOLO_MODEL_PATH, "yolo26m_pose")):
        for source in (Path(path), Path(path).with_suffix(".onnx")):
            if source.is_file():
                files.append((str(source), f"models/{name}{source.suffix}"))
    hrnet_onnx = Path(cfg.HRNET_MODEL_PATH).with_suffix(".onnx")
    if hrnet_onnx.is_file():
        files.append((str(hrnet_onnx), "models/hrnet_best.onnx"))

    ocr_dir = Path.home() / ".EasyOCR" / "model"
    for name in ("craft_mlt_25k.pth", "english_g2.pth"):
        if (ocr_dir / name).is_file():
            files.append((str(ocr_dir / name), f"models/easyocr/{name}"))
        else:
            print(f"[Warning] {ocr_dir / name} not found: run the app once to download the OCR models")
    for name in ("keypoints_detector_best", "yolo26m_pose", "hrnet_best"):
        if not any(Path(target).stem == name for _, target in files):
            print(f"[Warning] no {name} model: that approach will not work in the executable")
    return files


build_options = {
    "packages": ["PyQt5.uic", "PyQt5.QtWebEngineWidgets", "torch", "torchvision", "ultralytics", "onnxruntime", "easyocr", "pandas", "scipy",
                 "seaborn", "matplotlib", "fpdf", "pycocotools", "cv2", "yaml", "ujson"],
    # the app modules go to library.zip as compiled code only; as a directory, cx_Freeze would copy all files of
    # src/keypoints_detector, with the datasets and the training runs
    "zip_include_packages": ["gui", "keypoints_detector", "report", "scale_detector"],
    "includes": ["keypoints_detector.hrnet.predict", "keypoints_detector.hrnet.topdown",
                 "keypoints_detector.onnx_utils"],
    "include_files": [("gui/icons", "icons"), ("gui/app_window.ui", "app_window.ui"),
                      ("gui/instance_window.ui", "instance_window.ui"),
                      ("../docs/user_manual.pdf", "user_manual.pdf"), ("../LICENSE", "LICENSE"),
                      ("scale_detector/bar_classifier.json", "models/bar_classifier.json")] + model_files(),
    # training, evaluation and export only
    "excludes": ["tkinter", "mmpose", "mmcv", "mmengine", "mmdet", "ray", "tensorboard", "albumentations",
                 "onnx", "onnxslim", "pytest", "IPython", "notebook"],
}

exe = Executable(
    "run_gui_app.py",
    base="gui" if sys.platform == "win32" else None,
    target_name="TarMass",
)

setup(
    name="TarMass",
    version=VERSION,
    description="Tardigrade biomass estimation tool.",
    license="AGPL-3.0",
    options={"build_exe": build_options},
    executables=[exe],
)
