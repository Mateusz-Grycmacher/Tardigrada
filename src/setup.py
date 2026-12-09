"""Standalone executable of the app (cx_Freeze 7): python setup.py build -> build/exe.<platform>/TarMass.
The trained models found at the config.py paths are copied to models/ next to the executable (HRNet and DINOv2 only
as ONNX, MMPose is not included), together with the EasyOCR models of the scale detector (~/.EasyOCR/model), and the user
manual built by mkdocs (mkdocs build in the repository, build/manual) to manual/."""
import shutil
import sys
import zipfile
from pathlib import Path

from cx_Freeze import Executable, setup
from cx_Freeze.command.build_exe import build_exe

import PyQt5.QtCore  # noqa: F401  before torch: on Windows it brings the Visual C++ runtime, if none is installed
import keypoints_detector.config as cfg
from version import VERSION

sys.setrecursionlimit(5000)

if not Path("gui/icons").is_dir():  # the icons are kept in the repository as a zip
    with zipfile.ZipFile("gui/icons.zip") as icons:
        icons.extractall("gui")


MANUAL = Path(__file__).resolve().parents[1] / "build/manual"
if not (MANUAL / "index.html").is_file():
    sys.exit(f"No user manual in {MANUAL}: run 'mkdocs build' in the repository first (pip install -r "
             f"docs/requirements.txt)")


def model_files():
    """(source, models/<name>) of the weights and ONNX exports that exist"""
    files = []
    for source in (Path(cfg.YOLO_MODEL_PATH), Path(cfg.YOLO_MODEL_PATH).with_suffix(".onnx")):
        if source.is_file():
            files.append((str(source), f"models/yolo26m_pose{source.suffix}"))
    for path, name in ((cfg.HRNET_MODEL_PATH, "hrnet_best"), (cfg.DINOV2_MODEL_PATH, "dinov2_best")):
        onnx_path = Path(path).with_suffix(".onnx")
        if onnx_path.is_file():
            files.append((str(onnx_path), f"models/{name}.onnx"))

    ocr_dir = Path.home() / ".EasyOCR" / "model"
    for name in ("craft_mlt_25k.pth", "english_g2.pth"):
        if (ocr_dir / name).is_file():
            files.append((str(ocr_dir / name), f"models/easyocr/{name}"))
        else:
            print(f"[Warning] {ocr_dir / name} not found: run the app once to download the OCR models")
    for name in ("yolo26m_pose", "hrnet_best", "dinov2_best"):
        if not any(Path(target).stem == name for _, target in files):
            print(f"[Warning] no {name} model: that approach will not work in the executable")
    return files


class BuildExe(build_exe):
    """Removes what the app does not need to run: the tests and sample data of the packages and the files of
    torch for compiling C++.
    On Windows also puts the Visual C++ runtime next to QtWebEngineProcess.exe (the help window), which is a
    program of its own and does not look for it in the folder of TarMass.exe, where cx_Freeze moves all copies."""

    def run(self):
        super().run()
        lib = Path(self.build_exe) / "lib"
        unused = [p for p in lib.rglob("tests") if p.is_dir()]
        unused += [lib / name for name in ("torch/include", "torch/test", "torch/share", "onnxruntime/datasets",
                                           "matplotlib/mpl-data/sample_data")]
        for path in unused:
            shutil.rmtree(path, ignore_errors=True)
        for path in [*(lib / "torch" / "lib").glob("*.lib"), *(lib / "torch" / "bin").glob("*.exe"),
                     *(lib / "skimage" / "data").glob("*.[!p]*"), *(lib / "skimage" / "data").glob("*.png")]:
            path.unlink()
        if sys.platform == "win32":
            qt_bin = Path(PyQt5.QtCore.__file__).parent / "Qt5" / "bin"
            for pattern in ("vcruntime140*.dll", "msvcp140*.dll"):
                for dll in qt_bin.glob(pattern):
                    shutil.copy2(dll, Path(self.build_exe) / "lib/PyQt5/Qt5/bin")


build_options = {
    "include_msvcr": True,  # Windows: the Visual C++ runtime, for computers without it
    "packages": ["PyQt5.uic", "PyQt5.QtSvg", "PyQt5.QtWebEngineWidgets", "torch", "torchvision", "ultralytics", "onnxruntime",
                 "easyocr", "pandas", "scipy", "matplotlib", "fpdf", "cv2", "yaml", "ujson"],
    # the app modules go to library.zip as compiled code only; as a directory, cx_Freeze would copy all files of
    # src/keypoints_detector, with the datasets and the training runs
    "zip_include_packages": ["gui", "keypoints_detector", "report", "scale_detector"],
    "includes": ["keypoints_detector.hrnet.predict", "keypoints_detector.hrnet.topdown",
                 "keypoints_detector.onnx_utils"],
    "include_files": [("gui/icons", "icons"), ("gui/tabler", "tabler"),
                      ("gui/style.qss", "style.qss"), ("gui/app_window.ui", "app_window.ui"),
                      ("gui/instance_window.ui", "instance_window.ui"),
                      (str(MANUAL), "manual"), ("../LICENSE", "LICENSE"),
                      ("scale_detector/bar_classifier.json", "models/bar_classifier.json")] + model_files(),
    # training, evaluation and export only
    "excludes": ["tkinter", "mmpose", "mmcv", "mmengine", "mmdet", "ray", "tensorboard", "albumentations",
                 "onnx", "onnxslim", "onnxruntime.quantization", "onnxruntime.tools", "onnxruntime.transformers", "pycocotools",
                 "seaborn", "pytest", "IPython", "notebook",
                 # generation of synthetic data and download of photos: development only
                 "synthetic", "keypoints_detector.open_dataset"],
}

exe = Executable(
    "run_gui_app.py",
    base="gui" if sys.platform == "win32" else None,
    target_name="TarMass",
    icon="gui/tarmass.ico",
)

setup(
    name="TarMass",
    version=VERSION,
    description="Tardigrade biomass estimation tool.",
    license="AGPL-3.0",
    options={"build_exe": build_options},
    cmdclass={"build_exe": BuildExe},
    executables=[exe],
)
