# PyInstaller spec of TarMass (onedir): a ready-to-use app with the ONNX exports of the models, run on the CPU.
# Training, evaluation, data generation and the PyTorch / MMPose checkpoints are not part of it.
# Run from the repository root, after `mkdocs build` and with the models in place (tarmass_weights.zip unzipped):
#   pyinstaller packaging/tarmass.spec --noconfirm --workpath build/pyinstaller --distpath dist
# Output: dist/TarMass/ with TarMass.exe (the app) and tarmass-cli.exe (--version, selftest).
import shutil
import sys
import zipfile
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH).parent  # noqa: F821 - defined by PyInstaller
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import keypoints_detector.config as cfg  # noqa: E402  the paths of the models in the repository

WINDOWS = sys.platform == "win32"

if not (SRC / "gui/icons").is_dir():  # the icons are kept in the repository as a zip
    with zipfile.ZipFile(SRC / "gui/icons.zip") as icons:
        icons.extractall(SRC / "gui")
MANUAL = ROOT / "build/manual"
if not (MANUAL / "index.html").is_file():
    sys.exit(f"No user manual in {MANUAL}: run 'mkdocs build' in the repository first")

# the ONNX models only; the app finds them in models/ next to the executable (config.py)
MODELS = {"yolo26m_pose.onnx": Path(cfg.YOLO_MODEL_PATH).with_suffix(".onnx"),
          "hrnet_best.onnx": Path(cfg.HRNET_MODEL_PATH).with_suffix(".onnx"),
          "dinov2_best.onnx": Path(cfg.DINOV2_MODEL_PATH).with_suffix(".onnx")}
OCR_DIR = Path.home() / ".EasyOCR" / "model"  # the models of the scale reading, downloaded by EasyOCR once
OCR = [OCR_DIR / "craft_mlt_25k.pth", OCR_DIR / "english_g2.pth"]
missing = [str(p) for p in [*MODELS.values(), *OCR] if not p.is_file()]
if missing:
    sys.exit("Missing models: " + ", ".join(missing))


def to_dir(source, target):
    """(file, folder of the file in the app), the layout the app expects next to TarMass.exe"""
    return str(source), target


# PyInstaller keeps the names of the files: the models are copied under the names the app looks for first
STAGED = ROOT / "build/pyinstaller/models"
STAGED.mkdir(parents=True, exist_ok=True)
for name, source in MODELS.items():
    shutil.copy2(source, STAGED / name)

datas = [
    *(to_dir(STAGED / name, "models") for name in MODELS),
    *(to_dir(source, "models/easyocr") for source in OCR),
    to_dir(SRC / "scale_detector/bar_classifier.json", "models"),
    (str(SRC / "gui/icons"), "icons"), (str(SRC / "gui/tabler"), "tabler"),
    to_dir(SRC / "gui/style.qss", "."), to_dir(SRC / "gui/app_window.ui", "."),
    to_dir(SRC / "gui/instance_window.ui", "."),
    (str(MANUAL), "manual"), to_dir(ROOT / "LICENSE", "."),
    *collect_data_files("ultralytics", includes=["**/*.yaml"]),
    *collect_data_files("easyocr", includes=["character/*", "dict/*", "config/*"]),
    *collect_data_files("fpdf"),
]

EXCLUDES = [
    # training, evaluation, export and data generation
    "mmpose", "mmcv", "mmengine", "mmdet", "ray", "tensorboard", "albumentations", "torchmetrics",
    "onnx", "onnxslim", "onnxruntime.quantization", "onnxruntime.tools", "onnxruntime.transformers",
    "pycocotools", "synthetic", "keypoints_detector.open_dataset", "keypoints_detector.kpt_rcnn",
    "keypoints_detector.dinov2", "keypoints_detector.hrnet.train", "keypoints_detector.yolo.train",
    "keypoints_detector.evaluate_sets", "keypoints_detector.benchmark", "keypoints_detector.plot_tradeoff",
    "scale_detector.train_classifier", "scale_detector.collect_candidates", "scale_detector.scan_images",
    "scale_detector.eval_synthetic",
    # development only
    # (torch._dynamo and torch._inductor are imported by torch itself and must stay)
    "tkinter", "pytest", "IPython", "notebook", "jupyter_client", "polars", "torch.utils.tensorboard", "triton",
]

a = Analysis(
    [str(ROOT / "packaging/tarmass_entry.py")],
    pathex=[str(SRC)],
    datas=datas,
    hiddenimports=["run_gui_app", "selftest", "keypoints_detector.hrnet.predict", "keypoints_detector.hrnet.topdown",
                   "keypoints_detector.onnx_utils", "PyQt5.QtWebEngineWidgets", "PyQt5.QtSvg", "PyQt5.uic"],
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)
icon = str(SRC / "gui/tarmass.ico")
# contents_directory=".": everything next to the executables, where the app looks for models/, manual/, icons/
common = dict(exclude_binaries=True, icon=icon, contents_directory=".", upx=False)
if WINDOWS:
    gui = EXE(pyz, a.scripts, [], name="TarMass", console=False, **common)
    cli = EXE(pyz, a.scripts, [], name="tarmass-cli", console=True, **common)
    coll = COLLECT(gui, cli, a.binaries, a.datas, name="TarMass", upx=False)
else:
    exe = EXE(pyz, a.scripts, [], name="tarmass", console=True, **common)
    coll = COLLECT(exe, a.binaries, a.datas, name="TarMass", upx=False)
