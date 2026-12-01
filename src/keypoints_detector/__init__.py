import os

# ultralytics installs missing packages at run time (e.g. onnxruntime-gpu next to the pinned onnxruntime when it
# sees a GPU); the dependencies are pinned in requirements*.txt, so it must not
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
