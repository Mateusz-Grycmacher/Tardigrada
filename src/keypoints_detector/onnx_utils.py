"""ONNX helpers of the YOLO export and of the ONNX models of the app (YOLO, HRNet, DINOv2): graph simplification
and onnxruntime CPU sessions."""
import os

import onnxruntime as ort
import psutil


def simplify(path):
    """Constant folding and removal of redundant nodes, in place."""
    import onnx  # export only (training requirements); the app needs only onnxruntime
    import onnxslim

    model = onnxslim.slim(onnx.load(str(path)))
    onnx.save(model, str(path))
    return path


def cpu_session(path, threads=None):
    """onnxruntime session on the CPU with all graph optimizations, one thread per physical core
    (or ORT_INTRA_OP_NUM_THREADS, which ultralytics uses for its ONNX sessions as well)."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = (threads or int(os.getenv("ORT_INTRA_OP_NUM_THREADS", 0))
                                    or psutil.cpu_count(logical=False) or 1)
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
