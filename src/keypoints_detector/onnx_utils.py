"""ONNX helpers shared by the YOLO and Keypoint R-CNN exports: graph simplification and onnxruntime CPU
sessions."""
import onnx
import onnxruntime as ort
import onnxslim
import psutil


def simplify(path):
    """Constant folding and removal of redundant nodes, in place."""
    model = onnxslim.slim(onnx.load(str(path)))
    onnx.save(model, str(path))
    return path


def cpu_session(path, threads=None):
    """onnxruntime session on the CPU with all graph optimizations, one thread per physical core."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = threads or psutil.cpu_count(logical=False) or 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
