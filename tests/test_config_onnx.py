import numpy as np
import pytest

onnx = pytest.importorskip("onnx")  # training requirements (export)
from onnx import TensorProto, helper  # noqa: E402

import keypoints_detector.config as cfg
from keypoints_detector.onnx_utils import cpu_session


def test_inference_model_path(tmp_path, monkeypatch):
    weights = tmp_path / "best.pt"
    weights.touch()
    monkeypatch.setattr(cfg, "DEVICE", "cpu")
    monkeypatch.setattr(cfg, "USE_ONNX", True)
    assert cfg.inference_model_path(weights) == str(weights)  # no export yet
    (tmp_path / "best.onnx").touch()
    assert cfg.inference_model_path(weights) == str(tmp_path / "best.onnx")
    monkeypatch.setattr(cfg, "DEVICE", "cuda")
    assert cfg.inference_model_path(weights) == str(weights)  # a GPU: PyTorch
    monkeypatch.setattr(cfg, "DEVICE", "cpu")
    monkeypatch.setattr(cfg, "USE_ONNX", False)
    assert cfg.inference_model_path(weights) == str(weights)


@pytest.fixture
def identity_model(tmp_path):
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])])
    path = tmp_path / "identity.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))
    return path


def test_cpu_session_threads(identity_model, monkeypatch):
    session = cpu_session(identity_model, threads=3)
    assert session.get_session_options().intra_op_num_threads == 3
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert session.run(None, {"x": np.array([1, 2], dtype=np.float32)})[0].tolist() == [1, 2]
    monkeypatch.setenv("ORT_INTRA_OP_NUM_THREADS", "2")
    assert cpu_session(identity_model).get_session_options().intra_op_num_threads == 2
