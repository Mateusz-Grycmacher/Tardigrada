"""Paths of the installed executable (packaging/tarmass.spec): the ONNX models are in models/ next to it."""
import importlib
import sys
from pathlib import Path

import keypoints_detector.config as cfg


def test_frozen_model_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "TarMass"))
    try:
        frozen = importlib.reload(cfg)
        models = tmp_path / "models"
        assert frozen.FROZEN and frozen.MODELS_DIR == models
        assert frozen.YOLO_MODEL_PATH == frozen.ROI_MODEL_PATH == str(models / "yolo26m_pose.onnx")
        assert frozen.HRNET_MODEL_PATH == str(models / "hrnet_best.onnx")
        assert frozen.DINOV2_MODEL_PATH == str(models / "dinov2_best.onnx")
        (models).mkdir()
        (models / "hrnet_best.onnx").touch()
        # the installed app always runs the ONNX models, also when PyTorch could use a GPU
        monkeypatch.setattr(frozen, "DEVICE", "cuda")
        assert frozen.inference_model_path(frozen.HRNET_MODEL_PATH) == str(models / "hrnet_best.onnx")
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)
    assert not cfg.FROZEN and "src/keypoints_detector" in cfg.YOLO_MODEL_PATH
