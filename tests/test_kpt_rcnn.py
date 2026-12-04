import numpy as np
import pytest
import torch

import keypoints_detector.config as cfg
from keypoints_detector.kpt_rcnn.model import load_checkpoint
from keypoints_detector.kpt_rcnn.utils import assign_prediction2ground_truth, calc_keypoint_ap, calc_oks
from keypoints_detector.morphometry import calc_dimensions
from synthetic_tardigrades import target, tardigrade


def as_torch(t, scores=False):
    out = {"boxes": torch.tensor(t["boxes"], dtype=torch.float32), "labels": torch.tensor(t["labels"]),
           "keypoints": torch.tensor(t["keypoints"], dtype=torch.float32)}
    if scores:
        out["scores"] = torch.ones(len(t["boxes"]))
    return out


def test_calc_dimensions():
    length, width = calc_dimensions(np.array([[0, 0], [3, 4], [6, 8]]), np.array([[0, 0], [0, 5]]), scale_ratio=2)
    assert length == pytest.approx(20) and width == pytest.approx(10)


def test_assign_prediction_to_ground_truth():
    gt = torch.tensor([[0, 0, 10, 10], [100, 100, 110, 110]], dtype=torch.float32)
    pred = gt[[1, 0]]
    assert assign_prediction2ground_truth(pred, gt).tolist() == [1, 0]


def test_oks_and_keypoint_ap_of_perfect_predictions():
    t = target([tardigrade(100, 100), tardigrade(400, 200, 120, 30, 0.7)])
    assert calc_oks([as_torch(t, True)], [as_torch(t)], [(500, 500)]) == pytest.approx(1)
    assert calc_keypoint_ap([as_torch(t, True)], [as_torch(t)]) == pytest.approx((1, 1))


def test_model_anchors_and_outputs():
    from keypoints_detector.kpt_rcnn.model import keypoint_detector
    model = keypoint_detector(pretrained=False).eval()
    generator = model.rpn.anchor_generator
    assert [s[0] for s in generator.sizes] == list(cfg.ANCHOR_SIZES)
    assert generator.num_anchors_per_location() == [len(cfg.ANCHOR_ASPECT_RATIOS)] * len(cfg.ANCHOR_SIZES)
    assert model.roi_heads.box_predictor.cls_score.out_features == cfg.CLASSES_NUMBER
    with torch.no_grad():
        out = model([torch.rand(3, 256, 320)])[0]
    assert set(out) >= {"boxes", "labels", "scores", "keypoints", "keypoints_scores"}
    assert out["keypoints"].shape[1:] == (cfg.KEYPOINTS, 3)


def test_load_checkpoint(tmp_path, caplog):
    state = {"model": {"w": torch.ones(2)}, "epoch": 3, "losses": {"train_loss_total": [0.5, 0.25]}}
    torch.save(state, tmp_path / "new.pth")
    loaded = load_checkpoint(tmp_path / "new.pth")
    assert loaded["epoch"] == 3 and torch.equal(loaded["model"]["w"], torch.ones(2)) and not caplog.records

    state["losses"] = {"train_loss_total": [np.float64(0.5)], "arr": np.zeros(2)}  # checkpoints saved before the fix
    torch.save(state, tmp_path / "old.pth")
    loaded = load_checkpoint(tmp_path / "old.pth")
    assert loaded["epoch"] == 3 and "older checkpoint" in caplog.text


@pytest.mark.parametrize("boxes_number", [0, 1, 7])
def test_onnx_export_decode_matches_torchvision(boxes_number):
    pytest.importorskip("onnx")
    from torchvision.models.detection._utils import BoxCoder
    from keypoints_detector.kpt_rcnn.export_onnx import _decode
    coder = BoxCoder((10.0, 10.0, 5.0, 5.0))
    boxes = torch.rand(boxes_number, 4) * 100
    boxes[:, 2:] += boxes[:, :2] + 1
    for codes in (torch.randn(boxes_number, 16), torch.randn(boxes_number, 4)):  # RoI heads (4 classes) and RPN
        expected = coder.decode(codes, [boxes])
        assert torch.allclose(_decode(coder, codes, [boxes]), expected.reshape(boxes_number, codes.shape[1] // 4, 4))
