"""Export the Keypoint R-CNN checkpoint to ONNX (FP32) for CPU inference with onnxruntime.
The graph takes one RGB image (3, H, W) in [0, 1] of any size and contains the resizing, the normalisation and
the postprocessing. KeypointDetector(model_path="....onnx") runs it with onnxruntime.

The score and NMS thresholds are fixed in the graph and saved in its metadata. The box score threshold matters for
the speed: the keypoint head runs on every box above it, so the app export uses cfg.BOX_SCORE_THRESH, and
KeypointDetector can only raise it. test.py needs 0.05 (the whole precision-recall curve), so an export for the
evaluation is made with --box_score_thresh 0.05 and a suffix."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path

import cv2
import onnx
import torch
import torchvision.transforms.functional as func
from torch import nn
from torchvision.models.detection._utils import BoxCoder

import keypoints_detector.config as cfg
from keypoints_detector.kpt_rcnn.model import KeypointDetector, OUTPUT_NAMES


def example_tile(size):
    """A tile of a training photo with tardigrades. torch.onnx.export traces the model: on an image without
    detections the branches for the boxes are skipped (torchvision BoxCoder.decode reshapes the boxes only when there
    are some), and the graph then fails on a real photo."""
    names = (Path(cfg.SPLITS_DIR) / "train.txt").read_text().splitlines()
    img = cv2.imread(str(Path(cfg.IMAGES_PATH) / names[0])) if names else None
    if img is None:
        raise FileNotFoundError(f"the export needs a training photo ({cfg.IMAGES_PATH})")
    img = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2RGB)
    return func.to_tensor(img)


def _decode(self, rel_codes, boxes):
    """BoxCoder.decode without the Python branch on the number of boxes and without reshape(-1): torch.onnx.export
    traces only one branch, and reshape(0, -1) is undefined, so the graph has to work for 0 boxes (a tile without
    tardigrades) and for many. The same result as torchvision."""
    concat_boxes = torch.cat(boxes, dim=0)
    codes = rel_codes.shape[-1]
    pred_boxes = self.decode_single(rel_codes.reshape(concat_boxes.shape[0], codes), concat_boxes)
    return pred_boxes.reshape(concat_boxes.shape[0], codes // 4, 4)


@contextmanager
def onnx_friendly_decode():
    original = BoxCoder.decode
    BoxCoder.decode = _decode
    try:
        yield
    finally:
        BoxCoder.decode = original


class SingleImage(nn.Module):
    """KeypointRCNN with a tensor input and a tuple output, as torch.onnx.export expects."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        out = self.model([image])[0]
        return tuple(out[key] for key in OUTPUT_NAMES)


def export(model_path=cfg.RCNN_MODEL_PATH, box_score_thresh=cfg.BOX_SCORE_THRESH, suffix="", opset=17,
           size=800):
    detector = KeypointDetector(model_path=model_path, device="cpu", tiling=False, box_score_thresh=box_score_thresh)
    onnx_path = Path(model_path).with_name(Path(model_path).stem + suffix + ".onnx")
    dummy = example_tile(size)  # the size of a tile
    with torch.no_grad():
        assert len(detector.model([dummy])[0]["boxes"]) > 0, "no detections on the example image"
    with onnx_friendly_decode():
        torch.onnx.export(SingleImage(detector.model).eval(), (dummy,), str(onnx_path), opset_version=opset,
                          input_names=["image"], output_names=list(OUTPUT_NAMES), do_constant_folding=True,
                          dynamic_axes={"image": {1: "height", 2: "width"},
                                        **{k: {0: "detections"} for k in OUTPUT_NAMES}})

    model = onnx.load(str(onnx_path))
    metadata = {"box_score_thresh": box_score_thresh, "rpn_score_thresh": detector.rpn_score_thresh,
                "box_nms_thresh": detector.box_nms_thresh, "min_size": cfg.MIN_SIZE, "max_size": cfg.MAX_SIZE,
                "class_names": ",".join(detector.class_names)}
    for key, value in metadata.items():
        model.metadata_props.add(key=key, value=str(value))
    onnx.save(model, str(onnx_path))

    # no onnxslim: it takes minutes on the RPN / RoI loops and torch.onnx.export already folds the constants
    return onnx_path


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", default=cfg.RCNN_MODEL_PATH, help="Keypoint R-CNN .pth checkpoint")
    parser.add_argument("-t", "--box_score_thresh", type=float, default=cfg.BOX_SCORE_THRESH)
    parser.add_argument("-s", "--suffix", default="", help="added to the file name, e.g. _eval")
    args = parser.parse_args()
    path = export(args.model, args.box_score_thresh, args.suffix)
    print(f"{path} ({path.stat().st_size / 2 ** 20:.1f} MB)")
