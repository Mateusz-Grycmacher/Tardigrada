"""Export the Keypoint R-CNN checkpoint to ONNX (FP32) for CPU inference with onnxruntime.
The graph takes one RGB image (3, H, W) in [0, 1] of any size and contains the resizing, the normalisation and
the postprocessing. KeypointDetector(model_path="....onnx") runs it with onnxruntime.

The score and NMS thresholds are fixed in the graph and saved in its metadata. The box score threshold matters for
the speed: the keypoint head runs on every box above it, so the app export uses cfg.BOX_SCORE_THRESH, and
KeypointDetector can only raise it. test.py needs 0.05 (the whole precision-recall curve), so an export for the
evaluation is made with --box_score_thresh 0.05 and a suffix."""
from argparse import ArgumentParser
from pathlib import Path

import onnx
import torch
from torch import nn

import keypoints_detector.config as cfg
from keypoints_detector.kpt_rcnn.model import KeypointDetector, OUTPUT_NAMES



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
    dummy = torch.rand(3, size, size)  # the size of a tile
    torch.onnx.export(SingleImage(detector.model).eval(), (dummy,), str(onnx_path), opset_version=opset,
                      input_names=["image"], output_names=list(OUTPUT_NAMES), do_constant_folding=True,
                      dynamic_axes={"image": {1: "height", 2: "width"}, **{k: {0: "detections"} for k in OUTPUT_NAMES}})

    model = onnx.load(str(onnx_path))
    metadata = {"box_score_thresh": box_score_thresh, "rpn_score_thresh": detector.rpn_score_thresh,
                "box_nms_thresh": detector.box_nms_thresh, "min_size": cfg.MIN_SIZE, "max_size": cfg.MAX_SIZE}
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
