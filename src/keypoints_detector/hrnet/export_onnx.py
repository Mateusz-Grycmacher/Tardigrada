"""Export the trained top-down keypoint model (MMPose checkpoint and its config) to ONNX: normalised RGB crops
(N, 3, H, W) -> heatmaps (N, 7, H / 4, W / 4). The crops and the decoding are in topdown.py, so the app runs the
model with onnxruntime without MMPose. The input size and the crop padding are saved in the metadata."""
from argparse import ArgumentParser
from pathlib import Path

import onnx
import torch
from torch import nn

import keypoints_detector.config as cfg


class HeatmapModel(nn.Module):
    def __init__(self, pose_model):
        super().__init__()
        self.pose_model = pose_model

    def forward(self, crops):
        return self.pose_model.head.forward(self.pose_model.extract_feat(crops))


def export(checkpoint=cfg.HRNET_MODEL_PATH, config=None, opset=17):
    from mmpose.apis import init_model
    checkpoint = Path(checkpoint)
    config = Path(config) if config else checkpoint.with_suffix(".py")
    pose_model = init_model(str(config), str(checkpoint), device="cpu").eval()
    input_size = tuple(pose_model.cfg.codec.input_size)
    padding = next(t.get("padding", 1.0) for t in pose_model.cfg.val_pipeline if t["type"] == "GetBBoxCenterScale")
    onnx_path = checkpoint.with_suffix(".onnx")
    dummy = torch.zeros(2, 3, input_size[1], input_size[0])
    torch.onnx.export(HeatmapModel(pose_model).eval(), (dummy,), str(onnx_path), opset_version=opset,
                      input_names=["crops"], output_names=["heatmaps"], do_constant_folding=True,
                      dynamic_axes={"crops": {0: "instances"}, "heatmaps": {0: "instances"}})
    model = onnx.load(str(onnx_path))
    for key, value in {"input_size": list(input_size), "padding": padding}.items():
        model.metadata_props.add(key=key, value=str(value))
    onnx.save(model, str(onnx_path))
    return onnx_path


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", default=cfg.HRNET_MODEL_PATH, help="MMPose checkpoint (.pth)")
    parser.add_argument("-c", "--config", default=None, help="its config (default: the .py next to the checkpoint)")
    args = parser.parse_args()
    path = export(args.model, args.config)
    print(f"{path} ({path.stat().st_size / 2 ** 20:.1f} MB)")
