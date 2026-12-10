"""DPT neck (Ranftl et al. 2021, "Vision Transformers for Dense Prediction"): the patch features of several ViT blocks
(the backbone's out_indices) -> one finer map for the heatmap head, so the keypoints use also the detail of the lower
blocks (edges of the body for the width points), not only the semantics of the last one.

- reassemble: each map (N, C, g, g) is projected (1x1) and resampled to its own scale (scales, from the lowest block:
  e.g. 2, 1, 1/2, 1/4 of the 32 x 32 grid -> 64, 32, 16, 8), then a 3x3 conv to `channels`;
- fusion from the coarsest: residual conv units, the finer map added, upsampled x2 (8 -> 16 -> 32 -> 64 -> 128);
- out: a tuple with one map (N, channels, 4 g, 4 g), 128 x 128 for a 448 crop, the size of the heatmaps.
Batch norm in the residual units and after the reassembly (DPT's use_bn): without it the activations grew until the
loss became NaN in the first epoch (AMP, fp16).
"""
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmpose.registry import MODELS
from torch import nn


class ResidualConvUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        return x + self.bn2(self.conv2(F.relu(self.bn1(self.conv1(F.relu(x))))))


class FusionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.skip_unit, self.unit = ResidualConvUnit(channels), ResidualConvUnit(channels)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, x, skip=None):
        if skip is not None:
            x = x + self.skip_unit(skip)
        x = F.interpolate(self.unit(x), scale_factor=2, mode="bilinear", align_corners=True)
        return self.project(x)


def resample(channels, scale):
    """x scale: 4 / 2 by transposed convolutions, 1 as is, 1/2 / 1/4 by strided 3x3 convolutions."""
    if scale >= 1:
        steps = {1: [], 2: [nn.ConvTranspose2d(channels, channels, 2, stride=2)],
                 4: [nn.ConvTranspose2d(channels, channels, 4, stride=4)]}[scale]
    else:
        steps = [nn.Conv2d(channels, channels, 3, stride=2, padding=1) for _ in range({0.5: 1, 0.25: 2}[scale])]
    return nn.Sequential(*steps)


@MODELS.register_module()
class DPTNeck(BaseModule):
    """in_channels: the ViT width; reassemble_channels / scales: per input map, from the lowest block; channels: the
    width of the fusion and of the output map."""

    def __init__(self, in_channels=384, reassemble_channels=(48, 96, 192, 384), scales=(2, 1, 0.5, 0.25),
                 channels=96, init_cfg=None):
        super().__init__(init_cfg)
        if len(reassemble_channels) != len(scales):
            raise ValueError("one reassemble width per scale")
        self.reassemble = nn.ModuleList(
            nn.Sequential(nn.Conv2d(in_channels, width, 1), resample(width, scale),
                          nn.Conv2d(width, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
            for width, scale in zip(reassemble_channels, scales))
        self.fusion = nn.ModuleList(FusionBlock(channels) for _ in scales)

    def forward(self, feats):
        if len(feats) != len(self.reassemble):
            raise ValueError(f"{len(feats)} feature maps, the neck takes {len(self.reassemble)} (backbone out_indices)")
        maps = [layer(f) for layer, f in zip(self.reassemble, feats)]
        x = self.fusion[-1](maps[-1])
        for fusion, skip in zip(reversed(self.fusion[:-1]), reversed(maps[:-1])):
            x = fusion(x, skip)
        return (x,)


from mmpose.models.heads import HeatmapHead  # noqa: E402


@MODELS.register_module()
class Float32HeatmapHead(HeatmapHead):
    """HeatmapHead with float32 heatmaps out of a bfloat16 autocast: MMPose turns them to numpy (accuracy, decoding),
    which has no bfloat16."""

    def forward(self, feats):
        return super().forward(feats).float()
