"""DINOv2 ViT backbone for the top-down keypoint model (MMPose): the tardigrade crop -> a map of patch features.

A plain ViT written out here (no timm or torch.hub code at run time), with the layout of the official DINOv2
models (https://github.com/facebookresearch/dinov2, Apache 2.0), so their weights load directly:

- patch 14, LayerScale, LayerNorm eps 1e-6, MLP with GELU (ViT-S/B/L; the giant one with SwiGLU is not supported),
  optional register tokens (the *_reg4 weights);
- the position embeddings (37x37 patches, 518 px, in the weights) are interpolated once, at loading, to the fixed
  input size of the model (img_size // 14), so the ONNX export has a fixed shape;
- the blocks are named "layers" (not "blocks" as in the weights) for MMPose's LayerDecayOptimWrapperConstructor
  (layer-wise learning rate decay: backbone.cls_token / pos_embed / patch_embed -> layer 0, backbone.layers.i ->
  i + 1, the rest, final norm and head, the highest).

forward: (N, 3, H, W) with H, W = img_size -> a tuple of (N, C, H / 14, W / 14), the patch tokens of the blocks of
out_indices after the final norm (as DINOv2's get_intermediate_layers(norm=True)); the class and register tokens are
dropped.
"""
import math

import torch
import torch.nn.functional as F
from mmpose.models.backbones.base_backbone import BaseBackbone
from mmpose.registry import MODELS
from torch import nn

WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vit{arch}14/dinov2_vit{arch}14{reg}_pretrain.pth"
ARCHS = {"s": dict(embed_dim=384, depth=12, num_heads=6), "b": dict(embed_dim=768, depth=12, num_heads=12),
         "l": dict(embed_dim=1024, depth=24, num_heads=16)}
PATCH = 14
PRETRAINED_GRID = 37  # 518 / 14


class DropPath(nn.Module):
    """Stochastic depth: drops the residual branch of a whole sample with probability p (training only)."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(1 - self.p)
        return x * keep / (1 - self.p)


class LayerScale(nn.Module):
    def __init__(self, dim, init=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        n, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(n, tokens, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])  # memory-efficient kernels on a GPU
        return self.proj(x.transpose(1, 2).reshape(n, tokens, dim))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads, drop_path=0.0):
        super().__init__()
        self.norm1, self.attn, self.ls1 = nn.LayerNorm(dim, eps=1e-6), Attention(dim, num_heads), LayerScale(dim)
        self.norm2, self.mlp, self.ls2 = nn.LayerNorm(dim, eps=1e-6), Mlp(dim, 4 * dim), LayerScale(dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.ls1(self.attn(self.norm1(x))))
        return x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # (N, patches, dim)


def resize_pos_embed(pos_embed, grid):
    """(1, 1 + g * g, C) position embeddings of a g x g grid -> of a grid x grid grid (bicubic, the class token kept)."""
    cls, patches = pos_embed[:, :1], pos_embed[:, 1:]
    old = int(math.sqrt(patches.shape[1]))
    if old == grid:
        return pos_embed
    patches = patches.reshape(1, old, old, -1).permute(0, 3, 1, 2).float()
    patches = F.interpolate(patches, size=(grid, grid), mode="bicubic", align_corners=False)
    return torch.cat([cls, patches.permute(0, 2, 3, 1).reshape(1, grid * grid, -1).to(pos_embed.dtype)], dim=1)


def convert_official(state_dict, grid):
    """State dict of the official DINOv2 weights -> of DINOv2 below: blocks -> layers, the position embeddings
    resized to the grid, the mask token (only for DINOv2's own training) dropped."""
    out = {}
    for key, value in state_dict.items():
        if key == "mask_token":
            continue
        key = key.replace("blocks.", "layers.", 1) if key.startswith("blocks.") else key
        out[key] = resize_pos_embed(value, grid) if key == "pos_embed" else value
    return out


@MODELS.register_module()
class DINOv2(BaseBackbone):
    """arch: "s", "b" or "l" (ViT-S/14, B/14, L/14); img_size: the crop size (a multiple of 14); registers: 0 or 4
    (the *_reg4 weights); pretrained: True for the official weights of arch and registers, a path / URL, or None
    (random, for tests); frozen_stages: -1 trains everything, 0 freezes the patch embedding and the tokens, k > 0
    also the first k blocks (depth: the whole backbone with its final norm)."""

    def __init__(self, arch="s", img_size=448, registers=0, out_indices=(-1,), drop_path_rate=0.1, pretrained=True,
                 frozen_stages=-1, init_cfg=None):
        super().__init__(init_cfg)
        if img_size % PATCH:
            raise ValueError(f"img_size {img_size} is not a multiple of the patch size {PATCH}")
        spec = ARCHS[arch]
        dim, depth = spec["embed_dim"], spec["depth"]
        self.arch, self.registers, self.grid, self.embed_dim = arch, registers, img_size // PATCH, dim
        self.out_indices = [i % depth for i in out_indices]
        self.pretrained, self.frozen_stages = pretrained, frozen_stages
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid ** 2, dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, registers, dim)) if registers else None
        rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.layers = nn.ModuleList(Block(dim, spec["num_heads"], rate) for rate in rates)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        self._freeze()

    def weights_url(self):
        return WEIGHTS_URL.format(arch=self.arch, reg=f"_reg{self.registers}" if self.registers else "")

    def init_weights(self):
        """The DINOv2 weights (downloaded once to the torch hub cache); called by the MMPose runner before training,
        not when a trained checkpoint is loaded (predict.py, export_onnx.py)."""
        super().init_weights()
        if not self.pretrained:
            return
        source = self.weights_url() if self.pretrained is True else str(self.pretrained)
        if source.startswith("http"):
            state_dict = torch.hub.load_state_dict_from_url(source, map_location="cpu")
        else:
            state_dict = torch.load(source, map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(convert_official(state_dict, self.grid), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"DINOv2 weights {source}: missing {missing}, unexpected {unexpected}")

    def _freeze(self):
        if self.frozen_stages < 0:
            return
        frozen = [self.patch_embed, *self.layers[:self.frozen_stages]]
        if self.frozen_stages >= len(self.layers):
            frozen.append(self.norm)
        for module in frozen:
            for param in module.parameters():
                param.requires_grad = False
        for param in (self.cls_token, self.pos_embed, self.register_tokens):
            if param is not None:
                param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        return self  # BaseBackbone.train returns None, so model.eval() would too

    def forward(self, x):
        n, _, h, w = x.shape
        if (h, w) != (self.grid * PATCH,) * 2:
            raise ValueError(f"input {h}x{w}, the model is built for {self.grid * PATCH}x{self.grid * PATCH}")
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(n, -1, -1), x], dim=1) + self.pos_embed
        extra = 1
        if self.register_tokens is not None:  # after the class token, without position embeddings
            x = torch.cat([x[:, :1], self.register_tokens.expand(n, -1, -1), x[:, 1:]], dim=1)
            extra += self.registers
        outs = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.out_indices:
                patches = self.norm(x)[:, extra:]
                outs.append(patches.transpose(1, 2).reshape(n, self.embed_dim, self.grid, self.grid))
        return tuple(outs)
