"""The DINOv2 keypoint model (keypoints_detector/dinov2): shapes, the official weight layout, freezing, the configs."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mmpose")

from keypoints_detector.dinov2.backbone import DINOv2, convert_official  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "src/keypoints_detector/hrnet/configs"


@pytest.mark.parametrize("registers", [0, 4])
def test_patch_feature_map(registers):
    model = DINOv2(img_size=112, registers=registers, pretrained=None, out_indices=(5, -1)).eval()
    with torch.no_grad():
        outs = model(torch.zeros(2, 3, 112, 112))
    assert [tuple(o.shape) for o in outs] == [(2, 384, 8, 8)] * 2
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 126, 126))


def test_official_weights_load_with_resized_position_embeddings():
    # a state dict in the layout of the official weights: "blocks", a 37 x 37 grid, a mask token
    official = DINOv2(img_size=518, pretrained=None).state_dict()
    official = {k.replace("layers.", "blocks.", 1) if k.startswith("layers.") else k: v for k, v in official.items()}
    official["mask_token"] = torch.zeros(1, 384)
    model = DINOv2(img_size=448, pretrained=None)
    missing, unexpected = model.load_state_dict(convert_official(official, model.grid), strict=False)
    assert not missing and not unexpected
    assert model.pos_embed.shape == (1, 1 + 32 * 32, 384)
    assert torch.equal(model.layers[3].attn.qkv.weight, official["blocks.3.attn.qkv.weight"])


def test_frozen_backbone():
    frozen = DINOv2(img_size=112, pretrained=None, frozen_stages=12)
    assert not any(p.requires_grad for p in frozen.parameters())
    partly = DINOv2(img_size=112, pretrained=None, frozen_stages=6)
    assert not any(p.requires_grad for p in partly.layers[5].parameters())
    assert all(p.requires_grad for p in partly.layers[6].parameters()) and partly.norm.weight.requires_grad


def build(config_name):
    from mmengine.config import Config
    from mmpose.registry import MODELS
    from mmpose.utils import register_all_modules
    register_all_modules()
    cfg = Config.fromfile(str(CONFIGS / f"{config_name}.py"))
    cfg.model.backbone.pretrained = None  # no download in the tests
    return cfg, MODELS.build(cfg.model)


def test_model_gives_seven_heatmaps_of_128():
    cfg, model = build("td-hm_dinov2-s14_tardigrade-448x448")
    assert cfg.codec.input_size == (448, 448) and cfg.train_pipeline[4].input_size == (448, 448)
    assert cfg.train_dataloader.dataset.pipeline[4].input_size == (448, 448)
    model.eval()
    with torch.no_grad():
        heatmaps = model.head.forward(model.extract_feat(torch.zeros(1, 3, 448, 448)))
    assert tuple(heatmaps.shape) == (1, 7, 128, 128)


def test_targets_match_the_head():
    from mmpose.registry import KEYPOINT_CODECS
    cfg, _ = build("td-hm_dinov2-s14-frozen_tardigrade-448x448")
    codec = KEYPOINT_CODECS.build(cfg.codec)
    keypoints = np.array([[[50.0 + 40 * i, 224] for i in range(7)]])
    encoded = codec.encode(keypoints, np.ones((1, 7)))
    assert encoded["heatmaps"].shape == (7, 128, 128)


def test_layer_decay_gives_the_lowest_blocks_the_smallest_lr():
    from mmengine.optim import build_optim_wrapper
    cfg, model = build("td-hm_dinov2-s14_tardigrade-448x448")
    optim_wrapper = dict(cfg.optim_wrapper, type="OptimWrapper")  # AMP needs a GPU
    groups = build_optim_wrapper(model, optim_wrapper).optimizer.param_groups
    lr = {g["group_name"]: g["lr"] for g in groups}
    assert lr["layer_0_decay"] < lr["layer_1_decay"] < lr["layer_12_decay"] < lr["layer_13_decay"]
    assert lr["layer_13_decay"] == pytest.approx(5e-4)


def test_frozen_stage_trains_only_the_head():
    _, model = build("td-hm_dinov2-s14-frozen_tardigrade-448x448")
    trained = {name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad}
    assert trained == {"head"}


def test_shorter_run_scales_the_schedule():
    from keypoints_detector.hrnet.train import scale_schedule
    cfg, _ = build("td-hm_dinov2-s14_tardigrade-448x448")
    scale_schedule(cfg, 100 / cfg.train_cfg.max_epochs)
    warmup, cosine = cfg.param_scheduler
    assert warmup.end == 500 and cosine.end == 100 and cosine.T_max == 100


def test_stop_file_ends_the_run_after_the_epoch(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from keypoints_detector.hrnet import train as hrnet_train
    hrnet_train.request_stop("td-hm_dinov2-s14_tardigrade-448x448", work_dir=tmp_path)
    assert (tmp_path / hrnet_train.STOP_FILE).is_file()
    runner = SimpleNamespace(work_dir=str(tmp_path), epoch=7, logger=MagicMock(),
                             train_loop=SimpleNamespace(stop_training=False))
    hrnet_train.StopFileHook().after_train_epoch(runner)
    assert runner.train_loop.stop_training and not (tmp_path / hrnet_train.STOP_FILE).exists()
    hrnet_train.StopFileHook().after_train_epoch(runner := SimpleNamespace(
        work_dir=str(tmp_path), epoch=8, logger=MagicMock(), train_loop=SimpleNamespace(stop_training=False)))
    assert not runner.train_loop.stop_training
