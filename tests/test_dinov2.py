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


def test_resume_ignores_the_pretrained_weights_of_the_config(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from keypoints_detector.hrnet import train as hrnet_train
    (tmp_path / "last_checkpoint").write_text(str(tmp_path / "epoch_16.pth"))
    runner = MagicMock()
    monkeypatch.setattr(hrnet_train, "prepare_data", lambda: None)
    monkeypatch.setattr(hrnet_train, "Runner", runner)
    hrnet_train.train("td-hm_hrnet-w32_tardigrade-256x256", work_dir=tmp_path, resume=True, patience=3)
    cfg = runner.from_cfg.call_args.args[0]
    assert cfg.resume and cfg.load_from is None  # the config's AP-10K weights would be resumed instead of the run
    assert any(h["type"] == "LateEarlyStoppingHook" and h["patience"] == 3 and h["begin"] == 0
               for h in cfg.custom_hooks)  # a cosine schedule: from the start


def test_patience_stops_after_validations_without_gain():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from mmengine.hooks import EarlyStoppingHook
    from keypoints_detector.hrnet import train as hrnet_train
    hook = EarlyStoppingHook(monitor="coco/AP", rule="greater", min_delta=hrnet_train.EARLY_STOP_MIN_DELTA,
                             patience=2)
    runner = SimpleNamespace(logger=MagicMock(), train_loop=SimpleNamespace(stop_training=False))
    for ap in (0.60, 0.65, 0.6505, 0.64):  # 0.6505: a gain below min_delta
        assert not runner.train_loop.stop_training
        hook.after_val_epoch(runner, {"coco/AP": ap})
    assert runner.train_loop.stop_training


def test_early_stopping_waits_for_the_last_step_of_the_schedule():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from keypoints_detector.hrnet import train as hrnet_train
    hrnet, _ = hrnet_train.load_config("td-hm_hrnet-w32_tardigrade-256x256")
    assert hrnet_train.early_stopping_start(hrnet) == 0  # cosine
    hrnet.param_scheduler[1] = dict(type="MultiStepLR", begin=0, end=210, milestones=[170, 200], gamma=0.1,
                                    by_epoch=True)  # the MMPose step schedule
    assert hrnet_train.early_stopping_start(hrnet) == 200
    hrnet_train.scale_schedule(hrnet, 100 / 210)
    assert hrnet_train.early_stopping_start(hrnet) == 95
    hook = hrnet_train.LateEarlyStoppingHook(begin=200, monitor="coco/AP", rule="greater", min_delta=0.001, patience=1)
    runner = SimpleNamespace(epoch=100, logger=MagicMock(), train_loop=SimpleNamespace(stop_training=False))
    for ap in (0.65, 0.64, 0.63):  # a stall at the constant learning rate
        hook.after_val_epoch(runner, {"coco/AP": ap})
    assert not runner.train_loop.stop_training
    runner.epoch = 200
    for ap in (0.67, 0.66):
        hook.after_val_epoch(runner, {"coco/AP": ap})
    assert runner.train_loop.stop_training


def test_dpt_model_gives_seven_heatmaps_of_128():
    cfg, model = build("td-hm_dinov2-s14reg-dpt_tardigrade-448x448")
    assert model.backbone.registers == 4 and model.backbone.out_indices == [2, 5, 8, 11]
    model.eval()
    with torch.no_grad():
        feats = model.extract_feat(torch.zeros(1, 3, 448, 448))
        heatmaps = model.head.forward(feats)
    assert [tuple(f.shape) for f in feats] == [(1, 96, 128, 128)]
    assert tuple(heatmaps.shape) == (1, 7, 128, 128)


def test_dpt_frozen_stage_trains_the_neck_and_the_head():
    _, model = build("td-hm_dinov2-s14reg-dpt-frozen_tardigrade-448x448")
    trained = {name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad}
    assert trained == {"neck", "head"}


def test_dpt_layer_decay_puts_the_neck_with_the_head():
    from mmengine.optim import build_optim_wrapper
    cfg, model = build("td-hm_dinov2-s14reg-dpt_tardigrade-448x448")
    wrapper = {k: v for k, v in cfg.optim_wrapper.items() if k != "dtype"}  # AMP (and its dtype) needs a GPU
    groups = build_optim_wrapper(model, dict(wrapper, type="OptimWrapper")).optimizer.param_groups
    lr = {g["group_name"]: g["lr"] for g in groups}
    neck = {id(p) for p in model.neck.parameters()}
    assert all(g["group_name"].startswith("layer_13_") for g in groups if any(id(p) in neck for p in g["params"]))
    assert lr["layer_13_decay"] == pytest.approx(2.5e-4) and lr["layer_0_decay"] < 2.5e-4 * 0.65 ** 12 * 1.01


def test_heter_only_keeps_the_heterotardigrada(tmp_path):
    import json
    import keypoints_detector.config as cfg
    from keypoints_detector.hrnet.train import heter_only
    heter, eutar = cfg.ANNOTATION_CLASSES.index("heter_ech"), cfg.ANNOTATION_CLASSES.index("eutar_bla")
    (tmp_path / "mmpose").mkdir()
    path = tmp_path / "mmpose" / "train.json"
    path.write_text(json.dumps({"images": [{"id": 1}, {"id": 2}], "categories": [],
                                "annotations": [{"id": 1, "image_id": 1, "tardigrade_class": heter},
                                                {"id": 2, "image_id": 2, "tardigrade_class": eutar}]}))
    out = json.loads(heter_only(path).read_text())
    assert [a["id"] for a in out["annotations"]] == [1] and [i["id"] for i in out["images"]] == [1]


def test_nan_loss_stops_the_run():
    from types import SimpleNamespace
    from keypoints_detector.hrnet.train import NanLossHook
    runner, hook = SimpleNamespace(epoch=0), NanLossHook(patience=3)
    for i, loss in enumerate([0.5, float("nan"), float("nan"), 0.4, float("nan"), float("nan")]):
        hook.after_train_iter(runner, i, outputs={"loss": torch.tensor(loss)})  # never 3 in a row
    with pytest.raises(RuntimeError):
        hook.after_train_iter(runner, 6, outputs={"loss": torch.tensor(float("inf"))})


@pytest.mark.parametrize("config_name", ["td-hm_hrnet-w32_tardigrade-256x256",
                                         "td-hm_dinov2-s14reg-dpt_tardigrade-448x448"])
def test_training_logs_to_tensorboard(config_name):
    from mmengine.config import Config
    cfg = Config.fromfile(str(CONFIGS / f"{config_name}.py"))
    backends = [backend["type"] for backend in cfg.visualizer.vis_backends]
    assert backends == ["LocalVisBackend", "TensorboardVisBackend"]
    assert cfg.visualizer.type == "PoseLocalVisualizer"


def test_tensorboard_writes_logs(tmp_path):
    # Ultralytics switches its TensorBoard callbacks off under pytest, so only the writer they use is checked here
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(tmp_path))
    writer.add_scalar("loss", 1.0, 0)
    writer.close()
    assert list(tmp_path.glob("events.out.tfevents.*"))
