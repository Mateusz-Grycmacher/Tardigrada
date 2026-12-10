"""Train a top-down keypoint model (MMPose) on the tardigrade boxes of the training split.

    python train.py -c td-hm_hrnet-w32_tardigrade-256x256    # checkpoints and logs in hrnet/work_dirs/<config>

The best checkpoint is copied to hrnet_best.pth with its config hrnet_best.py in the work dir.

A long run can be split into sessions: a checkpoint is saved after every epoch, so
    python train.py <the same options> --stop      # (another terminal) ends the run after the current epoch
    python train.py <the same options> --resume    # goes on from the last epoch: weights, optimizer, schedule
Ctrl+C also works, but loses the epoch in progress.

--patience N ends the run when the val AP has not improved for N validations in a row (early stopping; the best
checkpoint is kept anyway). With a step schedule (HRNet) it starts after the last fall of the learning rate.
After --resume the count starts again.
"""
import json
import math
import shutil
from argparse import ArgumentParser
from pathlib import Path

from mmengine.config import Config
from mmengine.hooks import EarlyStoppingHook, Hook
from mmengine.registry import HOOKS
from mmengine.runner import Runner

import keypoints_detector.config as kcfg

from keypoints_detector.hrnet.prepare_data import prepare_data
from keypoints_detector.open_dataset import training as web
from synthetic.training import mmpose_annotations

HRNET_DIR = Path(__file__).resolve().parent
STOP_FILE = "STOP"  # in the work dir: end the run after the current epoch
EARLY_STOP_MIN_DELTA = 0.001  # a smaller gain of the val AP does not count as an improvement


@HOOKS.register_module()
class StopFileHook(Hook):
    """Ends training after an epoch when the work dir has a STOP file (train.py --stop), after the checkpoint of that
    epoch is saved (the lowest priority, after CheckpointHook); the file is removed, so --resume goes on."""
    priority = "LOWEST"

    def after_train_epoch(self, runner):
        stop = Path(runner.work_dir) / STOP_FILE
        if stop.is_file():
            stop.unlink()
            runner.logger.info(f"{STOP_FILE} file found: training stopped after epoch {runner.epoch + 1}; "
                               f"continue with train.py <the same options> --resume")
            runner.train_loop.stop_training = True


@HOOKS.register_module()
class LateEarlyStoppingHook(EarlyStoppingHook):
    """EarlyStoppingHook that only counts the validations from epoch `begin` on: with a step schedule (HRNet: the
    learning rate falls 10x at epochs 170 and 200) the val AP stalls at the constant rate and rises again after the
    fall, so stopping on the stall would lose that rise."""

    def __init__(self, begin=0, **kwargs):
        super().__init__(**kwargs)
        self.begin = begin

    def after_val_epoch(self, runner, metrics):
        if runner.epoch >= self.begin:  # runner.epoch: the epochs done
            super().after_val_epoch(runner, metrics)


def early_stopping_start(cfg):
    """The epoch after the last fall of a step schedule (MultiStepLR), 0 for a smooth one (cosine)."""
    steps = [max(s["milestones"]) for s in cfg.param_scheduler
             if s.get("type") == "MultiStepLR" and s.get("by_epoch", True)]
    return max(steps, default=0)


def load_config(config):
    path = Path(config) if str(config).endswith(".py") else HRNET_DIR / "configs" / f"{config}.py"
    return Config.fromfile(str(path)), path.stem


@HOOKS.register_module()
class NanLossHook(Hook):
    """Ends training with an error when the loss is not finite (NaN, inf) in `patience` iterations in a row: the
    weights are lost, going on wastes hours (a single one may be an fp16 overflow that AMP skips). The last saved epoch
    can still be resumed after a fix (e.g. a lower learning rate)."""

    def __init__(self, patience=20):
        self.patience, self.bad = patience, 0

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        loss = (outputs or {}).get("loss")
        if loss is None:
            return
        self.bad = 0 if math.isfinite(float(loss)) else self.bad + 1
        if self.bad >= self.patience:
            raise RuntimeError(f"loss {float(loss)} in {self.bad} iterations in a row (epoch {runner.epoch + 1}, "
                               f"iteration {batch_idx + 1}): training stopped (lower the learning rate, clip the "
                               f"gradients, check the model)")


def scale_schedule(cfg, factor):
    """A shorter (or longer) run: the epoch-based learning rate schedulers stretched by factor, so the cosine still
    ends at its minimum and the steps fall at the same fraction of training (the warm-up in iterations is kept)."""
    for scheduler in cfg.param_scheduler:
        if not scheduler.get("by_epoch", True):
            continue
        for key in ("begin", "end", "T_max"):
            if key in scheduler:
                scheduler[key] = round(scheduler[key] * factor)
        if "milestones" in scheduler:
            scheduler["milestones"] = [round(m * factor) for m in scheduler["milestones"]]


def add_datasets(cfg, annotation_files):
    """Train sets in the layout of dataset_270 (<root>/images, <root>/mmpose/<file>.json) added to the train photos:
    the internet photos (open_dataset/training.py), the synthetic scenes (synthetic/training.py)."""
    real = cfg.train_dataloader.dataset
    pipeline = real.pipeline
    real.pipeline = []
    extra = [{**real, "data_root": f"{path.parents[1]}/", "ann_file": f"mmpose/{path.name}"}
             for path in annotation_files]
    cfg.train_dataloader.dataset = dict(type="CombinedDataset", metainfo=real.metainfo, datasets=[real, *extra],
                                        pipeline=pipeline)


def heter_only(path):
    """<root>/mmpose/<name>.json -> <root>/mmpose/<name>_heter.json: only the Heterotardigrada (tardigrade_class) and
    their photos, to be added again to the train set (the real ones are rare: about 4 % of the real objects)."""
    coco = json.loads(Path(path).read_text())
    anns = [a for a in coco["annotations"]
            if kcfg.is_heterotardigrada(kcfg.ANNOTATION_CLASSES[a["tardigrade_class"]])]
    ids = {a["image_id"] for a in anns}
    out = Path(path).with_name(f"{Path(path).stem}_heter.json")
    out.write_text(json.dumps({**coco, "images": [i for i in coco["images"] if i["id"] in ids], "annotations": anns}))
    return out


def run_dir(config, synthetic=0, web_photos=False, work_dir=None):
    """The work dir of a run: hrnet/work_dirs/<config>[_web][_synthetic] unless given."""
    name = load_config(config)[1] + ("_web" if web_photos else "") + ("_synthetic" if synthetic else "")
    return Path(work_dir or HRNET_DIR / "work_dirs" / name)


def request_stop(config, synthetic=0, web_photos=False, work_dir=None):
    """Asks the run of these options to stop after its current epoch (StopFileHook)."""
    path = run_dir(config, synthetic, web_photos, work_dir)
    if not path.is_dir():
        raise SystemExit(f"no run in {path}")
    (path / STOP_FILE).touch()
    print(f"{path / STOP_FILE}: the run stops after its current epoch")


def train(config, epochs=None, batch_size=None, work_dir=None, synthetic=0, web_photos=False, load_from=None,
          resume=False, heter_repeat=1, patience=0):
    """synthetic: scenes added to the train photos; web_photos: the annotated internet photos added to train, val
    and test; load_from: a checkpoint to start from (e.g. stage A of the DINOv2 model); resume: go on from the last
    checkpoint of the work dir (the same options as the first session); heter_repeat: each real Heterotardigrada
    (dataset_270 and the internet photos, not the synthetic scenes) seen this many times per epoch; patience: stop when
    coco/AP has not improved for this many validations (0: train to the end of the schedule)."""
    prepare_data()
    cfg, _ = load_config(config)
    real = [Path(cfg.train_dataloader.dataset.data_root) / cfg.train_dataloader.dataset.ann_file] + \
        ([web.mmpose_annotations("train")] if web_photos else [])
    extra = real[1:] + ([mmpose_annotations(synthetic)] if synthetic else []) + \
        [heter_only(path) for path in real] * (heter_repeat - 1)
    if extra:
        add_datasets(cfg, extra)
    if web_photos:  # val and test: dataset_270 + the internet photos, in one dataset (open_dataset/training.py)
        for split in ("val", "test"):
            path = web.eval_view(split)
            dataset = getattr(cfg, f"{split}_dataloader").dataset
            dataset.data_root, dataset.ann_file = f"{path.parents[1]}/", f"mmpose/{path.name}"
            getattr(cfg, f"{split}_evaluator").ann_file = str(path)
    cfg.work_dir = str(run_dir(config, synthetic, web_photos, work_dir))
    (Path(cfg.work_dir) / STOP_FILE).unlink(missing_ok=True)  # a request left from a run that ended on its own
    cfg.default_hooks.checkpoint.interval = 1  # every epoch (the last one kept, and the best), to stop and resume
    cfg.custom_hooks = list(cfg.get("custom_hooks", [])) + [dict(type="StopFileHook"), dict(type="NanLossHook")]
    if resume:
        if not (Path(cfg.work_dir) / "last_checkpoint").is_file():
            raise SystemExit(f"nothing to resume in {cfg.work_dir}")
        cfg.resume = True
        cfg.load_from = None  # else MMEngine resumes from the config's pretrained weights (HRNet: AP-10K), not the run
    if epochs:
        scale_schedule(cfg, epochs / cfg.train_cfg.max_epochs)
        cfg.train_cfg.max_epochs = epochs
        cfg.train_cfg.val_interval = min(cfg.train_cfg.val_interval, epochs)
    if batch_size:
        cfg.train_dataloader.batch_size = batch_size
    if patience > 0:  # after scale_schedule: the start follows the scaled milestones
        cfg.custom_hooks.append(dict(type="LateEarlyStoppingHook", begin=early_stopping_start(cfg), monitor="coco/AP",
                                     rule="greater", min_delta=EARLY_STOP_MIN_DELTA, patience=patience))
    if load_from and not resume:  # with resume, MMEngine would resume from load_from, not from the last epoch
        cfg.load_from = str(load_from)
    runner = Runner.from_cfg(cfg)
    runner.train()
    # the best checkpoint (keypoint AP on val) and its config side by side, as predict.py and export_onnx.py
    # expect them; copy both to cfg.HRNET_MODEL_PATH (hrnet/checkpoints/hrnet_best.pth / .py) to use them in the app
    work_dir = Path(cfg.work_dir)
    best = sorted(work_dir.glob("best_*.pth"), key=lambda p: p.stat().st_mtime)
    if best:
        shutil.copy(best[-1], work_dir / "hrnet_best.pth")
        cfg.dump(str(work_dir / "hrnet_best.py"))
    return runner


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-c", "--config", default="td-hm_hrnet-w32_tardigrade-256x256",
                        help="a file name in hrnet/configs (without .py) or a path")
    parser.add_argument("-e", "--epochs", type=int, default=None, help="override max_epochs (e.g. a short test)")
    parser.add_argument("-b", "--batch_size", type=int, default=None)
    parser.add_argument("-w", "--work_dir", default=None)
    parser.add_argument("--load_from", default=None, help="checkpoint to start from (its weights, not the schedule)")
    parser.add_argument("-s", "--synthetic", type=int, default=0,
                        help="add this many synthetic scenes to the train photos (work_dirs/<config>[_web]_synthetic)")
    parser.add_argument("--web", action="store_true",
                        help="add the annotated internet photos (datasets/annotate_*) to train, val and test")
    parser.add_argument("--heter_repeat", type=int, default=1,
                        help="each real Heterotardigrada seen this many times per epoch (rare in the real photos)")
    parser.add_argument("--patience", type=int, default=0,
                        help="stop when the val AP has not improved for this many validations (0: no early stopping)")
    parser.add_argument("--resume", action="store_true",
                        help="go on from the last epoch of the run of these options (after --stop or an interruption)")
    parser.add_argument("--stop", action="store_true",
                        help="ask the running training of these options to stop after its current epoch")
    args = parser.parse_args()
    if args.stop:
        request_stop(args.config, args.synthetic, args.web, args.work_dir)
    else:
        train(args.config, args.epochs, args.batch_size, args.work_dir, args.synthetic, args.web, args.load_from,
              args.resume, args.heter_repeat, args.patience)
