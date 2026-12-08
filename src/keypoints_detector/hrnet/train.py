"""Train a top-down keypoint model (MMPose) on the tardigrade boxes of the training split.

    python train.py -c td-hm_hrnet-w32_tardigrade-256x256    # checkpoints and logs in hrnet/work_dirs/<config>

The best checkpoint is copied to hrnet_best.pth with its config hrnet_best.py in the work dir.
"""
import shutil
from argparse import ArgumentParser
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner

from keypoints_detector.hrnet.prepare_data import prepare_data
from keypoints_detector.open_dataset import training as web
from synthetic.training import mmpose_annotations

HRNET_DIR = Path(__file__).resolve().parent


def load_config(config):
    path = Path(config) if str(config).endswith(".py") else HRNET_DIR / "configs" / f"{config}.py"
    return Config.fromfile(str(path)), path.stem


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


def train(config, epochs=None, batch_size=None, work_dir=None, synthetic=0, web_photos=False, load_from=None):
    """synthetic: scenes added to the train photos; web_photos: the annotated internet photos added to train, val
    and test; load_from: a checkpoint to start from (e.g. stage A of the DINOv2 model)."""
    prepare_data()
    cfg, name = load_config(config)
    extra = ([web.mmpose_annotations("train")] if web_photos else []) + \
            ([mmpose_annotations(synthetic)] if synthetic else [])
    if extra:
        add_datasets(cfg, extra)
    if web_photos:  # val and test: dataset_270 + the internet photos, in one dataset (open_dataset/training.py)
        for split in ("val", "test"):
            path = web.eval_view(split)
            dataset = getattr(cfg, f"{split}_dataloader").dataset
            dataset.data_root, dataset.ann_file = f"{path.parents[1]}/", f"mmpose/{path.name}"
            getattr(cfg, f"{split}_evaluator").ann_file = str(path)
    name += ("_web" if web_photos else "") + ("_synthetic" if synthetic else "")
    cfg.work_dir = str(work_dir or HRNET_DIR / "work_dirs" / name)
    if epochs:
        cfg.train_cfg.max_epochs = epochs
        cfg.train_cfg.val_interval = min(cfg.train_cfg.val_interval, epochs)
    if batch_size:
        cfg.train_dataloader.batch_size = batch_size
    if load_from:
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
    args = parser.parse_args()
    train(args.config, args.epochs, args.batch_size, args.work_dir, args.synthetic, args.web, args.load_from)
