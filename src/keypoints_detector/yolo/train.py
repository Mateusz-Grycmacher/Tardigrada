from argparse import ArgumentParser
import shutil
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.data.converter import convert_coco

import keypoints_detector.config as cfg
from keypoints_detector.split_dataset import repeat_factors
from synthetic.training import yolo_images

YOLO_DIR = Path(__file__).resolve().parent
DATASETS_DIR = Path(cfg.IMAGES_PATH).parents[1]


def convert_labels():
    """COCO json -> YOLO txt labels in dataset_270/labels."""
    labels_dir = Path(cfg.ANNOTATION_FILE_PATH).parent
    tmp_dir = Path(tempfile.mkdtemp())
    convert_coco(labels_dir=str(labels_dir), save_dir=str(tmp_dir / "converted"), use_keypoints=True, cls91to80=False)
    out_dir = labels_dir / "labels"
    out_dir.mkdir(exist_ok=True)
    for label in (tmp_dir / "converted" / "labels").rglob("*.txt"):
        shutil.move(str(label), out_dir / label.name)
    shutil.rmtree(tmp_dir)


def dataset_yaml(synthetic=0):
    """tardi-pose.yaml with absolute paths and the shared splits/{train,val,test}.txt,
    so it doesn't depend on the ultralytics settings; synthetic: scenes added to the train photos."""
    data = yaml.safe_load((YOLO_DIR / "tardi-pose.yaml").read_text())
    data["path"] = str(DATASETS_DIR)
    for split in ("train", "val", "test"):
        names = (Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines()
        names = [name for name in names if (Path(cfg.IMAGES_PATH) / name).is_file()]  # mosaics may be missing
        repeats = [1] * len(names)
        if split == "train" and cfg.REPEAT_THRESH > 0:
            # oversample the images with rare classes, as the WeightedRandomSampler of Keypoint R-CNN
            repeats = [round(r) for r in repeat_factors(names)]
        split_file = Path(tempfile.gettempdir()) / f"tardi-pose-{split}.txt"
        lines = [f"{Path(cfg.IMAGES_PATH) / name}\n" * n for name, n in zip(names, repeats)]
        if split == "train" and synthetic:
            lines += [f"{path}\n" for path in yolo_images(synthetic)]
        split_file.write_text("".join(lines))
        data[split] = str(split_file)
    out_file = Path(tempfile.gettempdir()) / "tardi-pose.yaml"
    out_file.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(out_file)


def train(model_name="yolo26m-pose", name=None, synthetic=0, **overrides):
    """YOLO26m-pose (COCO-pose weights): the YOLO model of the app and the detector of the boxes for HRNet."""
    model = YOLO(f"{model_name}.yaml").load(f"{model_name}.pt")

    return model.train(
        data=dataset_yaml(synthetic),
        cfg=str(YOLO_DIR / "params.yaml"),
        project=YOLO_DIR / "runs",  # runs/<name>, so the weights the app loads (runs/pose/...) are not overwritten
        name=name or ("train_synthetic" if synthetic else "train"),
        **overrides,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", default="yolo26m-pose", help="yolo26{n,s,m,l,x}-pose")
    parser.add_argument("-n", "--name", default=None,
                        help="run name: weights in yolo/runs/<name>/weights (default: train, or train_synthetic)")
    parser.add_argument("-s", "--synthetic", type=int, default=0,
                        help="add this many synthetic scenes to the train photos")
    parser.add_argument("-e", "--epochs", type=int, default=None, help="override epochs of params.yaml")
    args = parser.parse_args()
    train(args.model, args.name, args.synthetic, **({"epochs": args.epochs} if args.epochs else {}))
