from argparse import ArgumentParser
from functools import partial
import tempfile
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.utils.callbacks.tensorboard import callbacks as tensorboard_callbacks
from ultralytics.utils.instance import Instances

import keypoints_detector.config as cfg
from keypoints_detector.split_dataset import excluded_images, repeat_factors
from keypoints_detector.yolo.labels import NAMES, write_labels
from keypoints_detector.zoom import zoom, zoom_window
from keypoints_detector.open_dataset import training as web
from synthetic.training import yolo_images

YOLO_DIR = Path(__file__).resolve().parent
DATASETS_DIR = Path(cfg.IMAGES_PATH).parents[1]


def convert_labels():
    """COCO json -> YOLO txt labels in dataset_270/labels (next to images/, where Ultralytics looks for them),
    with the classes the models learn (eutar / heter)."""
    return write_labels(cfg.ANNOTATION_FILE_PATH, Path(cfg.ANNOTATION_FILE_PATH).parent / "labels")


def dataset_yaml(synthetic=0, web_photos=False):
    """tardi-pose.yaml with absolute paths and the shared splits/{train,val,test}.txt,
    so it doesn't depend on the ultralytics settings; synthetic: scenes added to the train photos; web_photos: the
    train, val and test splits of the annotated internet photos (open_dataset/training.py) added to those of
    dataset_270. The labels are
    written again, so they always have the classes of cfg; the photos with a class left out of the training
    (cfg.EXCLUDED_FROM_TRAINING) are not in train."""
    convert_labels()
    data = yaml.safe_load((YOLO_DIR / "tardi-pose.yaml").read_text())
    data["path"] = str(DATASETS_DIR)
    data["names"] = NAMES
    excluded = excluded_images()
    for split in ("train", "val", "test"):
        names = (Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines()
        names = [name for name in names if (Path(cfg.IMAGES_PATH) / name).is_file()  # mosaics may be missing
                 and not (split == "train" and name in excluded)]
        repeats = [1] * len(names)
        if split == "train" and cfg.REPEAT_THRESH > 0:
            # oversample the images with rare classes (repeat factor sampling)
            repeats = [round(r) for r in repeat_factors(names)]
        split_file = Path(tempfile.gettempdir()) / f"tardi-pose-{split}.txt"
        lines = [f"{Path(cfg.IMAGES_PATH) / name}\n" * n for name, n in zip(names, repeats)]
        if web_photos:  # train, val and test: dataset_270 + the internet photos
            lines += [f"{path}\n" for path in web.yolo_images(split)]
        if split == "train" and synthetic:
            lines += [f"{path}\n" for path in yolo_images(synthetic)]
        split_file.write_text("".join(lines))
        data[split] = str(split_file)
    out_file = Path(tempfile.gettempdir()) / "tardi-pose.yaml"
    out_file.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(out_file)


def zoomed_label(label, rng, prob=cfg.YOLO_ZOOM_PROB):
    """A label of the YOLO dataset (get_image_and_label: the loaded image and the normalized instances) zoomed in
    around a tardigrade with probability prob (zoom.py)."""
    instances = label["instances"]
    if rng.random() >= prob or len(instances) == 0:
        return label
    image = label["img"]
    height, width = image.shape[:2]
    instances.convert_bbox("xyxy")
    instances.denormalize(width, height)
    window = zoom_window(instances.bboxes, width, height, rng)
    if window is None:
        instances.normalize(width, height)
        return label
    label["img"], boxes, keypoints, keep = zoom(image, instances.bboxes, instances.keypoints, window)
    segments = instances.segments[keep] if len(instances.segments) else instances.segments
    label["instances"] = Instances(boxes.astype(np.float32), segments, keypoints.astype(np.float32),
                                   bbox_format="xyxy", normalized=False)
    label["instances"].normalize(width, height)
    label["cls"] = label["cls"][keep]
    return label


def zoomed_image_and_label(load, index):
    # a new generator for every image: the data loader workers would repeat the draws of one
    return zoomed_label(load(index), np.random.default_rng())


class ZoomPoseTrainer(PoseTrainer):
    """PoseTrainer whose train images are zoomed in around a tardigrade with probability cfg.YOLO_ZOOM_PROB, before
    the augmentation of Ultralytics (also the images that the mosaic adds); val is not changed."""

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train" and cfg.YOLO_ZOOM_PROB > 0:
            dataset.get_image_and_label = partial(zoomed_image_and_label, dataset.get_image_and_label)
        return dataset


def run_name(synthetic=0, web_photos=False):
    return "train" + ("_web" if web_photos else "") + ("_synthetic" if synthetic else "")


def train(model_name="yolo26m-pose", name=None, synthetic=0, web_photos=False, **overrides):
    """YOLO26m-pose (COCO-pose weights): the YOLO model of the app and the detector of the boxes for HRNet."""
    model = YOLO(f"{model_name}.yaml").load(f"{model_name}.pt")
    # TensorBoard logs in runs/<name>/, without changing the global Ultralytics settings (tensorboard=False)
    for event, callback in tensorboard_callbacks.items():
        model.add_callback(event, callback)

    return model.train(
        data=dataset_yaml(synthetic, web_photos),
        cfg=str(YOLO_DIR / "params.yaml"),
        trainer=ZoomPoseTrainer,
        project=YOLO_DIR / "runs",  # runs/<name>, so the weights the app loads (runs/pose/...) are not overwritten
        name=name or run_name(synthetic, web_photos),
        **overrides,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", default="yolo26m-pose", help="yolo26{n,s,m,l,x}-pose")
    parser.add_argument("-n", "--name", default=None,
                        help="run name: weights in yolo/runs/<name>/weights (default: train[_web][_synthetic])")
    parser.add_argument("-s", "--synthetic", type=int, default=0,
                        help="add this many synthetic scenes to the train photos")
    parser.add_argument("--web", action="store_true",
                        help="add the annotated internet photos (datasets/annotate_*) to train, val and test")
    parser.add_argument("-e", "--epochs", type=int, default=None, help="override epochs of params.yaml")
    args = parser.parse_args()
    train(args.model, args.name, args.synthetic, args.web, **({"epochs": args.epochs} if args.epochs else {}))
