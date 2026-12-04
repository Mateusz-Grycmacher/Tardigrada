import random
from pathlib import Path

import albumentations as alb
import cv2
import numpy as np
import torch
import torchvision.transforms.functional as F
from pycocotools.coco import COCO
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import keypoints_detector.config as cfg
from keypoints_detector.kpt_rcnn.utils import tensor2rgb
from keypoints_detector.split_dataset import excluded_images, repeat_factors
from keypoints_detector.zoom import zoom_window

seed = 123
random.seed(123)


class KeypointsDataset(Dataset):
    def __init__(self, images_dir, annotation_file, transforms=False):
        super().__init__()
        self.dataset_dir = Path(images_dir)
        self.coco = COCO(annotation_file)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.transforms = transforms
        self.points_num = cfg.KEYPOINTS
        self.min_area = 25
        self.min_visibility = 0.8

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        coco = self.coco
        img_id = self.ids[index]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        coco_annotation = coco.loadAnns(ann_ids)

        img_path = coco.loadImgs(img_id)[0]['file_name']
        img = cv2.imread(str(self.dataset_dir / img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        objects_num = len(coco_annotation)
        bboxes, areas, keypoints, labels, iscrowd = [], [], [], [], []

        for i in range(objects_num):
            coco_elem = coco_annotation[i]
            x_min = coco_elem['bbox'][0]
            y_min = coco_elem['bbox'][1]
            x_max = x_min + coco_elem['bbox'][2]
            y_max = y_min + coco_elem['bbox'][3]

            bboxes.append([x_min, y_min, x_max, y_max])
            keypoints.append(np.asarray(coco_elem['keypoints']).reshape((self.points_num, 3))[:, :2])
            labels.append(int(cfg.to_training_labels(coco_elem["category_id"])))  # eutar / heter
            areas.append(coco_elem['area'])
            iscrowd.append(coco_elem["iscrowd"])

        if self.transforms:
            img, bboxes, keypoints, kept = self.augment(img,
                                                        np.asarray(bboxes),
                                                        np.asarray(keypoints).reshape(-1, 2))
            # albumentations can drop boxes, keep the other annotations in sync
            labels = [labels[i] for i in kept]
            iscrowd = [iscrowd[i] for i in kept]
            areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in bboxes]
        else:
            keypoints = np.asarray(keypoints).reshape((-1, self.points_num, 2))
            visibility = np.ones((keypoints.shape[0], self.points_num, 1)) * 2
            keypoints = np.concatenate((keypoints, visibility), axis=2)

        annotation = {"image_id": torch.tensor([img_id]),
                      "boxes": torch.as_tensor(np.asarray(bboxes), dtype=torch.float32),
                      "labels": torch.as_tensor(np.asarray(labels), dtype=torch.int64),
                      "area": torch.as_tensor(np.asarray(areas), dtype=torch.float32),
                      "iscrowd": torch.as_tensor(np.asarray(iscrowd), dtype=torch.int64),
                      "keypoints": torch.as_tensor(keypoints, dtype=torch.float32)}

        return F.to_tensor(img), annotation

    def set_transforms(self, transforms):
        self.transforms = transforms

    def random_flip(self, img, bboxes, keypoints):
        """Horizontal and vertical flips. A flip mirrors the body, so the width points (right, left) swap."""
        bboxes, keypoints = bboxes.astype(np.float64), keypoints.reshape((-1, self.points_num, 2)).astype(np.float64)
        for axis in (0, 1):  # 0: x, 1: y
            if random.random() < 0.5:
                size = img.shape[1 - axis]
                img = np.flip(img, axis=1 - axis)
                bboxes[:, [axis, axis + 2]] = size - bboxes[:, [axis + 2, axis]]
                keypoints[:, :, axis] = size - keypoints[:, :, axis]
                keypoints[:, [-2, -1]] = keypoints[:, [-1, -2]]

        return np.ascontiguousarray(img), bboxes, keypoints.reshape((-1, 2))

    def augment(self, img, bboxes, keypoints):
        img, bboxes, keypoints = self.random_flip(img, bboxes, keypoints)
        bboxes_instance = [i for i in range(bboxes.shape[0])]
        kpts_instance = [i for i in range(int(keypoints.shape[0] / self.points_num)) for _ in range(self.points_num)]

        while True:
            # mild colour changes only, the darkness of the body separates eutar_bla from eutar_tra
            one_of = [
                alb.ImageCompression(quality_lower=60, p=1),
                alb.Blur(blur_limit=3, p=1),
                alb.GaussNoise(p=1),
                alb.FancyPCA(alpha=0.1, p=1),
                alb.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1)
            ]
            # zoom: a window around a tardigrade, enlarged by SmallestMaxSize (zoom.py, cfg.ZOOM_RANGE)
            window = zoom_window(bboxes, img.shape[1], img.shape[0], np.random.default_rng(random.getrandbits(64)))
            x_min, y_min, x_max, y_max = (0, 0, img.shape[1], img.shape[0]) if window is None else \
                (int(window[0]), int(window[1]), int(np.ceil(window[2])), int(np.ceil(window[3])))
            transforms = [
                alb.Crop(x_min=x_min, y_min=y_min, x_max=min(x_max, img.shape[1]), y_max=min(y_max, img.shape[0]),
                         p=cfg.KPT_RCNN_ZOOM_PROB),
                alb.SmallestMaxSize(max_size=cfg.MIN_SIZE,
                                    interpolation=1),
                *[alb.RandomRotate90(p=0.25) for _ in range(3)],
                alb.Affine(interpolation=3,
                           rotate_method="ellipse",
                           p=0.7),
                alb.ColorJitter(brightness=0.2,
                                contrast=0.2,
                                saturation=(0.7, 1.3),
                                hue=0.03,
                                p=0.5),
                alb.OneOf(one_of, p=0.3)
            ]

            transform = alb.Compose(transforms,
                                    keypoint_params=alb.KeypointParams(format='xy',
                                                                       remove_invisible=False,
                                                                       label_fields=['kpts_instance']),
                                    bbox_params=alb.BboxParams(format='pascal_voc',
                                                               min_area=self.min_area,
                                                               min_visibility=self.min_visibility,
                                                               label_fields=['bboxes_instance']))
            transformed = transform(image=img,
                                    keypoints=keypoints,
                                    bboxes=bboxes,
                                    bboxes_instance=bboxes_instance,
                                    kpts_instance=kpts_instance)

            keypoints_ = np.asarray(transformed["keypoints"]).reshape((-1, self.points_num, 2))
            visibility_ = np.ones((keypoints_.shape[0], self.points_num, 1)) * 2
            keypoints_ = np.concatenate((keypoints_, visibility_), axis=2)
            keypoints_ = keypoints_[transformed['bboxes_instance']]

            if len(transformed['bboxes']) > 0:
                return transformed["image"], transformed['bboxes'], keypoints_, transformed['bboxes_instance']


def collate_function(batch):
    return tuple(zip(*batch))


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def read_split(dataset, split_file, exclude=()):
    """Indices of the images listed in a split file, without the exclude names."""
    names = set(Path(split_file).read_text().splitlines()) - set(exclude)
    return [i for i, img_id in enumerate(dataset.ids) if dataset.coco.imgs[img_id]["file_name"] in names]


def create_dataloaders(
        images_dir=cfg.IMAGES_PATH,
        annotation_file=cfg.ANNOTATION_FILE_PATH,
        transform_train=cfg.TRANSFORM_TRAIN,
        transform_val=False,
        transform_test=False,
        shuffle_train=cfg.SHUFFLE_TRAIN,
        shuffle_val=False,
        shuffle_test=False,
        splits_dir=cfg.SPLITS_DIR,
        batch_size=cfg.BATCH_SIZE,
        tile=False
):

    dataset = KeypointsDataset(images_dir=images_dir, annotation_file=annotation_file)
    generator = torch.Generator().manual_seed(seed)
    dataset_train, dataset_val, dataset_test = [
        torch.utils.data.Subset(dataset, read_split(dataset, Path(splits_dir) / f"{name}.txt",
                                                    excluded_images(annotation_file) if name == "train" else ()))
        for name in ("train", "val", "test")
    ]

    print(f"\nTRAINING IMAGES NUMBER: {len(dataset_train)}\n"
          f"VALIDATION IMAGES NUMBER: {len(dataset_val)}\n"
          f"TESTING IMAGES NUMBER: {len(dataset_test)}\n")

    datasets = {
        "train": (dataset_train, transform_train, shuffle_train),
        "val": (dataset_val, transform_val, shuffle_val),
        "test": (dataset_test, transform_test, shuffle_test)
    }

    dataloaders = {}
    for name, (subset, transform, shuffle) in datasets.items():
        if len(subset) > 0:
            # TODO: refactor to not override dataset classes
            subset.dataset = KeypointsDataset(images_dir=images_dir,
                                              annotation_file=annotation_file,
                                              transforms=transform)
            sampler = None
            if name == "train" and cfg.REPEAT_THRESH > 0:
                # oversample the images with rare classes, an epoch has the same number of images
                image_names = [subset.dataset.coco.imgs[subset.dataset.ids[i]]["file_name"] for i in subset.indices]
                weights = repeat_factors(image_names, annotation_file=annotation_file)
                sampler = WeightedRandomSampler(weights, num_samples=len(subset), replacement=True,
                                                generator=generator)
            dataloaders[name] = DataLoader(dataset=subset,
                                           collate_fn=collate_function,
                                           batch_size=batch_size,
                                           shuffle=shuffle if sampler is None else False,
                                           sampler=sampler,
                                           num_workers=cfg.NUM_WORKERS,
                                           worker_init_fn=seed_worker,
                                           generator=generator)
        else:
            dataloaders[name] = None

    return dataloaders


def get_normalization_params(images_dir=cfg.IMAGES_PATH, annotation_file=cfg.ANNOTATION_FILE_PATH):
    dataloader = create_dataloaders(images_dir=images_dir,
                                    annotation_file=annotation_file,
                                    transform_train=False,
                                    shuffle_train=False,
                                    batch_size=1)
    mean, std, imgs_num = 0, 0, 0

    for imgs, _ in dataloader["train"]:
        imgs = torch.stack(imgs)
        imgs_cnt = imgs.size(0)
        imgs = imgs.view(imgs_cnt, imgs.size(1), -1)
        mean += imgs.mean(2).sum(0)
        std += imgs.std(2).sum(0)
        imgs_num += imgs_cnt

    mean /= imgs_num
    std /= imgs_num

    norm_params = {"mean": mean.tolist(), "std": std.tolist()}
    print(f"MEAN:{norm_params['mean']}\nSTD:{norm_params['std']}\n")

    return norm_params


def check_examples():
    dataloader = create_dataloaders(transform_train=True)["train"]

    for i, (img, annot) in enumerate(dataloader):
        img = tensor2rgb(img)
        annotation = annot[0]
        keypoints, bboxes, labels = annotation["keypoints"], annotation["boxes"], annotation["labels"]
        print(labels)
        print("-" * 50)

        for obj_keypoints, bbox in zip(keypoints, bboxes):
            bbox = np.array(bbox, dtype=int)
            pt1, pt2 = tuple(bbox[:2]), tuple(bbox[2:])
            img = cv2.rectangle(img.copy(), pt1, pt2, (255, 0, 0), 2)
            for keypoint in obj_keypoints:
                center = (int(keypoint[0]), int(keypoint[1]))
                img = cv2.circle(img.copy(), center, 4, (0, 100, 255), 5)

        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        # img = cv2.resize(img, None, fx=0.5, fy=0.5)
        cv2.imshow("img", img)
        cv2.waitKey(2000)


if __name__ == '__main__':
    # get_normalization_params()
    check_examples()
