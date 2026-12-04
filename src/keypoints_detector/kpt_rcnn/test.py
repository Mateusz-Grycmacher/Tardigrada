import torch

import keypoints_detector.config as cfg
from keypoints_detector.kpt_rcnn.dataset import create_dataloaders
from keypoints_detector.kpt_rcnn.model import KeypointDetector
from keypoints_detector.kpt_rcnn.utils import calc_keypoint_ap, calc_oks
from keypoints_detector.kpt_rcnn.utils import tensor2rgb
from keypoints_detector.metrics import CLASS_NAMES, box_ap, evaluate, report


def prepare_annotation_dict(annotation_dict):
    return dict(boxes=annotation_dict["boxes"].cpu().detach().type(torch.float),
                labels=annotation_dict["labels"].cpu().detach(),
                keypoints=annotation_dict["keypoints"].cpu().detach())


def run_benchmark():
    dataloader = create_dataloaders(images_dir=cfg.IMAGES_PATH, batch_size=1)["test"]
    model = KeypointDetector(tiling=True)
    results, predictions, targets, img_sizes = test(model, dataloader, tile_detector=True, class_metrics=True)

    print(f"Box AP {results['map']:.4f}, AP50 {results['map_50']:.4f}, AP per class "
          + ", ".join(f"{n} {ap:.4f}" for n, ap in zip(CLASS_NAMES, results["map_per_class"]))
          + f" | keypoint AP {results['kpt_map']:.4f}, AP50 {results['kpt_map_50']:.4f}, OKS {results['oks']:.4f}")
    print(report(results))


def test(model, dataloader_test, device=cfg.DEVICE, tile_detector=False, class_metrics=False):
    """Box AP and keypoint AP over the whole precision-recall curve, and the detection, classification, keypoint,
    size and count metrics of metrics.evaluate at the score threshold of the model."""
    predictions, targets, img_sizes = [], [], []

    # low score threshold, so AP is computed over the whole precision-recall curve
    # (a KeypointDetector applies it to its PyTorch or ONNX model, a bare KeypointRCNN has it in roi_heads)
    detector, attr = (model, "box_score_thresh") if tile_detector else (model.roi_heads, "score_thresh")
    score_thresh = getattr(detector, attr)
    setattr(detector, attr, 0.05)

    with torch.no_grad():
        for i, data in enumerate(dataloader_test):
            for img, target in zip(*data):
                predicted = model(tensor2rgb([img])) if tile_detector else model([img.to(device)])[0]
                img_sizes.append(tuple(img.shape[-2:]))
                predicted_dict = prepare_annotation_dict(predicted)
                predicted_dict["scores"] = predicted["scores"].cpu().detach()
                # the classes of the weights (also the old 3-class ones) -> eutar / heter, as the targets
                class_names = getattr(model, "class_names", cfg.INSTANCE_CATEGORY_NAMES)
                predicted_dict["labels"] = torch.as_tensor(cfg.to_training_labels(predicted_dict["labels"].numpy(),
                                                                                  class_names))
                predictions.append(predicted_dict)
                targets.append(prepare_annotation_dict(target))

    setattr(detector, attr, score_thresh)
    results = {}
    results["map"], results["map_50"], map_per_class, _, _ = box_ap(predictions, targets)
    if class_metrics:
        results["map_per_class"] = map_per_class
    results["oks"] = calc_oks(predictions, targets, img_sizes)
    results["kpt_map"], results["kpt_map_50"] = calc_keypoint_ap(predictions, targets, cfg.DETECTIONS_PER_IMG)
    results.update(evaluate(predictions, targets, score_thresh))

    return results, predictions, targets, img_sizes


if __name__ == "__main__":
    run_benchmark()
