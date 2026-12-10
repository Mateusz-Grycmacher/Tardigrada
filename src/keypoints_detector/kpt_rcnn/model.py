import logging
from itertools import product

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as func
from torch import nn
from torchvision.models.detection import KeypointRCNN, KeypointRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor
from torchvision.models.resnet import resnet50
from torchvision.ops import box_area, nms
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

import keypoints_detector.config as cfg

OUTPUT_NAMES = ("boxes", "labels", "scores", "keypoints", "keypoints_scores")


def load_checkpoint(path, map_location="cpu"):
    """A training checkpoint (dict with "model", "optimizer", ...). Loaded with weights_only=True (the default from
    torch 2.6); checkpoints saved before the losses were stored as floats also hold numpy arrays, so they are loaded
    with weights_only=False (only for our own, trusted files)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        logging.warning(f"{path}: an older checkpoint, loaded with weights_only=False")
        return torch.load(path, map_location=map_location, weights_only=False)


def chunked_box_iou(boxes1, boxes2, chunk=16):
    """torchvision box_iou computed for chunks of boxes1 (the ground truth boxes in the RPN matching). The same
    result, but box_iou makes several [N, M, 2] tensors at once: with ~400k anchors and a photo with hundreds of
    tardigrades that is more than a 6 GB GPU has."""
    out = boxes1.new_empty((boxes1.shape[0], boxes2.shape[0]))
    area2 = box_area(boxes2)
    for i in range(0, boxes1.shape[0], chunk):
        b1 = boxes1[i:i + chunk]
        lt = torch.max(b1[:, None, :2], boxes2[:, :2])
        rb = torch.min(b1[:, None, 2:], boxes2[:, 2:])
        wh = (rb - lt).clamp_(min=0)
        inter = wh[..., 0] * wh[..., 1]
        del lt, rb, wh
        out[i:i + chunk] = inter / (box_area(b1)[:, None] + area2 - inter)
    return out


def resnet_fpn_extractor(backbone, trainable_layers=3):
    returned_layers = [1, 2, 3, 4]
    return_layers = {f"layer{k}": str(v) for v, k in enumerate(returned_layers)}
    in_channels_list = [(backbone.inplanes // 8) * 2 ** (i - 1) for i in returned_layers]

    # train only the last blocks, as in torchvision
    trained = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable_layers]
    for name, parameter in backbone.named_parameters():
        if not name.startswith(tuple(trained)):
            parameter.requires_grad_(False)

    backbone = BackboneWithFPN(backbone,
                               return_layers,
                               in_channels_list,
                               out_channels=256,
                               extra_blocks=LastLevelMaxPool(),
                               norm_layer=None)
    return backbone


class KeypointRCNNHeads(nn.Sequential):
    def __init__(self, in_channels, layers):
        d = []
        next_feature = in_channels
        for out_channels in layers:
            d.append(nn.Conv2d(next_feature, out_channels, 3, stride=1, padding=1))
            d.append(nn.ReLU(inplace=True))
            next_feature = out_channels
        super().__init__(*d)
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(m.bias, 0)


def keypoint_detector(num_classes=cfg.CLASSES_NUMBER,
                      num_keypoints=cfg.KEYPOINTS,
                      box_nms_thresh=cfg.BOX_NMS_THRESH,
                      rpn_score_thresh=cfg.RPN_SCORE_THRESH,
                      box_score_thresh=cfg.BOX_SCORE_THRESH,
                      box_detections_per_img=cfg.DETECTIONS_PER_IMG,
                      min_size=cfg.MIN_SIZE,
                      max_size=cfg.MAX_SIZE,
                      pretrained=True):
    """Keypoint R-CNN initialised with the COCO person keypoints weights, with new box and keypoint predictors.
    BatchNorm is frozen because the batches are small."""
    backbone = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
    backbone = resnet_fpn_extractor(backbone)

    keypoint_layers = tuple(512 for _ in range(8))
    keypoint_head = KeypointRCNNHeads(backbone.out_channels, keypoint_layers)

    # one size per FPN level (P2-P6)
    anchor_generator = AnchorGenerator(sizes=tuple((size,) for size in cfg.ANCHOR_SIZES),
                                       aspect_ratios=(cfg.ANCHOR_ASPECT_RATIOS,) * len(cfg.ANCHOR_SIZES))

    model = KeypointRCNN(backbone,
                         rpn_anchor_generator=anchor_generator,
                         keypoint_head=keypoint_head,
                         num_classes=2,
                         num_keypoints=17,
                         box_nms_thresh=box_nms_thresh,
                         rpn_score_thresh=rpn_score_thresh,
                         box_score_thresh=box_score_thresh,
                         box_detections_per_img=box_detections_per_img,
                         min_size=min_size,
                         max_size=max_size)
    if pretrained:
        state_dict = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=True)
        # COCO has 3 anchors per location; with other aspect ratios the RPN classification and regression
        # layers keep their random initialisation (the shared RPN conv is still loaded)
        rpn_predictors = ("rpn.head.cls_logits.weight", "rpn.head.cls_logits.bias",
                          "rpn.head.bbox_pred.weight", "rpn.head.bbox_pred.bias")
        own_state = model.state_dict()
        skipped = [k for k in rpn_predictors if state_dict[k].shape != own_state[k].shape]
        for k in skipped:
            del state_dict[k]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        assert sorted(missing) == sorted(skipped) and not unexpected, (missing, unexpected)

    model.rpn.box_similarity = chunked_box_iou  # training only (anchor matching)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, num_classes)
    model.roi_heads.keypoint_predictor = KeypointRCNNPredictor(keypoint_layers[-1], num_keypoints)

    return model


class KeypointDetector:
    def __init__(
            self,
            model_path=cfg.RCNN_MODEL_PATH,
            rpn_score_thresh=cfg.RPN_SCORE_THRESH,
            box_score_thresh=cfg.BOX_SCORE_THRESH,
            box_nms_thresh=cfg.BOX_NMS_THRESH,
            tiling_nms_thresh=0.4,
            tile_grid_size=500,
            tiling_overlap=150,
            device=cfg.DEVICE,
            tiling=True
    ):
        self.model_path = model_path
        # a .onnx file (kpt_rcnn/export_onnx.py) runs with onnxruntime on the CPU, a .pth checkpoint with PyTorch
        self.backend = "onnx" if str(model_path).endswith(".onnx") else "torch"
        self.device = "cpu" if self.backend == "onnx" else device
        self.rpn_score_thresh = rpn_score_thresh
        self.box_nms_thresh = box_nms_thresh
        self.tiling_nms_thresh = tiling_nms_thresh
        self.tile_grid_size = tile_grid_size
        self.tiling_overlap = tiling_overlap
        self._box_score_thresh = box_score_thresh
        self.model = self.load_model()
        self.box_score_thresh = box_score_thresh
        self.tiling = tiling

    @property
    def box_score_thresh(self):
        return self._box_score_thresh

    @box_score_thresh.setter
    def box_score_thresh(self, value):
        self._box_score_thresh = value
        if self.backend == "torch":
            self.model.roi_heads.score_thresh = value
        elif value < float(self.onnx_metadata["box_score_thresh"]):
            raise ValueError(f"the ONNX model was exported with box_score_thresh="
                             f"{self.onnx_metadata['box_score_thresh']}, it can't return lower scores")

    def load_model(self):
        if self.backend == "onnx":
            from keypoints_detector.onnx_utils import cpu_session
            session = cpu_session(self.model_path)
            self.onnx_metadata = session.get_modelmeta().custom_metadata_map
            # exports before the 2 classes have no class names
            self.class_names = self.onnx_metadata.get("class_names", ",".join(cfg.LEGACY_MODEL_CLASSES)).split(",")
            for name in ("rpn_score_thresh", "box_nms_thresh"):  # fixed in the graph
                if abs(float(self.onnx_metadata[name]) - getattr(self, name)) > 1e-6:
                    logging.warning(f"{name}={getattr(self, name)} is ignored, the ONNX model was exported with "
                                    f"{name}={self.onnx_metadata[name]}")
            return session

        checkpoint = load_checkpoint(self.model_path, map_location=self.device)["model"]
        num_classes = checkpoint["roi_heads.box_predictor.cls_score.weight"].shape[0]
        self.class_names = cfg.model_class_names(num_classes)  # the old weights have 3 classes and the background
        model = keypoint_detector(num_classes=num_classes,
                                  box_nms_thresh=self.box_nms_thresh,
                                  rpn_score_thresh=self.rpn_score_thresh,
                                  box_score_thresh=self._box_score_thresh,
                                  pretrained=False)

        model.load_state_dict(checkpoint)
        model.eval().to(self.device)

        return model

    def predict_tensor(self, image_tensor):
        """Predictions for one (3, H, W) image tensor in [0, 1], as CPU tensors."""
        if self.backend == "torch":
            with torch.no_grad():
                predicted = self.model([image_tensor.to(self.device)])[0]
            return {key: val.cpu().detach() for key, val in predicted.items()}

        outputs = self.model.run(None, {"image": image_tensor.cpu().numpy()})
        predicted = {key: torch.from_numpy(val) for key, val in zip(OUTPUT_NAMES, outputs)}
        keep = predicted["scores"] >= self._box_score_thresh
        return {key: val[keep] for key, val in predicted.items()}

    def __call__(self, img):
        """img: RGB numpy image (H, W, 3); kpt_rcnn/predict.py converts the BGR photos of the app"""
        full_predicted = self.predict_tensor(func.to_tensor(img))

        if self.tiling:
            tile_predicted = self.tile_prediction(img)
            # TODO: do it in parallel
            for key, val in tile_predicted.items():
                full_predicted[key] = torch.cat((tile_predicted[key], full_predicted[key]), dim=0)

            kpts_scores_sum = torch.sum(full_predicted["keypoints_scores"], dim=1)
            indices = nms(full_predicted["boxes"], kpts_scores_sum, self.tiling_nms_thresh)

            for key in full_predicted.keys():
                full_predicted[key] = full_predicted[key][indices]

        return full_predicted

    def tile_prediction(self, img):
        h, w, c = img.shape
        pad = self.tiling_overlap * 2
        tile_size = self.tile_grid_size + pad
        half_tile_size = tile_size / 2
        row_num = int(np.ceil(h / self.tile_grid_size))
        col_num = int(np.ceil(w / self.tile_grid_size))
        resize_ratios = (row_num * self.tile_grid_size / h, col_num * self.tile_grid_size / w)

        img_resized = cv2.resize(img, (col_num * self.tile_grid_size, row_num * self.tile_grid_size))

        start_pos = self.tiling_overlap + (self.tile_grid_size / 2)
        end_pos_diff = self.tiling_overlap + (self.tile_grid_size / 2)
        row_centers = np.linspace(start_pos, row_num * self.tile_grid_size - end_pos_diff, num=row_num)
        col_centers = np.linspace(start_pos, col_num * self.tile_grid_size - end_pos_diff, num=col_num)

        result_keys = ("boxes", "labels", "scores", "keypoints", "keypoints_scores")
        tile_predicted = {key: torch.Tensor([]) for key in result_keys}

        for row, col in product(range(row_num), range(col_num)):
            y_min = int(row_centers[row] - half_tile_size)
            y_max = int(row_centers[row] + half_tile_size)
            x_min = int(col_centers[col] - half_tile_size)
            x_max = int(col_centers[col] + half_tile_size)
            img_crop = img_resized[y_min: y_max, x_min: x_max, :]
            predicted = self.predict_tensor(func.to_tensor(img_crop))

            predicted["boxes"][:, [0, 2]] += x_min
            predicted["boxes"][:, [1, 3]] += y_min
            predicted["boxes"][:, [0, 2]] /= resize_ratios[1]
            predicted["boxes"][:, [1, 3]] /= resize_ratios[0]

            predicted["keypoints"][:, :, 0] += x_min
            predicted["keypoints"][:, :, 1] += y_min
            predicted["keypoints"][:, :, 0] /= resize_ratios[1]
            predicted["keypoints"][:, :, 1] /= resize_ratios[0]

            for key, val in tile_predicted.items():
                tile_predicted[key] = torch.cat((val, predicted[key].cpu().detach()), dim=0)

        return tile_predicted


if __name__ == '__main__':
    model = keypoint_detector()
    print(model)
