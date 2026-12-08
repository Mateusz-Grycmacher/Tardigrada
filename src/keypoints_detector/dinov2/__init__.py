"""DINOv2 ViT backbone with a heatmap head: a top-down keypoint model like HRNet (docs/plans/dinov2_keypoints.md).
Trained and exported with the HRNet scripts (hrnet/train.py -c td-hm_dinov2-s14_tardigrade-448x448, export_onnx.py);
the configs import keypoints_detector.dinov2.backbone, which registers the backbone in MMPose."""
