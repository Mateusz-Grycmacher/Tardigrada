# DINOv2 ViT-S/14 + heatmap head (keypoints_detector/dinov2, docs/plans/dinov2_keypoints.md): the data, augmentation,
# evaluation and keypoint metadata of the HRNet models (_base_tardigrade_256.py), at a 448 x 448 crop (32 x 32 patches
# of 14 px) with 128 x 128 heatmaps (3.5 px of the crop each, as 4 px for HRNet's 64 x 64 of 256).
_base_ = ["./_base_tardigrade_256.py"]
custom_imports = dict(imports=["keypoints_detector.dinov2.backbone"], allow_failed_imports=False)

input_size = (448, 448)
# sigma 4 on 128 x 128 = the same share of the crop as sigma 2 on HRNet's 64 x 64
codec = dict(type="UDPHeatmap", input_size=input_size, heatmap_size=(128, 128), sigma=4)

model = dict(
    backbone=dict(_delete_=True, type="DINOv2", arch="s", img_size=input_size[0], registers=0, out_indices=(-1,),
                  drop_path_rate=0.1, pretrained=True, frozen_stages=-1),
    # as ViTPose's simple head: 2 deconvolutions 32 -> 64 -> 128, then 1x1 to the 7 heatmaps
    head=dict(in_channels=384, deconv_out_channels=(256, 256), deconv_kernel_sizes=(4, 4), decoder=codec),
)

train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale", padding=1.25),
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomBBoxTransform", shift_factor=0.1, scale_factor=(0.8, 1.2), rotate_factor=180, rotate_prob=0.8),
    dict(type="TopdownAffine", input_size=input_size, use_udp=True),
    dict(type="GenerateTarget", encoder=codec, use_dataset_keypoint_weights=True),
    dict(type="PackPoseInputs"),
]
val_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale", padding=1.25),
    dict(type="TopdownAffine", input_size=input_size, use_udp=True),
    dict(type="PackPoseInputs"),
]
# batch 16: to be checked on the 6 GB GPU (1024 tokens per crop; AMP and memory-efficient attention)
train_dataloader = dict(batch_size=16, dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=16, dataset=dict(pipeline=val_pipeline))
test_dataloader = dict(batch_size=16, dataset=dict(pipeline=val_pipeline))
