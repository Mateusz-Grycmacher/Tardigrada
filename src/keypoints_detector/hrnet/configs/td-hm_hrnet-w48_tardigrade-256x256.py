# HRNet-W48, initialised with the AP-10K animal keypoint weights (the last layer is new: 7 keypoints)
_base_ = ["./_base_tardigrade_256.py"]
model = dict(
    backbone=dict(extra=dict(
        stage2=dict(num_channels=(48, 96)),
        stage3=dict(num_channels=(48, 96, 192)),
        stage4=dict(num_channels=(48, 96, 192, 384)))),
    head=dict(in_channels=48),
)
train_dataloader = dict(batch_size=16)
load_from = ("https://download.openmmlab.com/mmpose/animal/hrnet/"
             "hrnet_w48_ap10k_256x256-d95ab412_20211029.pth")
