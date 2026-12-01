# HRNet-W32, initialised with the AP-10K animal keypoint weights (the last layer is new: 7 keypoints)
_base_ = ["./_base_tardigrade_256.py"]
load_from = ("https://download.openmmlab.com/mmpose/animal/hrnet/"
             "hrnet_w32_ap10k_256x256-18aac840_20211029.pth")
