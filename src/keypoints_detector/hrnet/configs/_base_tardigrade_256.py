# Shared settings of the top-down tardigrade keypoint models (MMPose 1.x). The model files set the backbone and the
# pretrained checkpoint. Paths are relative to this file; the annotations come from hrnet/prepare_data.py.
_base_ = ["mmpose::_base_/default_runtime.py"]

input_size = (256, 256)
data_root = "{{fileDirname}}/../../datasets/dataset_270/"
metainfo = dict(from_file="{{fileDirname}}/../tardigrade.py")

train_cfg = dict(max_epochs=210, val_interval=10)
optim_wrapper = dict(type="AmpOptimWrapper", optimizer=dict(type="Adam", lr=5e-4))
param_scheduler = [
    dict(type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False),  # warm-up
    dict(type="MultiStepLR", begin=0, end=210, milestones=[170, 200], gamma=0.1, by_epoch=True),
]
default_hooks = dict(checkpoint=dict(save_best="coco/AP", rule="greater", max_keep_ckpts=1))

# UDP: unbiased encoding / decoding, sub-pixel accurate keypoints
codec = dict(type="UDPHeatmap", input_size=input_size, heatmap_size=(input_size[0] // 4, input_size[1] // 4),
             sigma=2)

model = dict(
    type="TopdownPoseEstimator",
    data_preprocessor=dict(type="PoseDataPreprocessor", mean=[123.675, 116.28, 103.53],
                           std=[58.395, 57.12, 57.375], bgr_to_rgb=True),
    backbone=dict(
        type="HRNet",
        in_channels=3,
        extra=dict(
            stage1=dict(num_modules=1, num_branches=1, block="BOTTLENECK", num_blocks=(4,), num_channels=(64,)),
            stage2=dict(num_modules=1, num_branches=2, block="BASIC", num_blocks=(4, 4), num_channels=(32, 64)),
            stage3=dict(num_modules=4, num_branches=3, block="BASIC", num_blocks=(4, 4, 4),
                        num_channels=(32, 64, 128)),
            stage4=dict(num_modules=3, num_branches=4, block="BASIC", num_blocks=(4, 4, 4, 4),
                        num_channels=(32, 64, 128, 256))),
    ),
    head=dict(type="HeatmapHead", in_channels=32, out_channels=7, deconv_out_channels=None,
              loss=dict(type="KeypointMSELoss", use_target_weight=True), decoder=codec),
    test_cfg=dict(flip_test=True, flip_mode="heatmap", shift_heatmap=False),
)

dataset_type = "CocoDataset"
data_mode = "topdown"
train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale", padding=1.25),
    dict(type="RandomFlip", direction="horizontal"),  # swaps the width points (metainfo)
    # any orientation under the microscope; box shift and scale make the model robust to the detector boxes
    dict(type="RandomBBoxTransform", shift_factor=0.1, scale_factor=(0.8, 1.2), rotate_factor=180, rotate_prob=0.8),
    dict(type="TopdownAffine", input_size=input_size, use_udp=True),
    dict(type="GenerateTarget", encoder=codec, use_dataset_keypoint_weights=True),  # width points weigh 2x
    dict(type="PackPoseInputs"),
]
val_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale", padding=1.25),
    dict(type="TopdownAffine", input_size=input_size, use_udp=True),
    dict(type="PackPoseInputs"),
]


def _dataset(split, pipeline, test_mode):
    return dict(type=dataset_type, data_root=data_root, data_mode=data_mode, metainfo=metainfo,
                ann_file=f"mmpose/{split}.json", data_prefix=dict(img="images/"), test_mode=test_mode,
                pipeline=pipeline)


train_dataloader = dict(batch_size=32, num_workers=4, persistent_workers=True,
                        sampler=dict(type="DefaultSampler", shuffle=True),
                        dataset=_dataset("train", train_pipeline, False))
val_dataloader = dict(batch_size=32, num_workers=4, persistent_workers=True, drop_last=False,
                      sampler=dict(type="DefaultSampler", shuffle=False, round_up=False),
                      dataset=_dataset("val", val_pipeline, True))
test_dataloader = dict(batch_size=32, num_workers=4, persistent_workers=True, drop_last=False,
                       sampler=dict(type="DefaultSampler", shuffle=False, round_up=False),
                       dataset=_dataset("test", val_pipeline, True))
val_evaluator = dict(type="CocoMetric", ann_file=data_root + "mmpose/val.json")
test_evaluator = dict(type="CocoMetric", ann_file=data_root + "mmpose/test.json")
