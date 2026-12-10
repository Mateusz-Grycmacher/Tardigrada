# DINOv2 ViT-S/14 with 4 registers (cleaner patch features) + a DPT neck that fuses blocks 3, 6, 9 and 12
# (keypoints_detector/dinov2/neck.py) into one 128 x 128 map, then a 3x3 conv and the 1x1 to the 7 heatmaps.
# The rest (crop 448, codec, augmentation, data) as _base_dinov2_s14_448.py.
_base_ = ["./_base_dinov2_s14_448.py"]
custom_imports = dict(imports=["keypoints_detector.dinov2.backbone", "keypoints_detector.dinov2.neck"],
                      allow_failed_imports=False)

model = dict(
    backbone=dict(registers=4, out_indices=(2, 5, 8, 11), drop_path_rate=0.2),
    neck=dict(type="DPTNeck", in_channels=384, reassemble_channels=(48, 96, 192, 384), scales=(2, 1, 0.5, 0.25),
              channels=96),
    head=dict(type="Float32HeatmapHead", in_channels=96, deconv_out_channels=None, deconv_kernel_sizes=None, conv_out_channels=(96,),
              conv_kernel_sizes=(3,)),
)
