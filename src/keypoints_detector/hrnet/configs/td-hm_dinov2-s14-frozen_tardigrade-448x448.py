# Stage A: the DINOv2 backbone frozen, only the heatmap head trained - how good are the features alone (quick).
#   python keypoints_detector/hrnet/train.py -c td-hm_dinov2-s14-frozen_tardigrade-448x448 --web --synthetic 300
_base_ = ["./_base_dinov2_s14_448.py"]
model = dict(backbone=dict(frozen_stages=12, drop_path_rate=0.0))

train_cfg = dict(max_epochs=50, val_interval=5)
optim_wrapper = dict(_delete_=True, type="AmpOptimWrapper",
                     optimizer=dict(type="AdamW", lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01))
param_scheduler = [
    dict(type="LinearLR", begin=0, end=300, start_factor=0.001, by_epoch=False),
    dict(type="CosineAnnealingLR", begin=0, end=50, T_max=50, eta_min=1e-5, by_epoch=True),
]
