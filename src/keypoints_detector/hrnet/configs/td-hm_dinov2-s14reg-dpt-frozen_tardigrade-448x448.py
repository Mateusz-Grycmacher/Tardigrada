# Stage A2: the backbone (with registers) frozen, the DPT neck and the head trained (stage A peaked at epoch 30).
#   python keypoints_detector/hrnet/train.py -c td-hm_dinov2-s14reg-dpt-frozen_tardigrade-448x448 \
#       --web --synthetic 600 --heter_repeat 4
_base_ = ["./_base_dinov2_s14reg_dpt_448.py"]
model = dict(backbone=dict(frozen_stages=12, drop_path_rate=0.0))

train_cfg = dict(max_epochs=30, val_interval=5)
optim_wrapper = dict(_delete_=True, type="AmpOptimWrapper", dtype="bfloat16",  # fp16 overflowed (NaN) in epoch 1-4
                     optimizer=dict(type="AdamW", lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01),
                     clip_grad=dict(max_norm=1.0, norm_type=2))
param_scheduler = [
    dict(type="LinearLR", begin=0, end=300, start_factor=0.001, by_epoch=False),
    dict(type="CosineAnnealingLR", begin=0, end=30, T_max=30, eta_min=1e-5, by_epoch=True),
]
