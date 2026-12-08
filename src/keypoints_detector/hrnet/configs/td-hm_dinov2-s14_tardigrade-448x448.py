# Stage B: the whole model fine-tuned, with layer-wise learning rate decay (the lower blocks of the backbone change
# least: lr x 0.75 per block down from the head, about 1e-5 at the patch embedding), drop path 0.1, AdamW, cosine.
# Start from the head of stage A:
#   python keypoints_detector/hrnet/train.py -c td-hm_dinov2-s14_tardigrade-448x448 --web --synthetic 300 \
#       --load_from keypoints_detector/hrnet/work_dirs/td-hm_dinov2-s14-frozen_tardigrade-448x448_web_synthetic/hrnet_best.pth
# If the GPU memory is short: -b 8, or freeze the first blocks (model.backbone.frozen_stages = 6).
_base_ = ["./_base_dinov2_s14_448.py"]

train_cfg = dict(max_epochs=210, val_interval=10)
optim_wrapper = dict(_delete_=True, type="AmpOptimWrapper",
                     optimizer=dict(type="AdamW", lr=5e-4, betas=(0.9, 0.999), weight_decay=0.05),
                     constructor="LayerDecayOptimWrapperConstructor",
                     paramwise_cfg=dict(num_layers=12, layer_decay_rate=0.75),
                     clip_grad=dict(max_norm=1.0, norm_type=2))
param_scheduler = [
    dict(type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False),
    dict(type="CosineAnnealingLR", begin=0, end=210, T_max=210, eta_min=1e-6, by_epoch=True),
]
