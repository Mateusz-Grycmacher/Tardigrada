# Stage B2: the whole model, after stage A2. Stage B (lr 5e-4, decay 0.75, 100 epochs) peaked at epoch 30 while the
# learning rate was still high, then overfitted: a shorter cosine, half the learning rate, a stronger layer-wise
# decay (the lower blocks, the most general features, change less) and drop path 0.2. B2 itself peaked at epoch 15 of
# 40 (val AP 0.660) and overfitted after it: 25 epochs, so the low end of the cosine falls near the peak.
#   python keypoints_detector/hrnet/train.py -c td-hm_dinov2-s14reg-dpt_tardigrade-448x448 \
#       --web --synthetic 600 --heter_repeat 4 --load_from <stage A2 work dir>/hrnet_best.pth
_base_ = ["./_base_dinov2_s14reg_dpt_448.py"]

train_cfg = dict(max_epochs=25, val_interval=5)
optim_wrapper = dict(_delete_=True, type="AmpOptimWrapper", dtype="bfloat16",  # fp16 overflowed (NaN) in epoch 1-4
                     optimizer=dict(type="AdamW", lr=2.5e-4, betas=(0.9, 0.999), weight_decay=0.05),
                     constructor="LayerDecayOptimWrapperConstructor",
                     paramwise_cfg=dict(num_layers=12, layer_decay_rate=0.65),
                     clip_grad=dict(max_norm=1.0, norm_type=2))
param_scheduler = [
    dict(type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False),
    dict(type="CosineAnnealingLR", begin=0, end=25, T_max=25, eta_min=1e-6, by_epoch=True),
]
