_base_ = ['./ultra_max_prealign_96x96_lite_eye_calibrated_repeat_weight_lr.py']

# Training-only consistency; keep the existing MLE/RLE/ADL and angle losses.
# Requires the *_eye_calibrated.json labels used by the base experiment.
model = dict(
    head=dict(loss_cfg=_base_.model.head.loss_cfg + [
        dict(
            name='loss_closed_eye_geometry',
            methods=[
                dict(
                    type='ClosedEyeGeometryLoss',
                    input_size=_base_.input_size,
                    eyelid_weight=0.2,
                    pupil_weight=0.1,
                    beta=0.05,
                    closure_tolerance=1e-3,
                    min_eye_width=1.0,
                    min_valid_pairs=6)
            ])
    ]))
