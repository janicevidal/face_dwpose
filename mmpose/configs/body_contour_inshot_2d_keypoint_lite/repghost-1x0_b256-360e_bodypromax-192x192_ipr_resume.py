_base_ = ['mmpose::_base_/default_runtime.py']

# runtime
max_epochs = 360
base_lr = 4e-3

train_cfg = dict(max_epochs=max_epochs, val_interval=1)
randomness = dict(seed=21)

num_keypoints = 73
train_batch_size = 256
val_batch_size = 32

load_from = '/home/zhangxiaoshuai/Checkpoint/BodyContour/repghost-1x0_b256-360e_bodypromax-192x192_ipr/best_AUC_epoch_360.pth'

# optimizer
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=base_lr, weight_decay=0.1),
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(
        norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True))

# learning rate
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=1000),
    dict(
        type='CosineAnnealingLR',
        eta_min=base_lr * 0.05,
        begin=10,
        end=max_epochs,
        T_max=max_epochs-10,
        by_epoch=True,
        convert_to_iter_based=True),
]

# automatically scaling LR based on the actual training batch size
auto_scale_lr = dict(base_batch_size=512)

# codec settings
codec = dict(
    type='SimCCPlusLabel',
    input_size=(192, 192),
    sigma=(4.9, 4.9),
    simcc_split_ratio=2.0,
    normalize=False,
    use_dark=False)

enable_se = True
cfgs_md2_middle = dict(
    cfg = [
        # k, t, c, SE, s
        # stage1
        [[3, 8, 16, 0, 1]],
        # stage2
        [[3, 24, 24, 0, 2]],
        [[3, 36, 24, 0, 1]],
        # stage3
        [[5, 36, 40, 0.25 if enable_se else 0, 2]],
        [[5, 60, 40, 0.25 if enable_se else 0, 1]],
        # stage4
        [[3, 120, 80, 0, 2]],
        [
            [3, 100, 80, 0, 1],
            [3, 120, 80, 0, 1],
            [3, 120, 80, 0, 1],
            [3, 240, 112, 0.25 if enable_se else 0, 1],
            [3, 336, 112, 0.25 if enable_se else 0, 1],
        ],
        # stage5
        [[5, 336, 160, 0.25 if enable_se else 0, 2]],
        [
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
        ],
    ],
    embed_out_indice=[6, 8],
)

# model settings
model = dict(
    type='TopdownPoseEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True),
    backbone=dict(
        type='RepGhostNet',
        cfgs=cfgs_md2_middle['cfg'], 
        out_indices=cfgs_md2_middle['embed_out_indice'],
        width=1.0,
        out_channels=192,
        block_shift=0,
        out_feat_chs=[112, 160],
        deploy=False,
        # deploy=True,
        init_cfg=dict(
            type='Pretrained',
            prefix='backbone.',
            checkpoint='/home/zhangxiaoshuai/Checkpoint/BodyContour/repghost-1x0_b256-360e_bodypro-192x192_thrid/epoch_360.pth'
        )
        ),
    head=dict(
        type='LiteCCIntegralHead',
        # type='BodyLiteCCIntegralHead',
        in_channels=192,
        out_channels=num_keypoints,
        hidden_dims=144,
        input_size=codec['input_size'],
        in_featuremap_size=tuple([s // 16 for s in codec['input_size']]),
        simcc_split_ratio=codec['simcc_split_ratio'],
        final_layer_kernel_size=1,
        loss_cfg=[dict(methods=[dict(type='KLDiscretLoss',
                                       use_target_weight=True,
                                       beta=10.,
                                       label_softmax=True
                                       )
                                ],
                       name='loss_simc',
                    ),
                    dict(methods=[dict(type='SmoothL1Loss',
                                       use_target_weight=True
                                       )
                                ],
                        name='loss_l1',
                    ),
                    dict(methods=[dict(type='BoneLoss',
                                       joint_parents=[
                                            62, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 
                                            20, 21, 22, 23, 24, 25, 25, 27, 28, 29,
                                            30, 31, 32, 33, 34, 37, 35, 37, 38, 39,
                                            40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
                                            50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
                                            60, 61, 67, 67, 67, 67, 15, 72, 72, 72, 72, 47
                                        ],
                                       use_target_weight=True,
                                       loss_weight=2.0
                                       )
                                ],
                        name='loss_bone',
                    ),
                    dict(methods=[dict(type='RLELoss',
                                       use_target_weight=True,
                                       size_average=True, 
                                       residual=True
                                       )
                                ],
                        name='loss_rle',
                    ),
                ],
        loss=None,
        decoder=codec,
        with_rle=True,
        scale_norm=True,
        beta=10.),
    test_cfg=dict(flip_test=True, ))

# base dataset settings
dataset_type = 'InshotBodyDataset'
data_mode = 'topdown'
data_root = '/data/xiaoshuai/body_keypoint/'

backend_args = dict(backend='local')

# pipelines
val_pipeline = [
    dict(type='LoadImage', backend_args=backend_args),
    dict(type='GetBBoxCenterScale', padding=1.2),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='PackPoseInputs')
]

train_pipeline = [
    dict(type='LoadImage', backend_args=backend_args),
    dict(type='GetBBoxCenterScale', padding=1.2),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomHalfBody'),
    dict(
        type='RandomBBoxTransform',
        shift_factor=0.,
        scale_factor=[0.85, 1.15],
        rotate_factor=30),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='mmdet.YOLOXHSVRandomAug'),
    dict(
        type='Albumentation',
        transforms=[
            dict(type='Blur', p=0.1),
            dict(type='MedianBlur', p=0.1),
            dict(
                type='CoarseDropout',
                max_holes=1,
                max_height=0.4,
                max_width=0.4,
                min_holes=1,
                min_height=0.2,
                min_width=0.2,
                p=0.5),
        ]),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]

dataset_body = dict(
    type=dataset_type,
    data_root=data_root,
    data_mode=data_mode,
    ann_file='train_annotations_ok.json',
    data_prefix=dict(img='trainimages_ok/'),
)

dataset_bodypro = dict(
    type='RepeatDataset',
    dataset=dict(
        type=dataset_type,
        data_root='/data/xiaoshuai/body_keypoint_train/train_0610/train/',
        data_mode=data_mode,
        ann_file='annotations/train_annotations.json',
        data_prefix=dict(img='images/'),
        pipeline=[],
    ),
    times=2
)

dataset_bodypromax = dict(
    type='RepeatDataset',
    dataset=dict(
        type=dataset_type,
        data_root='/data/xiaoshuai/body_keypoint_train/train_0713/train/',
        data_mode=data_mode,
        ann_file='annotations/train_annotations.json',
        data_prefix=dict(img='images/'),
        pipeline=[],
    ),
    times=2
)

# data loaders
train_dataloader = dict(
    batch_size=train_batch_size,
    num_workers=10,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CombinedDataset',
        metainfo=dict(from_file='configs/_base_/datasets/inshot_body_contour.py'),
        datasets=[dataset_body, dataset_bodypro, dataset_bodypromax],
        pipeline=train_pipeline,
        test_mode=False,
    )
)

val_body = dict(
    type=dataset_type,
    data_root=data_root,
    data_mode=data_mode,
    ann_file='val_annotations_ok.json',
    data_prefix=dict(img='testimages_ok/'),
)

val_bodypro = dict(
    type=dataset_type,
    data_root='/data/xiaoshuai/body_keypoint_train/train_0610/val/',
    data_mode=data_mode,
    ann_file='annotations/val_annotations.json',
    data_prefix=dict(img='images/'),
)

val_dataloader = dict(
    batch_size=val_batch_size,
    num_workers=10,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='CombinedDataset',
        metainfo=dict(from_file='configs/_base_/datasets/inshot_body_contour.py'),
        datasets=[val_body, val_bodypro],
        pipeline=val_pipeline,
        test_mode=True,
    )
)

test_dataloader = val_dataloader

# hooks
default_hooks = dict(
    checkpoint=dict(save_best='AUC', rule='greater', max_keep_ckpts=3, interval=1))

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
   dict(type='RepGhostHook')
]

# evaluators
val_evaluator = [
    dict(type='PCKAccuracy', thr=0.1),
    dict(type='AUC'),
    dict(type='EPE')
]
test_evaluator = val_evaluator

visualizer = dict(vis_backends=[
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
])

work_dir='/home/zhangxiaoshuai/Checkpoint/BodyContour/repghost-1x0_b256-360e_bodypromax-192x192_ipr_resume'
