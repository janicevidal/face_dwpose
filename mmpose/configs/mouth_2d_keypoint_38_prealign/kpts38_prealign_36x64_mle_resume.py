_base_ = ['mmpose::_base_/default_runtime.py']

# common setting
num_keypoints = 38
input_size = (64, 36)

# runtime
max_epochs = 420
stage2_num_epochs = 100
base_lr = 4e-3
train_batch_size = 256
val_batch_size = 32

train_cfg = dict(max_epochs=max_epochs, val_interval=1)
randomness = dict(seed=21)

load_from = '/home/zhangxiaoshuai/Checkpoint/MouthLandmark/kpts38_prealign_36x64_mle/epoch_420.pth'

# optimizer
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=base_lr, weight_decay=0.),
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
        eta_min=base_lr * 0.001,
        begin=max_epochs // 2,
        end=max_epochs,
        T_max=max_epochs // 2,
        by_epoch=True,
        convert_to_iter_based=True),
]

# automatically scaling LR based on the actual training batch size
auto_scale_lr = dict(base_batch_size=512)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(type='RepGhostHook')
]

# codec settings
codec = dict(
    type='RegressionLabel',
    input_size=input_size)

norm_cfg = dict(type='BN', requires_grad=True)

enable_se = False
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
    ],
    embed_out_indice=[6],
)

# model settings
model = dict(
    type='TopdownPosePrealignEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        mean=[127.5, 127.5, 127.5],
        std=[128, 128, 128],
        bgr_to_rgb=False),
    backbone=dict(
        type='RepGhostNet',
        cfgs=cfgs_md2_middle['cfg'], 
        out_indices=cfgs_md2_middle['embed_out_indice'],
        width=0.8,
        block_shift=0,
        deploy=False,
        inject=False,
        init_cfg=dict(
            type='Pretrained',
            prefix='backbone.',
            checkpoint='/home/zhangxiaoshuai/Checkpoint/FacialLandmark181/_euler_kpts181_prealign/multitask_kpts181_prealign_128x128_mle_hybrid_mtcnn_norm_up/best_NME_epoch_363.pth'
        )
        ),
    head=dict(
        type='LiteMLEHead',
        in_channels=88,
        out_channels=num_keypoints,
        hidden_dims=32,
        input_size=codec['input_size'],
        in_featuremap_size=tuple([3, 4]),
        simcc_split_ratio=2.0,
        final_layer_kernel_size=1,
        loss_cfg=[dict(methods=[dict(type='MLECCLoss',
                                       use_target_weight=True,
                                       loss_weight=1.0
                                       )
                                ],
                       name='loss_mle',
                    ),
                    dict(methods=[dict(type='SmoothL1Loss',
                                       use_target_weight=False
                                       )
                                ],
                        name='loss_l1',
                    ),
                    dict(methods=[dict(type='RLELoss',
                                       use_target_weight=True,
                                       size_average=True, 
                                       residual=True,
                                       sigmoid=False,
                                       )
                                ],
                        name='loss_rle',
                    ),
                ],
        loss=None,
        decoder=codec,
        scale_norm=True,
        beta=10.),
    test_cfg=dict(flip_test=False, ))

# base dataset settings
dataset_type = 'InshotDatasetMouth38'
data_mode = 'topdown'
data_root = '/data/xiaoshuai/facial_landmark_181/train_0310/'

backend_args = dict(backend='local')

# pipelines
val_pipeline = [
    dict(type='LoadImage', backend_args=backend_args),
    dict(type='TopdownAlignMouth', 
         input_size=codec['input_size'], 
         point_set_types=['val'],
         jitter_prob=0.0,
         interpolation_method='linear',
         ),
    dict(type='PackPoseInputs')
]

train_pipeline = [
    dict(type='LoadImage', backend_args=backend_args),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomDirectionalMasking', 
         mask_prob=0.1, 
         a_min=0.1, 
         a_max=0.4,
         min_visible_keypoints_ratio=0.5),
    dict(type='TopdownAlignMouth', 
         input_size=codec['input_size'], 
         point_set_types = ['four'],
         point_set_weights = [1.0],
         max_tries=5,
         margin_ratio = 0.0,
         scale_range=(0.85, 1.1),
         rotation_range=(-15, 15),
         translation_params=(0, 1),
         jitter_prob=0.875
         ),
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

kpt181_to_38 = [(143, 0), (144, 1), (145, 2), (146, 3), (147, 4), (148, 5), (149, 6), (150, 7), (151, 8), (152, 9), (153, 10), (154, 11), 
                (155, 12), (156, 13), (157, 14), (158, 15), (159, 16), (160, 17), (161, 18), (162, 19), (163, 20), (164, 21), (165, 22), 
                (166, 23), (167, 24), (168, 25), (169, 26), (170, 27), (171, 28), (172, 29), (173, 30), (174, 31), (175, 32), (176, 33), 
                (177, 34), (178, 35), (179, 36), (180, 37)]

dataset_kpts181 = dict(
    type='RepeatDataset',
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file='annotations/train_181_annotations.json',
        data_prefix=dict(img='train/'),
        pipeline=[
            dict(
                type='KeypointConverter', num_keypoints=38, mapping=kpt181_to_38)],
    ),
    times=2
)

dataset_kpts235 = dict(
    type=dataset_type,
    data_root='/data/xiaoshuai/facial_landmark_181/train_0326/',
    data_mode=data_mode,
    ann_file='annotations/train_angles_annotations_181.json',
    data_prefix=dict(img='images/'),
    pipeline=[
        dict(
            type='KeypointConverter', num_keypoints=38, mapping=kpt181_to_38)
    ],
)

# data loaders
train_dataloader = dict(
    batch_size=train_batch_size,
    num_workers=10,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CombinedDataset',
        metainfo=dict(from_file='configs/_base_/datasets/inshot_mouth_38.py'),
        datasets=[dataset_kpts181, dataset_kpts235],
        pipeline=train_pipeline,
        test_mode=False,
    )
)

val_kpts181 = dict(
    type=dataset_type,
    data_root=data_root,
    data_mode=data_mode,
    ann_file='annotations/val_181_annotations.json',
    data_prefix=dict(img='val/'),
    pipeline=[
        dict(
            type='KeypointConverter', num_keypoints=38, mapping=kpt181_to_38)
    ],
)

val_kpts235 = dict(
    type=dataset_type,
    data_root='/data/xiaoshuai/facial_landmark_181/train_0326/',
    data_mode=data_mode,
    ann_file='annotations/val_angles_annotations_181.json',
    data_prefix=dict(img='val_images/'),
    pipeline=[
        dict(
            type='KeypointConverter', num_keypoints=38, mapping=kpt181_to_38)
    ],
)

val_dataloader = dict(
    batch_size=val_batch_size,
    # batch_size=1,
    num_workers=10,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='CombinedDataset',
        metainfo=dict(from_file='configs/_base_/datasets/inshot_mouth_38.py'),
        datasets=[val_kpts181, val_kpts235],
        pipeline=val_pipeline,
        test_mode=True,
    )
)

test_dataloader = dict(
    batch_size=32,
    num_workers=10,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='CombinedDataset',
        metainfo=dict(from_file='configs/_base_/datasets/inshot_mouth_38.py'),
        datasets=[val_kpts181, val_kpts235],
        pipeline=val_pipeline,
        test_mode=True,
    )
)

# hooks
default_hooks = dict(
    checkpoint=dict(
        save_best='NME', rule='less', max_keep_ckpts=3, interval=1))

# evaluators
val_evaluator = [dict(type='NME', norm_mode='keypoint_distance',)]
test_evaluator = val_evaluator

visualizer = dict(vis_backends=[
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
])