# Copyright (c) OpenMMLab. All rights reserved.
from .associative_embedding import AssociativeEmbedding
from .decoupled_heatmap import DecoupledHeatmap
from .image_pose_lifting import ImagePoseLifting
from .integral_regression_label import IntegralRegressionLabel
from .megvii_heatmap import MegviiHeatmap
from .msra_heatmap import MSRAHeatmap
from .regression_label import RegressionLabel
from .regression_label_with_angles import RegressionLabelWithAngles
from .regression_label_with_angles_hybrid import RegressionLabelWithAnglesHybrid
from .simcc_label import SimCCLabel
from .simcc_plus_label import SimCCPlusLabel
from .simcc_plus_body_label import SimCCPlusBodyLabel
from .spr import SPR
from .udp_heatmap import UDPHeatmap
from .video_pose_lifting import VideoPoseLifting

__all__ = [
    'MSRAHeatmap', 'MegviiHeatmap', 'UDPHeatmap', 'RegressionLabel',
    'SimCCLabel', 'IntegralRegressionLabel', 'AssociativeEmbedding', 'SPR',
    'DecoupledHeatmap', 'VideoPoseLifting', 'ImagePoseLifting', 'SimCCPlusLabel', 'RegressionLabelWithAngles', 'RegressionLabelWithAnglesHybrid', 'SimCCPlusBodyLabel'
]
