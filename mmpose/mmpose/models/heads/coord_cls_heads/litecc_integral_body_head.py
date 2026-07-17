# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Sequence, Tuple, Union

import torch
from mmengine.structures import PixelData
from torch import Tensor, nn

from mmpose.models.backbones.blocks import OREPA_1x1
from mmpose.evaluation.functional import simcc_pck_accuracy
from mmpose.models.utils.rtmcc_block import ScaleNorm
from mmpose.models.utils.tta import flip_coordinates
from mmpose.registry import KEYPOINT_CODECS, MODELS
from mmpose.utils.tensor_utils import to_numpy
from mmpose.utils.typing import (ConfigType, InstanceList, OptConfigType,
                                 OptSampleList)
from ..base_head import BaseHead

OptIntSeq = Optional[Sequence[int]]


@MODELS.register_module()
class BodyLiteCCIntegralHead(BaseHead):
    """
    Args:
        in_channels (int | sequence[int]): Number of channels in the input
            feature map.
        out_channels (int): Number of channels in the output heatmap.
        input_size (tuple): Size of input image in shape [w, h].
        in_featuremap_size (int | sequence[int]): Size of input feature map.
        simcc_split_ratio (float): Split ratio of pixels.
            Default: 2.0.
        final_layer_kernel_size (int): Kernel size of the convolutional layer.
            Default: 1.
        loss (Config): Config of the keypoint loss. Defaults to use
            :class:`KLDiscretLoss`
        decoder (Config, optional): The decoder config that controls decoding
            keypoint coordinates from the network output. Defaults to ``None``
        init_cfg (Config, optional): Config to control the initialization. See
            :attr:`default_init_cfg` for default settings
        out_sigma (bool): Predict the sigma (the viriance of the joint
            location) together with the joint location. Default: False
    """    
    def __init__(
        self,
        in_channels: Union[int, Sequence[int]],
        out_channels: int,
        hidden_dims:int,
        input_size: Tuple[int, int],
        in_featuremap_size: Tuple[int, int],
        simcc_split_ratio: float = 2.0,
        final_layer_kernel_size: int = 1,
        loss: ConfigType = dict(type='KLDiscretLoss', use_target_weight=True),
        decoder: OptConfigType = None,
        init_cfg: OptConfigType = None,
        with_rle: bool = False,
        with_debias: bool = False,
        norm_debias: bool = False,
        scale_norm: bool = False,
        rep_conv1x1: bool = False,
        beta: float = 1.0,
        loss_cfg: OptConfigType = None,
    ):

        if init_cfg is None:
            init_cfg = self.default_init_cfg

        super().__init__(init_cfg)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_size = input_size
        self.in_featuremap_size = in_featuremap_size
        self.simcc_split_ratio = simcc_split_ratio
        self.with_rle = with_rle
        self.with_debias = with_debias
        self.norm_debias = norm_debias
        self.scale_norm = scale_norm
        self.beta = beta

        self.loss_fun = loss
        self.loss_cfg = loss_cfg   
        self.multi_losses = nn.ModuleDict()
        if self.loss_cfg is not None:  
            for item_loc in loss_cfg:
                loss_name = item_loc.name
                
                for item_loss in item_loc.methods:
                    self.multi_losses[loss_name] = MODELS.build(item_loss)
        else:
            self.loss_module = MODELS.build(loss)
            
        if decoder is not None:
            self.decoder = KEYPOINT_CODECS.build(decoder)
        else:
            self.decoder = None

        if isinstance(in_channels, (tuple, list)):
            raise ValueError(
                f'{self.__class__.__name__} does not support selecting '
                'multiple input features.')

        # Define SimCC layers
        self.flatten_dims = self.in_featuremap_size[0] * self.in_featuremap_size[1]
        
        if rep_conv1x1:
            self.final_layer = OREPA_1x1(in_channels, out_channels, kernel_size=1, deploy=False)
        else:
            self.final_layer = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=final_layer_kernel_size,
                stride=1,
                padding=final_layer_kernel_size // 2)

        if scale_norm:
            self.norm = ScaleNorm(self.flatten_dims)

        W = int(self.input_size[0] * self.simcc_split_ratio)
        H = int(self.input_size[1] * self.simcc_split_ratio)
        
        if hidden_dims == self.flatten_dims:
            self.mlp = nn.Identity()
        else:
            self.mlp = nn.Linear(self.flatten_dims, hidden_dims, bias=False)
        
        self.cls_x = nn.Linear(hidden_dims , W, bias=False)
        self.cls_y = nn.Linear(hidden_dims , H, bias=False)
        
        self.linspace_x = torch.arange(0.0, 1.0 * W, 1) / W
        self.linspace_y = torch.arange(0.0, 1.0 * H, 1) / H

        self.linspace_x = nn.Parameter(self.linspace_x, requires_grad=False)
        self.linspace_y = nn.Parameter(self.linspace_y, requires_grad=False)
        
        if with_rle:
            self.avg = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(in_channels, out_channels * 2)

    def forward(self, feats: Tuple[Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Forward the network.

        The input is the featuremap extracted by backbone and the
        output is the simcc representation.

        Args:
            feats (Tuple[Tensor]): Multi scale feature maps.

        Returns:
            pred_x (Tensor): 1d representation of x.
            pred_y (Tensor): 1d representation of y.
        """
        x = feats[-1]
        feats = self.final_layer(x)  # -> B, K, H, W
        
        feats = feats.reshape(feats.size(0), feats.size(1), self.flatten_dims)
        
        if self.scale_norm:
            feats = self.norm(feats)
        
        feats = self.mlp(feats)  # -> B, K, hidden

        pred_x = self.cls_x(feats)
        pred_y = self.cls_y(feats)
        
        pred_x_sfm = (self.beta * pred_x).softmax(dim=-1)
        pred_y_sfm = (self.beta * pred_y).softmax(dim=-1)
        # pred_x_sfm = pred_x.softmax(dim=-1)
        # pred_y_sfm = pred_y.softmax(dim=-1)
        
        simc_pred_x = torch.sum(pred_x_sfm * self.linspace_x, dim=-1).unsqueeze(-1)
        simc_pred_y = torch.sum(pred_y_sfm * self.linspace_y, dim=-1).unsqueeze(-1)
        
        # https://zhuanlan.zhihu.com/p/563022818
        if self.with_debias:
            if self.norm_debias:
                C_x = pred_x_sfm.exp().sum(dim=2).unsqueeze(-1)
                C_y = pred_x_sfm.exp().sum(dim=2).unsqueeze(-1)
            else:
                C_x = pred_x.exp().sum(dim=2).unsqueeze(-1)
                C_y = pred_y.exp().sum(dim=2).unsqueeze(-1)
                
            simc_pred_x = C_x / (C_x - 1) * (simc_pred_x - 1 / (2 * C_x))
            simc_pred_y = C_y / (C_y - 1) * (simc_pred_y - 1 / (2 * C_y))
        
        simc_pred = torch.cat([simc_pred_x, simc_pred_y], dim=-1)
        
        if self.with_rle: # rle            
            global_feature = self.avg(x).reshape(-1, self.in_channels)
            sigma = self.fc(global_feature).reshape(-1, self.out_channels, 2) 
            
            if torch.onnx.is_in_onnx_export():
                sigma = sigma.sigmoid()    # (B, K, 2)
                s_axis = 1 - torch.exp(-0.2 / (sigma + 1e-9))  # (B, K, 2)
                score = (s_axis[..., 0] + s_axis[..., 1]) / 2  # (B, K)
            
                return simc_pred, score
            else:
                return simc_pred, sigma, pred_x, pred_y
            
        return simc_pred, torch.zeros(1, 1), pred_x, pred_y

    # def predict(self,
    #             feats: Tuple[Tensor],
    #             batch_data_samples: OptSampleList,
    #             test_cfg: ConfigType = {}) -> InstanceList:
    #     """Predict results from features.

    #     Args:
    #         feats (Tuple[Tensor] | List[Tuple[Tensor]]): The multi-stage
    #             features (or multiple multi-stage features in TTA)
    #         batch_data_samples (List[:obj:`PoseDataSample`]): The batch
    #             data samples
    #         test_cfg (dict): The runtime config for testing process. Defaults
    #             to {}

    #     Returns:
    #         Union[InstanceList | Tuple[InstanceList | PixelDataList]]: If
    #         ``test_cfg['output_heatmap']==True``, return both pose and heatmap
    #         prediction; otherwise only return the pose prediction.

    #         The pose prediction is a list of ``InstanceData``, each contains
    #         the following fields:

    #             - keypoints (np.ndarray): predicted keypoint coordinates in
    #                 shape (num_instances, K, D) where K is the keypoint number
    #                 and D is the keypoint dimension
    #             - keypoint_scores (np.ndarray): predicted keypoint scores in
    #                 shape (num_instances, K)

    #         The heatmap prediction is a list of ``PixelData``, each contains
    #         the following fields:

    #             - heatmaps (Tensor): The predicted heatmaps in shape (K, h, w)
    #     """

    #     if test_cfg.get('flip_test', False):
    #         # TTA: flip test -> feats = [orig, flipped]
    #         assert isinstance(feats, list) and len(feats) == 2
    #         flip_indices = batch_data_samples[0].metainfo['flip_indices']
    #         input_size = batch_data_samples[0].metainfo['input_size']
    #         _feats, _feats_flip = feats

    #         _batch_coords, _batch_sigmas, _, _ = self.forward(_feats)
    #         _batch = torch.concat([_batch_coords, _batch_sigmas], dim=-1)
    #         _batch[..., 2:] = _batch[..., 2:].sigmoid()

    #         _batch_coords_flip, _batch_sigmas_flip, _, _ = self.forward(_feats_flip)
    #         _batch_flip = torch.concat([_batch_coords_flip, _batch_sigmas_flip], dim=-1)
            
    #         _batch_flip = flip_coordinates(
    #             _batch_flip,
    #             flip_indices=flip_indices,
    #             shift_coords=test_cfg.get('shift_coords', True),
    #             input_size=input_size)
            
    #         _batch_flip[..., 2:] = _batch_flip[..., 2:].sigmoid()
            
    #         batch_results = (_batch + _batch_flip) * 0.5
    #     else:
    #         batch_coords, batch_sigmas, _, _ = self.forward(feats)  # (B, K, D)
    #         batch_results = torch.concat([batch_coords, batch_sigmas], dim=-1)
    #         batch_results[..., 2:] = batch_results[..., 2:].sigmoid()

    #     batch_results.unsqueeze_(dim=1)  # (B, N, K, D)
    #     preds = self.decode(batch_results)

    #     return preds
    
    def predict(self,
            feats: Tuple[Tensor],
            batch_data_samples: OptSampleList,
            test_cfg: ConfigType = {}) -> InstanceList:
        """Predict results from features."""
        
        # 定义计算置信度分数的函数，移植自 Poseur 的 get_p
        def compute_keypoint_scores(sigma: Tensor, a: float = 0.2, scale: float = 1.0) -> Tensor:
            """Compute confidence scores from sigma parameters.
            
            Args:
                sigma (Tensor): Shape (B, K, 2), predicted scale parameters (already sigmoided to (0,1))
                a (float): Interval half-width, default 0.2
                scale (float): Scaling factor, default 0.7
            Returns:
                Tensor: Confidence scores of shape (B, K, 1)
            """
            # s_axis = 1 - exp(-a / sigma)
            s_axis = 1 - torch.exp(-a / (sigma + 1e-9))  # (B, K, 2)
            # Merge x and y: s = s_x * s_y
            # s = s_axis[..., 0] * s_axis[..., 1]  # (B, K)
            s = (s_axis[..., 0] + s_axis[..., 1]) / 2  # (B, K)
            s = s.unsqueeze(-1)  # (B, K, 1)
            return s * scale

        if test_cfg.get('flip_test', False):
            # TTA: flip test -> feats = [orig, flipped]
            assert isinstance(feats, list) and len(feats) == 2
            flip_indices = batch_data_samples[0].metainfo['flip_indices']
            input_size = batch_data_samples[0].metainfo['input_size']
            _feats, _feats_flip = feats

            # Forward original
            batch_coords, batch_sigmas, _, _ = self.forward(_feats)
            batch_sigmas = batch_sigmas.sigmoid()    # (B, K, 2)
            batch_scores = compute_keypoint_scores(batch_sigmas)  # (B, K, 1)
            batch_results = torch.cat([batch_coords, batch_sigmas, batch_scores], dim=-1)  # (B, K, 2+2+1=5)

            # Forward flipped
            batch_coords_flip, batch_sigmas_flip, _, _ = self.forward(_feats_flip)
            batch_sigmas_flip = batch_sigmas_flip.sigmoid()
            batch_scores_flip = compute_keypoint_scores(batch_sigmas_flip)
            batch_results_flip = torch.cat([batch_coords_flip, batch_sigmas_flip, batch_scores_flip], dim=-1)

            # Flip coordinates and reorder keypoints
            batch_results_flip = flip_coordinates(
                batch_results_flip,
                flip_indices=flip_indices,
                shift_coords=test_cfg.get('shift_coords', True),
                input_size=input_size)

            # 融合：坐标用置信度的5次方加权平均，分数取平均（Poseur type2）
            p = batch_results_flip[..., 4:5]      # (B, K, 1) 置信度分数
            p_orig = batch_results[..., 4:5]
            # 避免除以零
            weight_orig = p_orig ** 5
            weight_flip = p ** 5
            sum_weight = weight_orig + weight_flip + 1e-10
            # 坐标加权平均 (前两维为 x, y)
            coord_orig = batch_results[..., :2]
            coord_flip = batch_results_flip[..., :2]
            fused_coord = (coord_orig * weight_orig + coord_flip * weight_flip) / sum_weight
            # sigma 取平均（或也可加权，但简单平均即可）
            fused_sigma = (batch_results[..., 2:4] + batch_results_flip[..., 2:4]) / 2.0
            # 最终置信度分数取平均
            fused_score = (p_orig + p) / 2.0

            batch_results = torch.cat([fused_coord, fused_sigma, fused_score], dim=-1)  # (B, K, 5)
        else:
            batch_coords, batch_sigmas, _, _ = self.forward(feats)
            batch_sigmas = batch_sigmas.sigmoid()
            batch_scores = compute_keypoint_scores(batch_sigmas)
            batch_results = torch.cat([batch_coords, batch_sigmas, batch_scores], dim=-1)

        # 增加 batch 维度以兼容 decode 函数
        batch_results = batch_results.unsqueeze(1)  # (B, N, K, 5)
        preds = self.decode(batch_results)
        return preds

    def loss(
        self,
        feats: Tuple[Tensor],
        batch_data_samples: OptSampleList,
        train_cfg: OptConfigType = {},
    ) -> dict:
        """Calculate losses from a batch of inputs and data samples."""
        
        coords, sigmas, pred_x, pred_y = self.forward(feats)

        gt_x = torch.cat([
            d.gt_instance_labels.keypoint_x_labels for d in batch_data_samples
        ],
                         dim=0)
        gt_y = torch.cat([
            d.gt_instance_labels.keypoint_y_labels for d in batch_data_samples
        ],
                         dim=0)
        keypoint_weights = torch.cat(
            [
                d.gt_instance_labels.keypoint_weights
                for d in batch_data_samples
            ],
            dim=0,
        )

        pred_simcc = (pred_x, pred_y)
        gt_simcc = (gt_x, gt_y)

        # calculate losses
        losses = dict()
        if self.loss_fun is not None:        
            loss = self.loss_module(pred_simcc, gt_simcc, keypoint_weights)
            losses.update(loss_kpt=loss)
        
        if self.loss_cfg is not None:
            gt = torch.cat([
                d.gt_instance_labels.keypoint_labels for d in batch_data_samples
            ],
                            dim=0)
            
            all_keys = self.multi_losses.keys()
    
            if 'loss_l1' in all_keys:
                loss_name = 'loss_l1'
                losses[loss_name] = self.multi_losses[loss_name](coords, gt, keypoint_weights)
            
            if 'loss_adl' in all_keys:
                loss_name = 'loss_adl'
                losses[loss_name] = self.multi_losses[loss_name](coords, gt, keypoint_weights)
            
            if 'loss_rle' in all_keys:
                loss_name = 'loss_rle'
                losses[loss_name] = self.multi_losses[loss_name](coords, sigmas, gt, keypoint_weights)
            
            if 'loss_arle' in all_keys:
                loss_name = 'loss_arle'
                losses[loss_name] = self.multi_losses[loss_name](coords, sigmas, gt, keypoint_weights)
            
            if 'loss_simc' in all_keys:
                loss_name = 'loss_simc'
                losses[loss_name] = self.multi_losses[loss_name](pred_simcc, gt_simcc, keypoint_weights)
            
            if 'loss_bone' in all_keys:
                loss_name = 'loss_bone'
                losses[loss_name] = self.multi_losses[loss_name](coords, gt, keypoint_weights)

        # calculate accuracy
        _, avg_acc, _ = simcc_pck_accuracy(
            output=to_numpy(pred_simcc),
            target=to_numpy(gt_simcc),
            simcc_split_ratio=self.simcc_split_ratio,
            mask=to_numpy(keypoint_weights) > 0,
        )

        acc_pose = torch.tensor(avg_acc, device=gt_x.device)
        losses.update(acc_pose=acc_pose)

        return losses

    @property
    def default_init_cfg(self):
        init_cfg = [
            dict(type='Normal', layer=['Conv2d'], std=0.001),
            dict(type='Constant', layer='BatchNorm2d', val=1),
            dict(type='Normal', layer=['Linear'], std=0.01, bias=0),
        ]
        return init_cfg
