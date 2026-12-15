# Copyright (c) OpenMMLab. All rights reserved.
import math

import torch
import torch.nn.functional as F
from torch import nn

from mmpose.registry import MODELS


@MODELS.register_module()
class ClosedEyeGeometryLoss(nn.Module):
    """Closed-eye consistency for the calibrated 235-landmark protocol.

    This training-only loss infers closure from coincident *target* eyelid
    pairs, independently for each eye. It does not classify predicted eyes.
    Ordinary coordinate losses must still supervise absolute positions.

    Args:
        input_size (tuple[int, int]): Crop size (width, height). Predictions
            and targets must be coordinates divided by this size.
        eyelid_weight (float): Weight for opposing eyelid pair consistency.
            Defaults to 0.2.
        pupil_weight (float): Weight for collapsing pupil center/ring points
            to the predicted central eyelid pair's midpoint. Defaults to 0.1.
        beta (float): Smooth L1 transition in units of the wider valid GT
            eye width. Defaults to 0.05.
        closure_tolerance (float): Maximum valid GT pair distance in crop
            pixels. This is a numerical equality tolerance for calibrated
            labels, not an EAR threshold. Defaults to 1e-3.
        min_eye_width (float): Minimum valid corner distance in crop pixels.
            Also used as the reference scale floor. Defaults to 1.0.
        min_valid_pairs (int): Minimum number of valid eyelid pairs needed
            to infer closure, out of eleven per eye. Defaults to 6.

    Invalid points are excluded using target validity weights and finite,
    in-crop target coordinates. Pupil constraints additionally require valid
    central eyelid targets and agreement with their calibrated center.
    Terms are averaged over valid points, then contributing closed eyes.
    Landmark weighting used by other losses is intentionally not reapplied.
    """

    def __init__(self,
                 input_size,
                 eyelid_weight=0.2,
                 pupil_weight=0.1,
                 beta=0.05,
                 closure_tolerance=1e-3,
                 min_eye_width=1.0,
                 min_valid_pairs=6):
        super().__init__()
        if (len(input_size) != 2
                or any(not math.isfinite(v) or v <= 1 for v in input_size)):
            raise ValueError('input_size must contain width and height > 1.')
        for name, value in [('eyelid_weight', eyelid_weight),
                            ('pupil_weight', pupil_weight),
                            ('closure_tolerance', closure_tolerance)]:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and non-negative.')
        for name, value in [('beta', beta), ('min_eye_width', min_eye_width)]:
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if (not isinstance(min_valid_pairs, int)
                or isinstance(min_valid_pairs, bool)
                or not 1 <= min_valid_pairs <= 11):
            raise ValueError('min_valid_pairs must be an integer in [1, 11].')

        self.input_size = tuple(input_size)
        self.eyelid_weight = eyelid_weight
        self.pupil_weight = pupil_weight
        self.beta = beta
        self.closure_tolerance = closure_tolerance
        self.min_eye_width = min_eye_width
        self.min_valid_pairs = min_valid_pairs

        # Zero-based indices, image-left eye first. Keep these consistent with
        # dataset/calibrate_eye_landmarks.py, including reversed lower lids.
        indices = dict(
            upper=[list(range(78, 89)),
                   list(range(102, 113))],
            lower=[list(range(100, 89, -1)),
                   list(range(124, 113, -1))],
            corners=[[77, 89], [101, 113]],
            pupil=[[201] + list(range(203, 219)),
                   [202] + list(range(219, 235))])
        for name, value in indices.items():
            self.register_buffer(
                name, torch.tensor(value, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def _get_masks(self, target, target_weight, pixel_size):
        valid = ((target_weight > 0) & torch.isfinite(target).all(dim=-1)
                 & ((target >= 0) & (target <= pixel_size - 1)).all(dim=-1))
        target = torch.where(
            valid.unsqueeze(-1), target, torch.zeros_like(target))
        pair_valid = valid[:, self.upper] & valid[:, self.lower]
        pair_gap = (target[:, self.upper] - target[:, self.lower]).norm(dim=-1)

        corners = target[:, self.corners]
        widths = (corners[:, :, 0] - corners[:, :, 1]).norm(dim=-1)
        width_valid = (
            valid[:, self.corners].all(dim=-1)
            & (widths >= self.min_eye_width))
        closed = (
            width_valid
            & (pair_valid.sum(dim=-1) >= self.min_valid_pairs)
            & ((pair_gap <= self.closure_tolerance)
               | ~pair_valid).all(dim=-1))

        # A narrow profile eye must not amplify the loss. The scale is GT-only
        # so moving predicted corners cannot reduce the penalty.
        scale = torch.where(width_valid, widths,
                            torch.zeros_like(widths)).amax(dim=-1)
        scale = scale.clamp_min(self.min_eye_width)[:, None, None, None]
        pair_mask = pair_valid & closed.unsqueeze(-1)

        # Pair 5 is 83/95 or 107/119, matching the calibration script.
        center = (target[:, self.upper[:, 5]] +
                  target[:, self.lower[:, 5]]) * 0.5
        pupil_gap = (target[:, self.pupil] - center.unsqueeze(-2)).norm(dim=-1)
        pupil_mask = (
            valid[:, self.pupil]
            & (closed & pair_valid[:, :, 5]).unsqueeze(-1)
            & (pupil_gap <= self.closure_tolerance))
        return pair_mask, pupil_mask, closed, scale

    def _reduce(self, residual, mask):
        # Mask before Smooth L1 so excluded coordinates contribute no gradient.
        residual = torch.where(
            mask.unsqueeze(-1), residual, torch.zeros_like(residual))
        values = F.smooth_l1_loss(
            residual,
            torch.zeros_like(residual),
            reduction='none',
            beta=self.beta).mean(dim=-1)
        per_eye = values.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        eye_count = mask.any(dim=-1).sum().clamp_min(1)
        # If no eye contributes this remains a differentiable zero.
        return per_eye.sum() / eye_count

    def forward(self, output, target, target_weight):
        """Return two weighted losses and the GT closed-eye count.

        Args:
            output (Tensor): Normalized predictions, shape (B, 235, 2).
            target (Tensor): Normalized calibrated targets, same shape.
            target_weight (Tensor): Original validity weights, (B, 235).

        Returns:
            dict[str, Tensor]: ``loss_eye_pair``, ``loss_eye_pupil`` and
            detached ``closed_eye_count`` (per local batch).
        """
        if (output.ndim != 3 or output.shape[1:] != (235, 2)
                or target.shape != output.shape
                or target_weight.shape != output.shape[:2]):
            raise ValueError('Expected output/target (B, 235, 2) and '
                             'target_weight (B, 235).')

        # Calculate pixel distances in FP32 under mixed precision training.
        if output.dtype in (torch.float16, torch.bfloat16):
            output = output.float()
        pixel_size = output.new_tensor(self.input_size)
        prediction = output * pixel_size
        target = target.detach().to(output) * pixel_size
        pair_mask, pupil_mask, closed, scale = self._get_masks(
            target, target_weight.detach(), pixel_size)

        pair_residual = (prediction[:, self.upper] -
                         prediction[:, self.lower]) / scale
        center = (prediction[:, self.upper[:, 5]] +
                  prediction[:, self.lower[:, 5]]) * 0.5
        pupil_residual = (prediction[:, self.pupil] -
                          center.unsqueeze(-2)) / scale
        return dict(
            loss_eye_pair=self.eyelid_weight *
            self._reduce(pair_residual, pair_mask),
            loss_eye_pupil=self.pupil_weight *
            self._reduce(pupil_residual, pupil_mask),
            closed_eye_count=closed.sum().to(output.dtype))
