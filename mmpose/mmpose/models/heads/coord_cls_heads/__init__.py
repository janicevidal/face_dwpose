# Copyright (c) OpenMMLab. All rights reserved.
from .rtmcc_head import RTMCCHead
from .rtmcc_integral_head import RTMCCIntegralHead
from .rtmcc_integral_head_fast import RTMCCIntegralHeadFast
from .simcc_head import SimCCHead
from .simcc_integral_head import SimCCIntegralHead
from .litecc_head import LiteCCHead
from .litecc_integral_head import LiteCCIntegralHead
from .litecc_integral_body_head import BodyLiteCCIntegralHead
from .litecc_ihl_head import LiteImplicitHead
from .litecc_rtmo_head import LiteMLEHead
from .litecc_rtmo_angles_head import MultiTaskLiteMLEHead
from .litecc_rtmo_angles_hybrid_head import MultiTaskHybridLiteMLEHead
from .rtmw_head import RTMWHead
from .rtmw_integral_head import RTMWIntegralHead

__all__ = ['SimCCHead', 'RTMCCHead', 'LiteCCHead', 'LiteCCIntegralHead', 'LiteImplicitHead', 'LiteMLEHead', 'MultiTaskLiteMLEHead', 'MultiTaskHybridLiteMLEHead', 'RTMWHead', 'RTMWIntegralHead', 'BodyLiteCCIntegralHead', 'SimCCIntegralHead', 'RTMCCIntegralHead', 'RTMCCIntegralHeadFast']
