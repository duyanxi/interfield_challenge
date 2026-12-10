"""Stereo-Temporal InterField for 3D Hand-Object Interaction-Field Estimation.

Solution for the HANDS@ECCV 2026 SHOW3D Challenge.
"""

from .backbone import (
    DINOV2_DEFAULT_MODEL,
    DINOV2_DEFAULT_POOL_SIZE,
    DINOV2_DEFAULT_SPATIAL_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_HANDS,
    NUM_JOINTS,
    DinoV2SpatialBackbone,
)
from .ema import ModelEMA
from .models import (
    StereoInterFieldV2Model,
    StereoInterFieldV3Model,
    build_model,
    compute_interfield_loss,
)

__all__ = [
    "DINOV2_DEFAULT_MODEL",
    "DINOV2_DEFAULT_POOL_SIZE",
    "DINOV2_DEFAULT_SPATIAL_DIM",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "NUM_HANDS",
    "NUM_JOINTS",
    "DinoV2SpatialBackbone",
    "ModelEMA",
    "StereoInterFieldV2Model",
    "StereoInterFieldV3Model",
    "build_model",
    "compute_interfield_loss",
]
