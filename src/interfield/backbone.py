"""DINOv2 spatial backbone with standard torch.hub and offline checkpoint support."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV2_DEFAULT_MODEL = "dinov2_vits14_reg"
DINOV2_DEFAULT_SPATIAL_DIM = 256
DINOV2_DEFAULT_POOL_SIZE = 4

NUM_HANDS = 2
NUM_JOINTS = 21
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_dinov2_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported DINOv2 checkpoint format: {checkpoint_path}")
    for key in ("state_dict", "model", "teacher"):
        nested = payload.get(key)
        if isinstance(nested, dict) and any(
            isinstance(value, torch.Tensor) for value in nested.values()
        ):
            payload = nested
            break
    state_dict: dict[str, torch.Tensor] = {}
    for key, value in payload.items():
        if not isinstance(value, torch.Tensor):
            continue
        clean_key = key.removeprefix("module.")
        clean_key = clean_key.removeprefix("backbone.")
        state_dict[clean_key] = value
    if not state_dict:
        raise ValueError(f"No tensor weights found in DINOv2 checkpoint: {checkpoint_path}")
    return state_dict


def _build_dinov2_backbone(
    model_name: str,
    *,
    pretrained: bool,
    checkpoint_path: Path | None,
    dinov2_repo: str | Path | None = None,
) -> nn.Module:
    """Instantiate a DINOv2 ViT backbone via torch.hub or a local clone."""
    repo_override = dinov2_repo or os.environ.get("DINOV2_REPO")
    load_hub_weights = pretrained and checkpoint_path is None

    if repo_override:
        repo_path = Path(repo_override).expanduser()
        if not repo_path.exists():
            raise FileNotFoundError(f"Local DINOv2 repository not found: {repo_path}")
        backbone = torch.hub.load(
            str(repo_path),
            model_name,
            source="local",
            pretrained=load_hub_weights,
        )
    else:
        backbone = torch.hub.load(
            "facebookresearch/dinov2",
            model_name,
            pretrained=load_hub_weights,
        )

    if pretrained and checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"DINOv2 pretrained checkpoint not found: {checkpoint_path}. "
                "Provide a valid --dinov2-checkpoint, omit it to download via torch.hub, "
                "or pass --no-pretrained."
            )
        state_dict = _load_dinov2_state_dict(checkpoint_path)
        backbone.load_state_dict(state_dict, strict=True)

    return backbone


class DinoV2SpatialBackbone(nn.Module):
    """DINOv2 backbone returning projected CLS and spatial patch tokens."""

    def __init__(
        self,
        *,
        model_name: str = DINOV2_DEFAULT_MODEL,
        checkpoint_path: str | Path | None = None,
        dinov2_repo: str | Path | None = None,
        pretrained: bool = True,
        spatial_feature_dim: int = DINOV2_DEFAULT_SPATIAL_DIM,
        spatial_pool_size: int = DINOV2_DEFAULT_POOL_SIZE,
    ) -> None:
        super().__init__()
        if spatial_feature_dim < 1 or spatial_pool_size < 1:
            raise ValueError("DINOv2 spatial dimensions must be positive")
        normalized_name = model_name.replace("-", "_")
        resolved_checkpoint = (
            Path(checkpoint_path).expanduser() if checkpoint_path is not None else None
        )
        self.model_name = normalized_name
        self.checkpoint_path = (
            str(resolved_checkpoint) if resolved_checkpoint is not None else None
        )

        self.backbone = _build_dinov2_backbone(
            normalized_name,
            pretrained=pretrained,
            checkpoint_path=resolved_checkpoint,
            dinov2_repo=dinov2_repo,
        )

        feature_dim = int(self.backbone.embed_dim)
        self.patch_size = int(self.backbone.patch_embed.patch_size[0])
        self.patch_stride = int(self.backbone.patch_embed.proj.stride[0])
        self.spatial_pool_size = int(spatial_pool_size)
        self.spatial_feature_dim = int(spatial_feature_dim)
        self.cls_projection = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, spatial_feature_dim),
        )
        self.patch_projection = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, spatial_feature_dim),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d(
            (self.spatial_pool_size, self.spatial_pool_size)
        )
        self.output_dim = spatial_feature_dim * (1 + spatial_pool_size**2)

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.backbone.requires_grad_(trainable)
        self.backbone.train(trainable)

    def forward_tokens(
        self, images: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
    ]:
        """Return projected CLS/patch tokens and the padded DINO geometry.

        ``padded_size`` is ``(height, width)`` after DINO's patch-alignment
        padding; ``padding`` is ``(left, top)`` in the same image coordinates.
        """
        height, width = images.shape[-2:]
        pad_height = (-height) % self.patch_size
        pad_width = (-width) % self.patch_size
        pad_top = pad_height // 2
        pad_left = pad_width // 2
        if pad_height or pad_width:
            bottom = pad_height - pad_top
            right = pad_width - pad_left
            images = F.pad(images, (pad_left, right, pad_top, bottom), value=0.0)

        features = self.backbone.forward_features(images)
        cls_tokens = features["x_norm_clstoken"]
        patch_tokens = features["x_norm_patchtokens"]

        height, width = images.shape[-2:]
        grid_height = 1 + (height - self.patch_size) // self.patch_stride
        grid_width = 1 + (width - self.patch_size) // self.patch_stride
        expected_tokens = grid_height * grid_width
        if patch_tokens.shape[1] != expected_tokens:
            raise RuntimeError(
                "DINOv2 patch-token grid mismatch: "
                f"input={height}x{width}, expected={expected_tokens}, "
                f"got={patch_tokens.shape[1]}"
            )

        cls_feature = self.cls_projection(cls_tokens)
        patch_feature = self.patch_projection(patch_tokens)
        return (
            cls_feature,
            patch_feature,
            (grid_height, grid_width),
            (pad_left, pad_top),
            (height, width),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return global CLS concatenated with pooled spatial features."""
        cls_feature, patch_tokens, grid, _, _ = self.forward_tokens(images)
        grid_height, grid_width = grid
        patch_feature = patch_tokens.transpose(1, 2).reshape(
            images.shape[0],
            self.spatial_feature_dim,
            grid_height,
            grid_width,
        )
        patch_feature = self.spatial_pool(patch_feature).flatten(start_dim=1)
        return torch.cat((cls_feature, patch_feature), dim=-1)
