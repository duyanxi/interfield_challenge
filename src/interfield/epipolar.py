"""Epipolar cross-view attention, joint ROI sampling, temporal fusion, and losses."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _skew(vector: torch.Tensor) -> torch.Tensor:
    """Return batched skew-symmetric matrices for vectors of shape ``(..., 3)``."""
    x, y, z = vector.unbind(dim=-1)
    zeros = torch.zeros_like(x)
    return torch.stack(
        (
            zeros,
            -z,
            y,
            z,
            zeros,
            -x,
            -y,
            x,
            zeros,
        ),
        dim=-1,
    ).reshape(*vector.shape[:-1], 3, 3)


def _line_segment_in_image(
    lines: torch.Tensor, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the two boundary intersections of image lines ``a*x + b*y + c = 0``."""
    a, b, c = lines.unbind(dim=-1)
    eps = torch.finfo(lines.dtype).eps * 100
    norm2 = (a.square() + b.square()).clamp_min(eps)
    p0 = torch.stack((-a * c / norm2, -b * c / norm2), dim=-1)
    direction = torch.stack((-b, a), dim=-1)
    inf = torch.full_like(a, 1e6)

    def interval(center: torch.Tensor, component: torch.Tensor, size: int):
        active = component.abs() > eps
        safe_component = torch.where(active, component, torch.ones_like(component))
        t0 = (0.0 - center) / safe_component
        t1 = (float(size - 1) - center) / safe_component
        low = torch.minimum(t0, t1)
        high = torch.maximum(t0, t1)
        low = torch.where(active, low, -inf)
        high = torch.where(active, high, inf)
        inside = (center >= 0.0) & (center <= float(size - 1))
        return low, high, active | inside

    low_x, high_x, valid_x = interval(p0[..., 0], direction[..., 0], width)
    low_y, high_y, valid_y = interval(p0[..., 1], direction[..., 1], height)
    low = torch.maximum(low_x, low_y)
    high = torch.minimum(high_x, high_y)
    valid = valid_x & valid_y & (low <= high)
    low = torch.where(valid, low, torch.zeros_like(low))
    high = torch.where(valid, high, torch.zeros_like(high))
    first = p0 + low.unsqueeze(-1) * direction
    second = p0 + high.unsqueeze(-1) * direction
    center = torch.tensor(
        [(width - 1) / 2.0, (height - 1) / 2.0],
        dtype=lines.dtype,
        device=lines.device,
    )
    first = torch.where(valid.unsqueeze(-1), first, center)
    second = torch.where(valid.unsqueeze(-1), second, center)
    return first, second


class EpipolarCrossViewAttention(nn.Module):
    """Fuse view-1 features sampled along view-0 patch epipolar lines."""

    def __init__(self, feature_dim: int, samples: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if feature_dim % 8 != 0:
            raise ValueError("feature_dim must be divisible by 8 for epipolar attention")
        self.feature_dim = int(feature_dim)
        self.samples = int(samples)
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.output = nn.Linear(feature_dim, feature_dim)
        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens0: torch.Tensor,
        tokens1: torch.Tensor,
        intrinsics: torch.Tensor,
        camera_from_camera0: torch.Tensor,
        grid0: tuple[int, int],
        grid1: tuple[int, int],
        padded_size0: tuple[int, int],
        padded_size1: tuple[int, int],
    ) -> torch.Tensor:
        batch, token_count, feature_dim = tokens0.shape
        height0, width0 = padded_size0
        height1, width1 = padded_size1
        grid_height0, grid_width0 = grid0
        grid_height1, grid_width1 = grid1
        if token_count != grid_height0 * grid_width0:
            raise ValueError("view0 token count does not match its DINO patch grid")
        if tokens1.shape[1] != grid_height1 * grid_width1:
            raise ValueError("view1 token count does not match its DINO patch grid")

        with torch.autocast(device_type=tokens0.device.type, enabled=False):
            rotation = camera_from_camera0[:, 1, :3, :3].float()
            translation = camera_from_camera0[:, 1, :3, 3].float()
            essential = _skew(translation) @ rotation
            k0 = intrinsics[:, 0].float()
            k1 = intrinsics[:, 1].float()
            fundamental = (
                torch.linalg.inv(k1).transpose(-1, -2)
                @ essential
                @ torch.linalg.inv(k0)
            )

            patch_size_y = height0 / float(grid_height0)
            patch_size_x = width0 / float(grid_width0)
            ys = (
                torch.arange(grid_height0, device=tokens0.device, dtype=torch.float32) + 0.5
            ) * patch_size_y
            xs = (
                torch.arange(grid_width0, device=tokens0.device, dtype=torch.float32) + 0.5
            ) * patch_size_x
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            points0 = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(
                1, token_count, 3
            )
            points0 = points0.expand(batch, -1, -1)
            lines1 = points0 @ fundamental.transpose(-1, -2)
            endpoint0, endpoint1 = _line_segment_in_image(lines1, height1, width1)
            fractions = torch.linspace(
                0.0,
                1.0,
                self.samples,
                device=tokens0.device,
                dtype=torch.float32,
            ).view(1, 1, self.samples, 1)
            samples_xy = (
                endpoint0.unsqueeze(2) * (1.0 - fractions)
                + endpoint1.unsqueeze(2) * fractions
            )

            grid_x = samples_xy[..., 0] / max(float(width1), 1.0) * 2.0 - 1.0
            grid_y = samples_xy[..., 1] / max(float(height1), 1.0) * 2.0 - 1.0
            sample_grid = torch.stack((grid_x, grid_y), dim=-1)

        feature_map1 = tokens1.transpose(1, 2).reshape(
            batch, feature_dim, grid_height1, grid_width1
        )
        sampled = F.grid_sample(
            feature_map1,
            sample_grid.to(feature_map1.dtype).reshape(
                batch, token_count * self.samples, 1, 2
            ),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        sampled = sampled.squeeze(-1).transpose(1, 2).reshape(
            batch, token_count, self.samples, feature_dim
        )

        query = self.query(tokens0).unsqueeze(2)
        key = self.key(sampled)
        value = self.value(sampled)
        scores = (query * key).sum(dim=-1) / math.sqrt(feature_dim)
        weights = scores.softmax(dim=-1).unsqueeze(-1)
        cross = (weights * value).sum(dim=2)
        fused = self.norm1(tokens0 + self.dropout(self.output(cross)))
        return self.norm2(fused + self.dropout(self.ffn(fused)))


class TemporalFusion(nn.Module):
    """Residual temporal Transformer that returns the center-frame feature."""

    def __init__(
        self,
        feature_dim: int,
        *,
        heads: int = 8,
        layers: int = 1,
        dropout: float = 0.1,
        max_steps: int = 5,
    ) -> None:
        super().__init__()
        if feature_dim % heads != 0:
            raise ValueError("Temporal feature dimension must be divisible by heads")
        self.position = nn.Parameter(torch.zeros(1, max_steps, feature_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=heads,
            dim_feedforward=feature_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(feature_dim)
        self.gate = nn.Parameter(torch.tensor(-4.0))

    def forward(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if values.ndim == 3:
            batch, steps, feature_dim = values.shape
            tokens = values
            groups = 1
        elif values.ndim == 4:
            batch, steps, groups, feature_dim = values.shape
            tokens = values.permute(0, 2, 1, 3).reshape(
                batch * groups, steps, feature_dim
            )
        else:
            raise ValueError(f"Expected [B,T,D] or [B,T,N,D], got {values.shape}")
        if steps > self.position.shape[1]:
            raise ValueError(
                f"Temporal window {steps} exceeds {self.position.shape[1]}"
            )
        position = self.position[:, :steps]
        if groups > 1:
            position = position.expand(batch * groups, -1, -1)
        key_padding_mask = ~valid.to(torch.bool)
        if groups > 1:
            key_padding_mask = (
                key_padding_mask[:, None, :]
                .expand(batch, groups, steps)
                .reshape(batch * groups, steps)
            )
        encoded = self.encoder(
            tokens + position,
            src_key_padding_mask=key_padding_mask,
        )
        encoded = self.norm(encoded)
        center = encoded[:, steps // 2]
        original = tokens[:, steps // 2]
        fused = original + torch.sigmoid(self.gate) * (center - original)
        if groups > 1:
            fused = fused.reshape(batch, groups, feature_dim)
        return fused


class JointROISampler(nn.Module):
    """Sample spatial tokens around every projected hand joint in both stereo views."""

    def __init__(self, radius_pixels: float = 42.0, grid_size: int = 3) -> None:
        super().__init__()
        if grid_size < 1 or grid_size % 2 == 0:
            raise ValueError("ROI grid size must be a positive odd number")
        coordinates = torch.linspace(-1.0, 1.0, grid_size)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer(
            "unit_offsets", torch.stack((xx, yy), dim=-1).reshape(-1, 2)
        )
        self.radius_pixels = float(radius_pixels)

    @staticmethod
    def _centers_in_padded_grid(
        centers: torch.Tensor,
        image_size: tuple[int, int],
        padding: tuple[int, int],
        padded_size: tuple[int, int],
    ) -> torch.Tensor:
        image_height, image_width = image_size
        pad_left, pad_top = padding
        padded_height, padded_width = padded_size
        x = (centers[..., 0] + 1.0) * 0.5 * max(image_width - 1, 1) + pad_left
        y = (centers[..., 1] + 1.0) * 0.5 * max(image_height - 1, 1) + pad_top
        x = (x + 0.5) / max(float(padded_width), 1.0) * 2.0 - 1.0
        y = (y + 0.5) / max(float(padded_height), 1.0) * 2.0 - 1.0
        return torch.stack((x, y), dim=-1)

    def _sample_one_view(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor,
        grid_shape: tuple[int, int],
        image_size: tuple[int, int],
        padding: tuple[int, int],
        padded_size: tuple[int, int],
    ) -> torch.Tensor:
        batch, _, feature_dim = tokens.shape
        grid_height, grid_width = grid_shape
        padded_height, padded_width = padded_size
        centers = self._centers_in_padded_grid(
            centers, image_size, padding, padded_size
        )
        scale = centers.new_tensor(
            [
                2.0 * self.radius_pixels / max(float(padded_width), 1.0),
                2.0 * self.radius_pixels / max(float(padded_height), 1.0),
            ]
        )
        sample_grid = centers.unsqueeze(-2) + self.unit_offsets.to(centers) * scale
        feature_map = tokens.transpose(1, 2).reshape(
            batch, feature_dim, grid_height, grid_width
        )
        joint_count, samples = sample_grid.shape[1:3]
        sampled = F.grid_sample(
            feature_map,
            sample_grid.reshape(batch, joint_count * samples, 1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return sampled.squeeze(-1).transpose(1, 2).reshape(
            batch, joint_count, samples, feature_dim
        )

    def forward(
        self,
        tokens0: torch.Tensor,
        tokens1: torch.Tensor,
        joint_pixels: torch.Tensor,
        grid0: tuple[int, int],
        grid1: tuple[int, int],
        image_size: tuple[int, int],
        padding0: tuple[int, int],
        padding1: tuple[int, int],
        padded_size0: tuple[int, int],
        padded_size1: tuple[int, int],
    ) -> torch.Tensor:
        centers0 = joint_pixels[..., 0, :].reshape(joint_pixels.shape[0], -1, 2)
        centers1 = joint_pixels[..., 1, :].reshape(joint_pixels.shape[0], -1, 2)
        sampled0 = self._sample_one_view(
            tokens0, centers0, grid0, image_size, padding0, padded_size0
        )
        sampled1 = self._sample_one_view(
            tokens1, centers1, grid1, image_size, padding1, padded_size1
        )
        return torch.cat((sampled0, sampled1), dim=2)


class JointGeometryDecoderLayer(nn.Module):
    """Per-joint local ROI attention, 42-joint self-attention, and global epipolar attention."""

    def __init__(self, feature_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.local_attention = nn.MultiheadAttention(
            feature_dim, heads, dropout=dropout, batch_first=True
        )
        self.self_attention = nn.MultiheadAttention(
            feature_dim, heads, dropout=dropout, batch_first=True
        )
        self.global_attention = nn.MultiheadAttention(
            feature_dim, heads, dropout=dropout, batch_first=True
        )
        self.norm_local = nn.LayerNorm(feature_dim)
        self.norm_self = nn.LayerNorm(feature_dim)
        self.norm_global = nn.LayerNorm(feature_dim)
        self.norm_ffn = nn.LayerNorm(feature_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        local_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch, joints, feature_dim = queries.shape
        local_count = local_tokens.shape[2]
        local_query = queries.reshape(batch * joints, 1, feature_dim)
        local_values = local_tokens.reshape(batch * joints, local_count, feature_dim)
        attended, _ = self.local_attention(
            local_query, local_values, local_values, need_weights=False
        )
        queries = self.norm_local(
            queries + self.dropout(attended.reshape(batch, joints, feature_dim))
        )
        attended, _ = self.self_attention(queries, queries, queries, need_weights=False)
        queries = self.norm_self(queries + self.dropout(attended))
        attended, _ = self.global_attention(
            queries, global_tokens, global_tokens, need_weights=False
        )
        queries = self.norm_global(queries + self.dropout(attended))
        return self.norm_ffn(queries + self.dropout(self.ffn(queries)))


def _weighted_denominator(
    hand_mask: torch.Tensor, hand_weights: torch.Tensor | None
) -> torch.Tensor:
    if hand_weights is None:
        return hand_mask.sum().clamp_min(1.0)
    return (hand_mask * hand_weights.view(1, -1)).sum().clamp_min(1.0)


def masked_ade_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    hand_mask: torch.Tensor,
    hand_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-joint endpoint error over valid hands."""
    per_hand = torch.linalg.vector_norm(prediction - target, dim=-1).mean(dim=-1)
    weights = hand_mask if hand_weights is None else hand_mask * hand_weights.view(1, -1)
    return (per_hand * weights).sum() / _weighted_denominator(hand_mask, hand_weights)
