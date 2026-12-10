"""Stereo-temporal interaction-field models (V2 and V3 object-center refinement)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from show3d.dataset import default_object_mesh_provider

from .backbone import (
    DINOV2_DEFAULT_MODEL,
    DINOV2_DEFAULT_POOL_SIZE,
    DINOV2_DEFAULT_SPATIAL_DIM,
    NUM_HANDS,
    NUM_JOINTS,
    DinoV2SpatialBackbone,
)
from .epipolar import (
    EpipolarCrossViewAttention,
    JointGeometryDecoderLayer,
    JointROISampler,
    TemporalFusion,
    masked_ade_loss,
)


def rotation_6d_to_matrix(values: torch.Tensor) -> torch.Tensor:
    first = F.normalize(values[..., :3], dim=-1, eps=1e-6)
    second_raw = values[..., 3:]
    second = second_raw - (first * second_raw).sum(dim=-1, keepdim=True) * first
    second = F.normalize(second, dim=-1, eps=1e-6)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def build_cad_point_bank(
    object_aliases: Sequence[str], samples: int, target_scale_mm: float
) -> torch.Tensor:
    provider = default_object_mesh_provider()
    points: list[np.ndarray] = []
    for object_index, alias in enumerate(object_aliases):
        vertices = provider(alias)
        if vertices is None or len(vertices) == 0:
            raise ValueError(f"No bundled CAD mesh for object alias {alias!r}")
        vertices = np.asarray(vertices, dtype=np.float32)
        rng = np.random.default_rng(2026 + object_index)
        replace = len(vertices) < samples
        indices = rng.choice(len(vertices), size=samples, replace=replace)
        points.append(vertices[indices] / float(target_scale_mm))
    return torch.from_numpy(np.stack(points))


class StereoInterFieldV2Model(nn.Module):
    """Joint-anchored stereo-temporal decoder with MANO, action, and CAD priors."""

    arch = "stereo_interfield_time_v2_joint_roi_mano_action_cad"

    def __init__(
        self,
        object_aliases: Sequence[str],
        action_aliases: Sequence[str],
        *,
        pretrained: bool = True,
        dinov2_model: str = DINOV2_DEFAULT_MODEL,
        dinov2_checkpoint: str | None = None,
        dinov2_repo: str | None = None,
        spatial_feature_dim: int = DINOV2_DEFAULT_SPATIAL_DIM,
        spatial_pool_size: int = DINOV2_DEFAULT_POOL_SIZE,
        feature_dim: int = 512,
        object_embedding_dim: int = 64,
        action_embedding_dim: int = 32,
        mano_input_dim: int = 160,
        mano_feature_dim: int = 128,
        cad_feature_dim: int = 128,
        pose_feature_dim: int = 128,
        decoder_layers: int = 2,
        attention_heads: int = 8,
        temporal_heads: int = 8,
        temporal_layers: int = 1,
        epipolar_samples: int = 8,
        roi_radius_pixels: float = 42.0,
        roi_grid_size: int = 3,
        cad_samples: int = 128,
        target_scale_mm: float = 100.0,
        dropout: float = 0.2,
        view_dropout: float = 0.05,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if not object_aliases or not action_aliases:
            raise ValueError("object_aliases and action_aliases must be non-empty")
        self.object_aliases = list(object_aliases)
        self.action_aliases = list(action_aliases)
        self.target_scale_mm = float(target_scale_mm)
        self.feature_dim = int(feature_dim)
        self.view_dropout = float(view_dropout)
        self.backbone = DinoV2SpatialBackbone(
            model_name=dinov2_model,
            checkpoint_path=dinov2_checkpoint,
            dinov2_repo=dinov2_repo,
            pretrained=pretrained,
            spatial_feature_dim=spatial_feature_dim,
            spatial_pool_size=spatial_pool_size,
        )
        self.dinov2_model = self.backbone.model_name
        self.dinov2_checkpoint = self.backbone.checkpoint_path
        self.spatial_feature_dim = self.backbone.spatial_feature_dim
        self.spatial_pool_size = self.backbone.spatial_pool_size
        self.view_projection = nn.Sequential(
            nn.LayerNorm(self.backbone.spatial_feature_dim),
            nn.Linear(self.backbone.spatial_feature_dim, feature_dim),
            nn.GELU(),
        )
        self.view_embedding = nn.Parameter(torch.zeros(2, feature_dim))
        self.epipolar_attention = EpipolarCrossViewAttention(
            feature_dim, samples=epipolar_samples, dropout=dropout
        )
        self.roi_sampler = JointROISampler(roi_radius_pixels, roi_grid_size)

        self.object_embedding = nn.Embedding(len(object_aliases), object_embedding_dim)
        self.action_embedding = nn.Embedding(len(action_aliases), action_embedding_dim)
        self.mano_encoder = nn.Sequential(
            nn.LayerNorm(mano_input_dim),
            nn.Linear(mano_input_dim, mano_feature_dim),
            nn.GELU(),
            nn.Linear(mano_feature_dim, mano_feature_dim),
            nn.GELU(),
        )
        cad_bank = build_cad_point_bank(
            object_aliases, cad_samples, self.target_scale_mm
        )
        self.register_buffer("cad_points", cad_bank)
        self.cad_point_encoder = nn.Sequential(
            nn.Linear(3, cad_feature_dim),
            nn.GELU(),
            nn.Linear(cad_feature_dim, cad_feature_dim),
            nn.GELU(),
        )
        self.stereo_pose_encoder = nn.Sequential(
            nn.LayerNorm(12),
            nn.Linear(12, pose_feature_dim),
            nn.GELU(),
            nn.Linear(pose_feature_dim, pose_feature_dim),
            nn.GELU(),
        )

        joint_input_dim = (
            3 + 3 + 1 + 1 + 1 + 4 + 2
            + mano_feature_dim
            + object_embedding_dim
            + action_embedding_dim
            + cad_feature_dim
        )
        self.joint_geometry_projection = nn.Sequential(
            nn.LayerNorm(joint_input_dim),
            nn.Linear(joint_input_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.joint_embedding = nn.Parameter(torch.randn(NUM_JOINTS, feature_dim) * 0.02)
        self.hand_embedding = nn.Parameter(torch.randn(NUM_HANDS, feature_dim) * 0.02)

        global_input_dim = (
            2 * feature_dim
            + pose_feature_dim
            + 2 * mano_feature_dim
            + object_embedding_dim
            + action_embedding_dim
            + cad_feature_dim
            + NUM_HANDS
        )
        self.global_context_projection = nn.Sequential(
            nn.LayerNorm(global_input_dim),
            nn.Linear(global_input_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.decoder_layers = nn.ModuleList(
            [
                JointGeometryDecoderLayer(feature_dim, attention_heads, dropout)
                for _ in range(decoder_layers)
            ]
        )
        self.temporal_joint_fusion = TemporalFusion(
            feature_dim,
            heads=temporal_heads,
            layers=temporal_layers,
            dropout=dropout,
        )
        self.temporal_context_fusion = TemporalFusion(
            feature_dim,
            heads=temporal_heads,
            layers=temporal_layers,
            dropout=dropout,
        )
        nn.init.constant_(self.temporal_joint_fusion.gate, -1.5)
        nn.init.constant_(self.temporal_context_fusion.gate, -1.5)
        self.context_condition = nn.Linear(feature_dim, feature_dim)
        self.final_self_attention = nn.MultiheadAttention(
            feature_dim, attention_heads, dropout=dropout, batch_first=True
        )
        self.final_norm = nn.LayerNorm(feature_dim)

        self.direct_head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 3),
        )
        self.cad_residual_head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Linear(feature_dim // 2, 3),
        )
        self.cad_gate_head = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 1)
        )
        nn.init.zeros_(self.cad_residual_head[-1].weight)
        nn.init.zeros_(self.cad_residual_head[-1].bias)
        nn.init.zeros_(self.cad_gate_head[-1].weight)
        nn.init.constant_(self.cad_gate_head[-1].bias, -2.0)

        self.object_pose_head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 9),
        )
        nn.init.zeros_(self.object_pose_head[-1].weight)
        with torch.no_grad():
            self.object_pose_head[-1].bias.zero_()
            self.object_pose_head[-1].bias[:6].copy_(
                torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            )
            self.object_pose_head[-1].bias[8] = 5.0

        self.attention_heads = int(attention_heads)
        self.temporal_heads = int(temporal_heads)
        self.temporal_layers = int(temporal_layers)
        self.epipolar_samples = int(epipolar_samples)
        self.decoder_layer_count = int(decoder_layers)
        self.roi_radius_pixels = float(roi_radius_pixels)
        self.roi_grid_size = int(roi_grid_size)
        self.cad_samples = int(cad_samples)
        self.object_embedding_dim = int(object_embedding_dim)
        self.action_embedding_dim = int(action_embedding_dim)
        self.mano_input_dim = int(mano_input_dim)
        self.mano_feature_dim = int(mano_feature_dim)
        self.cad_feature_dim = int(cad_feature_dim)
        self.pose_feature_dim = int(pose_feature_dim)
        self.dropout = float(dropout)
        self.set_backbone_trainable(not freeze_backbone)

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.backbone.set_backbone_trainable(trainable)

    @staticmethod
    def transform_cad(
        cad_points: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor
    ) -> torch.Tensor:
        return cad_points @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)

    def _drop_view(self, value: torch.Tensor) -> torch.Tensor:
        if not self.training or self.view_dropout <= 0.0:
            return value
        keep = (
            torch.rand(value.shape[0], 1, 1, device=value.device) >= self.view_dropout
        )
        return value * keep.to(value.dtype)

    def _refine_outputs(
        self, outputs: dict[str, torch.Tensor], **context
    ) -> dict[str, torch.Tensor]:
        return outputs

    def additional_losses(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
        hand_mask: torch.Tensor,
        object_index: torch.Tensor,
        object_rotation_camera: torch.Tensor,
        object_translation_camera: torch.Tensor,
        object_pose_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {}

    def checkpoint_metadata(self) -> dict[str, object]:
        return {"model_version": "v2"}

    def forward(
        self,
        image0: torch.Tensor,
        image1: torch.Tensor,
        crop_confidence: torch.Tensor,
        stereo_joints: torch.Tensor,
        stereo_joint_confidence: torch.Tensor,
        stereo_hand_confidence: torch.Tensor,
        relative_transform: torch.Tensor,
        camera_intrinsics: torch.Tensor,
        joint_pixels: torch.Tensor,
        joint_view_confidence: torch.Tensor,
        mano_features: torch.Tensor,
        mano_valid: torch.Tensor,
        object_index: torch.Tensor,
        action_index: torch.Tensor,
        temporal_valid: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if image0.ndim == 4:
            image0 = image0.unsqueeze(1)
            image1 = image1.unsqueeze(1)
            crop_confidence = crop_confidence.unsqueeze(1)
            stereo_joints = stereo_joints.unsqueeze(1)
            stereo_joint_confidence = stereo_joint_confidence.unsqueeze(1)
            stereo_hand_confidence = stereo_hand_confidence.unsqueeze(1)
            relative_transform = relative_transform.unsqueeze(1)
            camera_intrinsics = camera_intrinsics.unsqueeze(1)
            joint_pixels = joint_pixels.unsqueeze(1)
            joint_view_confidence = joint_view_confidence.unsqueeze(1)
            mano_features = mano_features.unsqueeze(1)
            mano_valid = mano_valid.unsqueeze(1)
        batch, steps = image0.shape[:2]
        if temporal_valid is None:
            temporal_valid = torch.ones(
                batch, steps, dtype=torch.bool, device=image0.device
            )
        image_size = tuple(int(value) for value in image0.shape[-2:])

        def flatten_time(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(batch * steps, *value.shape[2:])

        image0_flat = flatten_time(image0)
        image1_flat = flatten_time(image1)
        crop_confidence_flat = flatten_time(crop_confidence)
        joints_flat = flatten_time(stereo_joints)
        joint_confidence_flat = flatten_time(stereo_joint_confidence)
        hand_confidence_flat = flatten_time(stereo_hand_confidence)
        transform_flat = flatten_time(relative_transform)
        intrinsics_flat = flatten_time(camera_intrinsics)
        joint_pixels_flat = flatten_time(joint_pixels)
        joint_view_confidence_flat = flatten_time(joint_view_confidence)
        mano_features_flat = flatten_time(mano_features)
        mano_valid_flat = flatten_time(mano_valid)
        object_index_flat = object_index[:, None].expand(batch, steps).reshape(-1)
        action_index_flat = action_index[:, None].expand(batch, steps).reshape(-1)

        cls0, patch0, grid0, padding0, padded_size0 = self.backbone.forward_tokens(
            image0_flat
        )
        cls1, patch1, grid1, padding1, padded_size1 = self.backbone.forward_tokens(
            image1_flat
        )
        cls0 = self.view_projection(cls0) + self.view_embedding[0]
        cls1 = self.view_projection(cls1) + self.view_embedding[1]
        patch0 = self.view_projection(patch0) + self.view_embedding[0]
        patch1 = self.view_projection(patch1) + self.view_embedding[1]
        cls1 = self._drop_view(cls1.unsqueeze(1)).squeeze(1)
        patch1 = self._drop_view(patch1)

        padding_matrix = intrinsics_flat.new_zeros(
            intrinsics_flat.shape[0], 2, 3, 3
        )
        padding_matrix[:, :, 0, 0] = 1.0
        padding_matrix[:, :, 1, 1] = 1.0
        padding_matrix[:, :, 2, 2] = 1.0
        padding_matrix[:, 0, 0, 2] = float(padding0[0])
        padding_matrix[:, 0, 1, 2] = float(padding0[1])
        padding_matrix[:, 1, 0, 2] = float(padding1[0])
        padding_matrix[:, 1, 1, 2] = float(padding1[1])
        fused_tokens = self.epipolar_attention(
            patch0,
            patch1,
            padding_matrix @ intrinsics_flat,
            transform_flat,
            grid0,
            grid1,
            padded_size0,
            padded_size1,
        )
        local_tokens = self.roi_sampler(
            patch0,
            patch1,
            joint_pixels_flat,
            grid0,
            grid1,
            image_size,
            padding0,
            padding1,
            padded_size0,
            padded_size1,
        )

        object_features = self.object_embedding(object_index_flat)
        action_features = self.action_embedding(action_index_flat)
        cad_points_flat = self.cad_points[object_index_flat]
        cad_features = self.cad_point_encoder(cad_points_flat).amax(dim=1)
        mano_encoded = self.mano_encoder(mano_features_flat) * mano_valid_flat.unsqueeze(-1)
        relative_joints = joints_flat - joints_flat[:, :, :1]

        object_joint = object_features[:, None, None, :].expand(
            -1, NUM_HANDS, NUM_JOINTS, -1
        )
        action_joint = action_features[:, None, None, :].expand(
            -1, NUM_HANDS, NUM_JOINTS, -1
        )
        cad_joint = cad_features[:, None, None, :].expand(
            -1, NUM_HANDS, NUM_JOINTS, -1
        )
        mano_joint = mano_encoded[:, :, None, :].expand(-1, -1, NUM_JOINTS, -1)
        joint_inputs = torch.cat(
            (
                joints_flat,
                relative_joints,
                joint_confidence_flat.unsqueeze(-1),
                hand_confidence_flat[:, :, None, None].expand(-1, -1, NUM_JOINTS, -1),
                crop_confidence_flat[:, :, None, None].expand(-1, -1, NUM_JOINTS, -1),
                joint_pixels_flat.flatten(start_dim=-2),
                joint_view_confidence_flat,
                mano_joint,
                object_joint,
                action_joint,
                cad_joint,
            ),
            dim=-1,
        )
        queries = self.joint_geometry_projection(joint_inputs)
        queries = queries + self.joint_embedding[None, None, :, :]
        queries = queries + self.hand_embedding[None, :, None, :]
        queries = queries.reshape(batch * steps, NUM_HANDS * NUM_JOINTS, -1)

        rotation = transform_flat[:, 1, :3, :3].flatten(start_dim=1)
        translation = transform_flat[:, 1, :3, 3] / self.target_scale_mm
        stereo_pose = self.stereo_pose_encoder(
            torch.cat((rotation, translation), dim=-1)
        )
        global_context = self.global_context_projection(
            torch.cat(
                (
                    cls0,
                    cls1,
                    stereo_pose,
                    mano_encoded.flatten(start_dim=1),
                    object_features,
                    action_features,
                    cad_features,
                    crop_confidence_flat,
                ),
                dim=-1,
            )
        )
        for layer in self.decoder_layers:
            queries = layer(queries, local_tokens, fused_tokens)

        queries_sequence = queries.reshape(batch, steps, NUM_HANDS * NUM_JOINTS, -1)
        context_sequence = global_context.reshape(batch, steps, -1)
        if steps > 1:
            queries = self.temporal_joint_fusion(queries_sequence, temporal_valid)
            global_context = self.temporal_context_fusion(
                context_sequence, temporal_valid
            )
        else:
            queries = queries_sequence[:, 0]
            global_context = context_sequence[:, 0]
        queries = queries + self.context_condition(global_context).unsqueeze(1)
        attended, _ = self.final_self_attention(
            queries, queries, queries, need_weights=False
        )
        queries = self.final_norm(queries + attended)

        direct_prediction = self.direct_head(queries)
        cad_residual = self.cad_residual_head(queries)
        pose_parameters = self.object_pose_head(global_context)
        object_rotation = rotation_6d_to_matrix(pose_parameters[:, :6])
        object_translation = pose_parameters[:, 6:]
        cad_points = self.cad_points[object_index]
        predicted_surface = self.transform_cad(
            cad_points, object_rotation, object_translation
        )
        center_joints = stereo_joints[:, steps // 2].reshape(
            batch, NUM_HANDS * NUM_JOINTS, 3
        )
        distances = torch.cdist(center_joints.float(), predicted_surface.float())
        nearest_indices = distances.argmin(dim=-1)
        nearest_surface = torch.gather(
            predicted_surface,
            1,
            nearest_indices.unsqueeze(-1).expand(-1, -1, 3),
        )
        cad_prior = nearest_surface - center_joints
        cad_prediction = cad_prior.to(queries.dtype) + cad_residual
        cad_gate = torch.sigmoid(self.cad_gate_head(queries))
        prediction = direct_prediction + cad_gate * (cad_prediction - direct_prediction)

        outputs = {
            "prediction": prediction.reshape(batch, NUM_HANDS, NUM_JOINTS, 3),
            "direct_prediction": direct_prediction.reshape(
                batch, NUM_HANDS, NUM_JOINTS, 3
            ),
            "cad_prediction": cad_prediction.reshape(batch, NUM_HANDS, NUM_JOINTS, 3),
            "cad_blend_gate": cad_gate.reshape(batch, NUM_HANDS, NUM_JOINTS),
            "object_rotation_camera": object_rotation,
            "object_translation_camera": object_translation,
            "predicted_surface": predicted_surface,
            "center_joints": center_joints.reshape(batch, NUM_HANDS, NUM_JOINTS, 3),
        }
        outputs = self._refine_outputs(
            outputs,
            patch0=patch0,
            patch1=patch1,
            grid0=grid0,
            grid1=grid1,
            padding0=padding0,
            padding1=padding1,
            padded_size0=padded_size0,
            padded_size1=padded_size1,
            image_size=image_size,
            camera_intrinsics=intrinsics_flat,
            relative_transform=transform_flat,
            joint_confidence=joint_confidence_flat,
            joint_view_confidence=joint_view_confidence_flat,
            crop_confidence=crop_confidence_flat,
            object_features=object_features,
            action_features=action_features,
            batch=batch,
            steps=steps,
        )
        return outputs if return_aux else outputs["prediction"]


class StereoInterFieldV3Model(StereoInterFieldV2Model):
    """Frozen V2 refined with a supervised stereo object-center locator and bounded residual."""

    arch = "stereo_interfield_time_v3_stereo_object_center_bounded_residual"

    def __init__(
        self,
        object_aliases: Sequence[str],
        action_aliases: Sequence[str],
        *,
        locator_dim: int = 256,
        residual_hidden_dim: int = 128,
        residual_limit_mm: float = 10.0,
        translation_limit_mm: float = 250.0,
        heatmap_sigma_pixels: float = 28.0,
        center_3d_weight: float = 0.30,
        center_2d_weight: float = 0.10,
        reprojection_weight: float = 0.05,
        residual_weight: float = 0.02,
        **kwargs,
    ) -> None:
        if locator_dim < 1 or residual_hidden_dim < 1:
            raise ValueError("locator and residual dimensions must be positive")
        if (
            residual_limit_mm <= 0.0
            or translation_limit_mm <= 0.0
            or heatmap_sigma_pixels <= 0.0
        ):
            raise ValueError(
                "residual/translation limits and heatmap sigma must be positive"
            )
        for name, value in (
            ("center_3d_weight", center_3d_weight),
            ("center_2d_weight", center_2d_weight),
            ("reprojection_weight", reprojection_weight),
            ("residual_weight", residual_weight),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")

        super().__init__(object_aliases, action_aliases, **kwargs)

        self._frozen_module_names = tuple(self._modules.keys())
        for parameter in self.parameters():
            parameter.requires_grad_(False)

        self.locator_dim = int(locator_dim)
        self.residual_hidden_dim = int(residual_hidden_dim)
        self.residual_limit_mm = float(residual_limit_mm)
        self.translation_limit_mm = float(translation_limit_mm)
        self.heatmap_sigma_pixels = float(heatmap_sigma_pixels)
        self.center_3d_weight = float(center_3d_weight)
        self.center_2d_weight = float(center_2d_weight)
        self.reprojection_weight = float(reprojection_weight)
        self.residual_weight = float(residual_weight)

        conditioning_dim = self.object_embedding_dim + self.action_embedding_dim
        self.object_token_projection = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.locator_dim),
            nn.GELU(),
            nn.Linear(self.locator_dim, self.locator_dim),
        )
        self.object_query_projection = nn.Sequential(
            nn.LayerNorm(conditioning_dim),
            nn.Linear(conditioning_dim, self.locator_dim),
            nn.GELU(),
            nn.Linear(self.locator_dim, self.locator_dim),
        )
        self.object_token_bias = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 1),
        )

        translation_input_dim = (
            3
            + 3
            + 4
            + 2 * self.feature_dim
            + self.object_embedding_dim
            + self.action_embedding_dim
        )
        self.translation_decoder = nn.Sequential(
            nn.LayerNorm(translation_input_dim),
            nn.Linear(translation_input_dim, self.residual_hidden_dim),
            nn.GELU(),
            nn.Linear(self.residual_hidden_dim, self.residual_hidden_dim),
            nn.GELU(),
            nn.Linear(self.residual_hidden_dim, 3),
        )
        nn.init.zeros_(self.translation_decoder[-1].weight)
        nn.init.zeros_(self.translation_decoder[-1].bias)

        embedding_dim = 16
        self.residual_hand_embedding = nn.Embedding(NUM_HANDS, embedding_dim)
        self.residual_joint_embedding = nn.Embedding(NUM_JOINTS, embedding_dim)
        residual_input_dim = (
            3 + 3 + 3 + 3
            + 1 + 2 + 1
            + self.object_embedding_dim
            + self.action_embedding_dim
            + 2 * embedding_dim
        )
        self.residual_decoder = nn.Sequential(
            nn.LayerNorm(residual_input_dim),
            nn.Linear(residual_input_dim, self.residual_hidden_dim),
            nn.GELU(),
            nn.Linear(self.residual_hidden_dim, self.residual_hidden_dim),
            nn.GELU(),
            nn.Linear(self.residual_hidden_dim, 3),
        )
        nn.init.zeros_(self.residual_decoder[-1].weight)
        nn.init.zeros_(self.residual_decoder[-1].bias)
        self.train(self.training)

    def set_backbone_trainable(self, trainable: bool) -> None:
        del trainable
        StereoInterFieldV2Model.set_backbone_trainable(self, False)

    def train(self, mode: bool = True):
        super().train(mode)
        for name in getattr(self, "_frozen_module_names", ()):
            self._modules[name].eval()
        return self

    def _drop_view(self, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def _token_coordinates(
        grid: tuple[int, int],
        padding: tuple[int, int],
        padded_size: tuple[int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        grid_height, grid_width = grid
        padded_height, padded_width = padded_size
        pad_left, pad_top = padding
        ys = (
            (torch.arange(grid_height, device=device, dtype=dtype) + 0.5)
            * float(padded_height)
            / float(grid_height)
            - float(pad_top)
        )
        xs = (
            (torch.arange(grid_width, device=device, dtype=dtype) + 0.5)
            * float(padded_width)
            / float(grid_width)
            - float(pad_left)
        )
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((xx, yy), dim=-1).reshape(-1, 2)

    def _heatmap(
        self,
        tokens: torch.Tensor,
        conditioning: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = tokens.float()
            conditioning = conditioning.float()
            token_features = self.object_token_projection(tokens)
            query = self.object_query_projection(conditioning)
            logits = (
                (token_features * query.unsqueeze(1)).sum(dim=-1)
                / math.sqrt(float(self.locator_dim))
                + self.object_token_bias(tokens).squeeze(-1)
            ).clamp(-40.0, 40.0)
            probability = logits.softmax(dim=-1)
            center = probability @ coordinates.to(probability)
        return logits, center

    @staticmethod
    def _project_center(
        center_camera0: torch.Tensor,
        intrinsics: torch.Tensor,
        relative_transform: torch.Tensor,
        target_scale_mm: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        center_camera0 = torch.nan_to_num(
            center_camera0.float(), nan=0.0, posinf=20.0, neginf=-20.0
        ).clamp(-20.0, 20.0)
        rotation = torch.nan_to_num(
            relative_transform[:, :, :3, :3].float(),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        translation = (
            torch.nan_to_num(
                relative_transform[:, :, :3, 3].float(),
                nan=0.0,
                posinf=2000.0,
                neginf=-2000.0,
            )
            / float(target_scale_mm)
        )
        center_view = (
            torch.einsum("bvij,bj->bvi", rotation, center_camera0) + translation
        )
        center_view = torch.nan_to_num(
            center_view, nan=0.0, posinf=20.0, neginf=-20.0
        ).clamp(-20.0, 20.0)
        intrinsics = torch.nan_to_num(
            intrinsics.float(), nan=0.0, posinf=4096.0, neginf=-4096.0
        )
        homogeneous = torch.einsum("bvij,bvj->bvi", intrinsics, center_view)
        depth = center_view[..., 2]
        pixels = homogeneous[..., :2] / depth.clamp_min(0.5).unsqueeze(-1)
        pixels = torch.nan_to_num(
            pixels, nan=0.0, posinf=4096.0, neginf=-4096.0
        ).clamp(-4096.0, 4096.0)
        return pixels, depth

    @staticmethod
    def _triangulate_center(
        pixels: torch.Tensor,
        intrinsics: torch.Tensor,
        relative_transform: torch.Tensor,
        target_scale_mm: float,
    ) -> torch.Tensor:
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            pixels = pixels.float()
            intrinsics = intrinsics.float()
            relative_transform = relative_transform.float()
            homogeneous = torch.cat(
                (pixels, torch.ones_like(pixels[..., :1])), dim=-1
            )
            rays = torch.linalg.solve(intrinsics, homogeneous.unsqueeze(-1)).squeeze(-1)
            rays = F.normalize(rays, dim=-1)

            rotation = relative_transform[:, 1, :3, :3]
            translation = relative_transform[:, 1, :3, 3] / float(target_scale_mm)
            ray0 = rays[:, 0]
            ray1 = F.normalize(
                torch.einsum("bij,bj->bi", rotation.transpose(1, 2), rays[:, 1]),
                dim=-1,
            )
            camera1_center = -torch.einsum(
                "bij,bj->bi", rotation.transpose(1, 2), translation
            )
            matrix = torch.stack((ray0, -ray1), dim=-1)
            normal = matrix.transpose(1, 2) @ matrix
            identity = torch.eye(
                2, device=normal.device, dtype=normal.dtype
            ).unsqueeze(0)
            rhs = matrix.transpose(1, 2) @ camera1_center.unsqueeze(-1)
            distances = torch.linalg.solve(normal + 1e-5 * identity, rhs).squeeze(-1)
            point0 = distances[:, 0:1] * ray0
            point1 = camera1_center + distances[:, 1:2] * ray1
            center = 0.5 * (point0 + point1)
            return torch.nan_to_num(center, nan=0.0, posinf=20.0, neginf=-20.0).clamp(
                -20.0, 20.0
            )

    def _refine_outputs(
        self, outputs: dict[str, torch.Tensor], **context
    ) -> dict[str, torch.Tensor]:
        batch = int(context["batch"])
        steps = int(context["steps"])
        center_step = steps // 2
        patch0 = context["patch0"].reshape(batch, steps, *context["patch0"].shape[1:])[
            :, center_step
        ]
        patch1 = context["patch1"].reshape(batch, steps, *context["patch1"].shape[1:])[
            :, center_step
        ]
        object_features = context["object_features"].reshape(batch, steps, -1)[
            :, center_step
        ]
        action_features = context["action_features"].reshape(batch, steps, -1)[
            :, center_step
        ]
        conditioning = torch.cat((object_features, action_features), dim=-1)

        coordinates0 = self._token_coordinates(
            context["grid0"],
            context["padding0"],
            context["padded_size0"],
            device=patch0.device,
            dtype=patch0.dtype,
        )
        coordinates1 = self._token_coordinates(
            context["grid1"],
            context["padding1"],
            context["padded_size1"],
            device=patch1.device,
            dtype=patch1.dtype,
        )
        logits0, center0 = self._heatmap(patch0, conditioning, coordinates0)
        logits1, center1 = self._heatmap(patch1, conditioning, coordinates1)
        if logits0.shape[-1] != logits1.shape[-1]:
            raise ValueError("The two object heatmaps must use equal patch grids")
        center_pixels = torch.stack((center0, center1), dim=1)
        center_intrinsics = context["camera_intrinsics"].reshape(
            batch, steps, 2, 3, 3
        )[:, center_step]
        center_transform = context["relative_transform"].reshape(
            batch, steps, 2, 4, 4
        )[:, center_step]
        triangulated_center = (
            self._triangulate_center(
                center_pixels, center_intrinsics, center_transform, self.target_scale_mm
            )
            .to(patch0.dtype)
            .detach()
        )
        image_height, image_width = context["image_size"]
        image_scale = center_pixels.new_tensor(
            [float(image_width), float(image_height)]
        )
        base_translation = outputs["object_translation_camera"]
        translation_input = torch.cat(
            (
                base_translation.float(),
                triangulated_center,
                (center_pixels / image_scale).flatten(start_dim=1),
                patch0.float().mean(dim=1),
                patch1.float().mean(dim=1),
                object_features.float(),
                action_features.float(),
            ),
            dim=-1,
        )
        translation_input = torch.nan_to_num(
            translation_input, nan=0.0, posinf=20.0, neginf=-20.0
        ).clamp(-20.0, 20.0)
        with torch.autocast(device_type=translation_input.device.type, enabled=False):
            translation_residual = torch.tanh(
                self.translation_decoder(translation_input.float())
            ) * (self.translation_limit_mm / self.target_scale_mm)
        raw_center_camera = (
            torch.nan_to_num(
                base_translation.float(), nan=0.0, posinf=20.0, neginf=-20.0
            )
            + translation_residual
        )
        center_camera = torch.cat(
            (
                raw_center_camera[:, :2].clamp(-20.0, 20.0),
                raw_center_camera[:, 2:3].clamp(0.5, 20.0),
            ),
            dim=-1,
        )
        reprojected_pixels, _ = self._project_center(
            center_camera, center_intrinsics, center_transform, self.target_scale_mm
        )

        base_prediction = outputs["prediction"]
        joints = outputs["center_joints"]
        center_expanded = center_camera[:, None, None, :].expand_as(joints)
        joint_confidence = context["joint_confidence"].reshape(
            batch, steps, NUM_HANDS, NUM_JOINTS
        )[:, center_step]
        view_confidence = context["joint_view_confidence"].reshape(
            batch, steps, NUM_HANDS, NUM_JOINTS, 2
        )[:, center_step]
        crop_confidence = context["crop_confidence"].reshape(
            batch, steps, NUM_HANDS
        )[:, center_step, :, None, None].expand(-1, -1, NUM_JOINTS, -1)
        object_joint = object_features[:, None, None, :].expand(
            -1, NUM_HANDS, NUM_JOINTS, -1
        )
        action_joint = action_features[:, None, None, :].expand(
            -1, NUM_HANDS, NUM_JOINTS, -1
        )
        hand_embedding = self.residual_hand_embedding(
            torch.arange(NUM_HANDS, device=joints.device)
        )[None, :, None, :].expand(batch, -1, NUM_JOINTS, -1)
        joint_embedding = self.residual_joint_embedding(
            torch.arange(NUM_JOINTS, device=joints.device)
        )[None, None, :, :].expand(batch, NUM_HANDS, -1, -1)
        residual_input = torch.cat(
            (
                base_prediction.float(),
                joints.float(),
                center_expanded - joints,
                center_expanded,
                joint_confidence.float().unsqueeze(-1),
                view_confidence.float(),
                crop_confidence.float(),
                object_joint.float(),
                action_joint.float(),
                hand_embedding.float(),
                joint_embedding.float(),
            ),
            dim=-1,
        )
        residual_input = torch.nan_to_num(
            residual_input, nan=0.0, posinf=20.0, neginf=-20.0
        ).clamp(-20.0, 20.0)
        with torch.autocast(device_type=residual_input.device.type, enabled=False):
            residual = torch.tanh(
                self.residual_decoder(residual_input.float())
            ) * (self.residual_limit_mm / self.target_scale_mm)

        outputs["base_prediction"] = base_prediction
        outputs["residual_prediction"] = residual
        outputs["prediction"] = base_prediction + residual
        outputs["object_center_logits"] = torch.stack((logits0, logits1), dim=1)
        outputs["object_center_token_xy"] = torch.stack(
            (coordinates0, coordinates1), dim=0
        ).to(center_pixels)
        outputs["object_center_uv"] = center_pixels
        outputs["object_center_reprojected_uv"] = reprojected_pixels
        outputs["object_center_camera"] = center_camera
        outputs["object_center_triangulated_camera"] = triangulated_center
        outputs["object_translation_residual"] = translation_residual
        outputs["object_center_intrinsics"] = center_intrinsics
        outputs["object_center_transform"] = center_transform
        outputs["object_image_size"] = center_pixels.new_tensor(context["image_size"])
        return outputs

    def additional_losses(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
        hand_mask: torch.Tensor,
        object_index: torch.Tensor,
        object_rotation_camera: torch.Tensor,
        object_translation_camera: torch.Tensor,
        object_pose_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del target, object_index, object_rotation_camera
        zero = outputs["prediction"].new_zeros(())
        valid_center = object_pose_valid.to(torch.bool) & torch.isfinite(
            object_translation_camera
        ).all(dim=-1)
        center_3d = zero
        center_2d = zero
        reprojection = zero
        center_3d_ade = zero
        center_2d_error_pixels = zero
        reprojection_error_pixels = zero
        if valid_center.any():
            prediction_3d = outputs["object_center_camera"]
            center_3d_ade = torch.linalg.vector_norm(
                prediction_3d[valid_center]
                - object_translation_camera[valid_center].to(prediction_3d),
                dim=-1,
            ).mean()
            center_3d = F.smooth_l1_loss(
                prediction_3d[valid_center],
                object_translation_camera[valid_center].to(prediction_3d),
                beta=0.1,
            )
            target_uv, target_depth = self._project_center(
                object_translation_camera.to(prediction_3d),
                outputs["object_center_intrinsics"],
                outputs["object_center_transform"],
                self.target_scale_mm,
            )
            image_height, image_width = outputs["object_image_size"].unbind()
            visible = (
                valid_center[:, None]
                & (target_depth > 1e-3)
                & (target_uv[..., 0] >= 0.0)
                & (target_uv[..., 0] <= image_width - 1.0)
                & (target_uv[..., 1] >= 0.0)
                & (target_uv[..., 1] <= image_height - 1.0)
            )
            if visible.any():
                coordinates = outputs["object_center_token_xy"][None]
                squared_distance = (
                    (coordinates - target_uv[:, :, None, :]).square().sum(dim=-1)
                )
                target_probability = (
                    -squared_distance / (2.0 * self.heatmap_sigma_pixels**2)
                ).softmax(dim=-1)
                log_target = target_probability.clamp_min(1e-8).log()
                log_prediction = outputs["object_center_logits"].log_softmax(dim=-1)
                kl = (target_probability * (log_target - log_prediction)).sum(dim=-1)
                scale = target_uv.new_tensor([image_width, image_height])
                coordinate_error = F.smooth_l1_loss(
                    outputs["object_center_uv"] / scale,
                    target_uv / scale,
                    reduction="none",
                    beta=0.02,
                ).mean(dim=-1)
                center_2d_error_pixels = torch.linalg.vector_norm(
                    outputs["object_center_uv"] - target_uv, dim=-1
                )[visible].mean()
                center_2d = (kl[visible] + coordinate_error[visible]).mean()
                reprojection_error = F.smooth_l1_loss(
                    outputs["object_center_reprojected_uv"] / scale,
                    outputs["object_center_uv"].detach() / scale,
                    reduction="none",
                    beta=0.02,
                ).mean(dim=-1)
                reprojection_error_pixels = torch.linalg.vector_norm(
                    outputs["object_center_reprojected_uv"]
                    - outputs["object_center_uv"].detach(),
                    dim=-1,
                )[visible].mean()
                reprojection = reprojection_error[visible].mean()

        residual_norm = torch.linalg.vector_norm(
            outputs["residual_prediction"], dim=-1
        )
        residual_mask = hand_mask.unsqueeze(-1)
        residual = (residual_norm * residual_mask).sum() / (
            residual_mask.sum() * NUM_JOINTS
        ).clamp_min(1.0)
        auxiliary_total = (
            self.center_3d_weight * center_3d
            + self.center_2d_weight * center_2d
            + self.reprojection_weight * reprojection
            + self.residual_weight * residual
        )
        return {
            "auxiliary_total": auxiliary_total,
            "object_center_3d": center_3d,
            "object_center_3d_ade": center_3d_ade,
            "object_center_2d": center_2d,
            "object_center_2d_error_pixels": center_2d_error_pixels,
            "object_reprojection": reprojection,
            "object_reprojection_error_pixels": reprojection_error_pixels,
            "residual_norm": residual,
        }

    def checkpoint_metadata(self) -> dict[str, object]:
        metadata = super().checkpoint_metadata()
        metadata.update(
            {
                "model_version": "v3",
                "v3_variant": "stereo_object_center_bounded_residual",
                "locator_dim": self.locator_dim,
                "residual_hidden_dim": self.residual_hidden_dim,
                "residual_limit_mm": self.residual_limit_mm,
                "translation_limit_mm": self.translation_limit_mm,
                "heatmap_sigma_pixels": self.heatmap_sigma_pixels,
                "center_3d_weight": self.center_3d_weight,
                "center_2d_weight": self.center_2d_weight,
                "reprojection_weight": self.reprojection_weight,
                "residual_weight": self.residual_weight,
            }
        )
        return metadata


def build_model(
    version: str,
    object_aliases: Sequence[str],
    action_aliases: Sequence[str],
    **kwargs,
) -> StereoInterFieldV2Model:
    """Instantiate either the V2 or V3 model by version string."""
    normalized = version.lower()
    if normalized == "v2":
        return StereoInterFieldV2Model(object_aliases, action_aliases, **kwargs)
    if normalized == "v3":
        return StereoInterFieldV3Model(object_aliases, action_aliases, **kwargs)
    raise ValueError(f"Unsupported model version: {version!r} (expected 'v2' or 'v3')")


def compute_interfield_loss(
    model: StereoInterFieldV2Model,
    outputs: dict[str, torch.Tensor],
    target: torch.Tensor,
    hand_mask: torch.Tensor,
    object_index: torch.Tensor,
    object_rotation_camera: torch.Tensor,
    object_translation_camera: torch.Tensor,
    object_pose_valid: torch.Tensor,
    hand_weights: torch.Tensor | None = None,
    *,
    direct_weight: float = 0.25,
    cad_field_weight: float = 0.15,
    surface_weight: float = 0.08,
    pose_weight: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Compute primary ADE, direct/CAD branches, surface Chamfer, pose, and V3 auxiliary losses."""
    primary = masked_ade_loss(outputs["prediction"], target, hand_mask, hand_weights)
    direct = masked_ade_loss(
        outputs["direct_prediction"], target, hand_mask, hand_weights
    )
    cad_field = masked_ade_loss(
        outputs["cad_prediction"], target, hand_mask, hand_weights
    )
    valid = object_pose_valid.to(torch.bool)
    zero = primary.new_zeros(())
    surface = zero
    pose = zero
    if valid.any():
        gt_cad = model.cad_points[object_index[valid]]
        gt_surface = model.transform_cad(
            gt_cad,
            object_rotation_camera[valid],
            object_translation_camera[valid],
        )
        predicted_surface = outputs["predicted_surface"][valid]
        surface_distances = torch.cdist(
            predicted_surface.float(), gt_surface.float()
        )
        chamfer = 0.5 * (
            surface_distances.min(dim=-1).values.mean()
            + surface_distances.min(dim=-2).values.mean()
        )
        predicted_contacts = (
            outputs["center_joints"][valid] + outputs["prediction"][valid]
        ).reshape(-1, NUM_HANDS * NUM_JOINTS, 3)
        endpoint_distance = (
            torch.cdist(predicted_contacts.float(), gt_surface.float())
            .min(dim=-1)
            .values.reshape(-1, NUM_HANDS, NUM_JOINTS)
        )
        endpoint_mask = hand_mask[valid].unsqueeze(-1)
        endpoint = (endpoint_distance * endpoint_mask).sum() / (
            endpoint_mask.sum() * NUM_JOINTS
        ).clamp_min(1.0)
        surface = chamfer.to(primary.dtype) + endpoint.to(primary.dtype)
        rotation_error = (
            outputs["object_rotation_camera"][valid]
            - object_rotation_camera[valid]
        ).square().mean()
        translation_error = F.smooth_l1_loss(
            outputs["object_translation_camera"][valid],
            object_translation_camera[valid],
        )
        pose = rotation_error + translation_error

    total = (
        primary
        + direct_weight * direct
        + cad_field_weight * cad_field
        + surface_weight * surface
        + pose_weight * pose
    )
    additional = model.additional_losses(
        outputs,
        target,
        hand_mask,
        object_index,
        object_rotation_camera,
        object_translation_camera,
        object_pose_valid,
    )
    total = total + additional.get("auxiliary_total", zero)
    losses = {
        "total": total,
        "primary_ade": primary,
        "direct_ade": direct,
        "cad_ade": cad_field,
        "surface": surface,
        "pose": pose,
        "cad_gate": outputs["cad_blend_gate"].mean(),
    }
    losses.update(
        {key: value for key, value in additional.items() if key != "auxiliary_total"}
    )
    return losses
