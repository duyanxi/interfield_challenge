"""Unified inference entrypoint for Stereo-InterField V2 and V3 checkpoints."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from show3d.dataset import Show3DFrameRef, Show3DPaths
from show3d.interaction_field import PredictionRecord, write_submission_jsonl

from .data import (
    StereoInterFieldDataset,
    collate_batch,
    read_rotation_world_from_camera,
)
from .models import StereoInterFieldV2Model, build_model
from .train import resolve_device


def camera_to_world(field_camera: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return field_camera @ rotation.T


def detect_model_version(checkpoint: dict, override: str = "auto") -> str:
    if override != "auto":
        return override
    if checkpoint.get("model_version") in ("v2", "v3"):
        return str(checkpoint["model_version"])
    arch = str(checkpoint.get("arch", ""))
    if "v3" in arch or "v3_variant" in checkpoint:
        return "v3"
    return "v2"


def checkpoint_model_kwargs(
    checkpoint: dict,
    *,
    version: str,
    dinov2_checkpoint: Path | None = None,
    dinov2_repo: Path | None = None,
) -> dict:
    kwargs = {
        "pretrained": False,
        "dinov2_model": checkpoint.get("dinov2_model", "dinov2_vits14_reg"),
        "dinov2_checkpoint": (
            str(dinov2_checkpoint)
            if dinov2_checkpoint is not None
            else checkpoint.get("dinov2_checkpoint")
        ),
        "dinov2_repo": None if dinov2_repo is None else str(dinov2_repo),
        "spatial_feature_dim": checkpoint.get("spatial_feature_dim", 256),
        "spatial_pool_size": checkpoint.get("spatial_pool_size", 4),
        "feature_dim": checkpoint.get("feature_dim", 512),
        "object_embedding_dim": checkpoint.get("object_embedding_dim", 64),
        "action_embedding_dim": checkpoint.get("action_embedding_dim", 32),
        "mano_input_dim": checkpoint.get("mano_input_dim", 160),
        "mano_feature_dim": checkpoint.get("mano_feature_dim", 128),
        "cad_feature_dim": checkpoint.get("cad_feature_dim", 128),
        "pose_feature_dim": checkpoint.get("pose_feature_dim", 128),
        "decoder_layers": checkpoint.get("decoder_layers", 2),
        "attention_heads": checkpoint.get("attention_heads", 8),
        "temporal_heads": checkpoint.get("temporal_heads", 8),
        "temporal_layers": checkpoint.get("temporal_layers", 1),
        "epipolar_samples": checkpoint.get("epipolar_samples", 8),
        "roi_radius_pixels": checkpoint.get("roi_radius_pixels", 42.0),
        "roi_grid_size": checkpoint.get("roi_grid_size", 3),
        "cad_samples": checkpoint.get("cad_samples", 128),
        "target_scale_mm": checkpoint.get("target_scale_mm", 100.0),
        "dropout": checkpoint.get("dropout", 0.2),
        "view_dropout": checkpoint.get("view_dropout", 0.05),
    }
    if version == "v3":
        kwargs.update(
            {
                "locator_dim": checkpoint.get("locator_dim", 256),
                "residual_hidden_dim": checkpoint.get("residual_hidden_dim", 128),
                "residual_limit_mm": checkpoint.get("residual_limit_mm", 10.0),
                "translation_limit_mm": checkpoint.get("translation_limit_mm", 250.0),
                "heatmap_sigma_pixels": checkpoint.get("heatmap_sigma_pixels", 28.0),
                "center_3d_weight": checkpoint.get("center_3d_weight", 0.30),
                "center_2d_weight": checkpoint.get("center_2d_weight", 0.10),
                "reprojection_weight": checkpoint.get("reprojection_weight", 0.05),
                "residual_weight": checkpoint.get("residual_weight", 0.02),
            }
        )
    return kwargs


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    *,
    model_version: str = "auto",
    dinov2_checkpoint: Path | None = None,
    dinov2_repo: Path | None = None,
) -> tuple[StereoInterFieldV2Model, dict, str]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    version = detect_model_version(checkpoint, override=model_version)
    model = build_model(
        version,
        checkpoint["object_aliases"],
        checkpoint["action_aliases"],
        **checkpoint_model_kwargs(
            checkpoint,
            version=version,
            dinov2_checkpoint=dinov2_checkpoint,
            dinov2_repo=dinov2_repo,
        ),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint, version


def forward_model(model: StereoInterFieldV2Model, batch: dict, device: torch.device):
    def moved(key: str):
        return batch[key].to(device, non_blocking=True)

    return model(
        moved("image0"),
        moved("image1"),
        moved("crop_confidence"),
        moved("stereo_joints"),
        moved("stereo_joint_confidence"),
        moved("stereo_hand_confidence"),
        moved("relative_transform"),
        moved("camera_intrinsics"),
        moved("joint_pixels"),
        moved("joint_view_confidence"),
        moved("mano_features"),
        moved("mano_valid"),
        moved("object_index"),
        moved("action_index"),
        moved("temporal_valid"),
    )


@torch.no_grad()
def predict_frames_dir(
    model: StereoInterFieldV2Model,
    checkpoint: dict,
    frames_dir0: Path,
    frames_dir1: Path | None,
    root: Path,
    stereo_joints: Path,
    mano: Path,
    boxes: Path,
    subjects: list[str] | None,
    batch_size: int,
    workers: int,
    device: torch.device,
    limit: int | None,
    allow_synthesized_calibration: bool,
    min_temporal_valid_rate: float,
) -> list[PredictionRecord]:
    dataset = StereoInterFieldDataset(
        frames_dir0,
        root,
        frames_dir1=frames_dir1,
        object_aliases=checkpoint["object_aliases"],
        action_aliases=checkpoint["action_aliases"],
        stereo_joints=stereo_joints,
        mano=mano,
        boxes=boxes,
        subjects=subjects,
        image_width=checkpoint["image_width"],
        image_height=checkpoint["image_height"],
        target_scale_mm=checkpoint["target_scale_mm"],
        temporal_radius=checkpoint.get("temporal_radius", 1),
        temporal_stride=checkpoint.get("temporal_stride", 12),
        box_context_scale=checkpoint.get("box_context_scale", 1.5),
        train=False,
        require_labels=False,
        limit=limit,
    )
    valid_rate = dataset.temporal_neighbor_valid_rate()
    print(
        f"Temporal stride={dataset.temporal_stride} | neighbor valid={valid_rate:.2%}",
        flush=True,
    )
    if dataset.temporal_radius > 0 and valid_rate < min_temporal_valid_rate:
        raise RuntimeError(
            f"Temporal neighbor coverage {valid_rate:.2%} is below "
            f"{min_temporal_valid_rate:.2%}"
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_batch,
        persistent_workers=workers > 0,
    )
    paths = Show3DPaths(root)
    calibration_cache: dict = {}
    records: list[PredictionRecord] = []
    scale = float(checkpoint["target_scale_mm"])
    started = time.monotonic()
    for batch_index, batch in enumerate(loader, start=1):
        prediction = forward_model(model, batch, device).cpu().numpy() * scale
        for fields_camera, meta in zip(prediction, batch["meta"]):
            frame_ref = Show3DFrameRef(
                subject_id=meta["subject_id"],
                scene_id=meta["scene_id"],
                frame_index=meta["frame_index"],
                object_alias=meta["object_alias"],
            )
            rotation = read_rotation_world_from_camera(
                paths.camera_calibration_path(frame_ref, "headset0"),
                meta["frame_index"],
                calibration_cache,
                allow_synthesized=allow_synthesized_calibration,
            )
            if rotation is None:
                continue
            records.append(
                PredictionRecord(
                    sample_id=meta["sample_id"],
                    fields={
                        "left_to_object": camera_to_world(fields_camera[0], rotation),
                        "right_to_object": camera_to_world(fields_camera[1], rotation),
                    },
                )
            )
        if batch_index % 50 == 0:
            elapsed = max(time.monotonic() - started, 1e-6)
            done = min(batch_index * batch_size, len(dataset))
            print(f"[{done}/{len(dataset)}] {done / elapsed:.1f} samples/s", flush=True)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model-version",
        choices=("auto", "v2", "v3"),
        default="auto",
        help="Override checkpoint architecture detection.",
    )
    parser.add_argument("--frames-dir0", type=Path, default=None)
    parser.add_argument("--frames-dir1", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--stereo-joints", type=Path, default=None)
    parser.add_argument("--mano", type=Path, default=None)
    parser.add_argument("--boxes", type=Path, default=None)
    parser.add_argument("--dinov2-checkpoint", type=Path, default=None)
    parser.add_argument("--dinov2-repo", type=Path, default=None)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temporal-stride", type=int, default=None)
    parser.add_argument("--min-temporal-valid-rate", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-synthesized-calibration", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.temporal_stride is not None and args.temporal_stride < 1:
        parser.error("--temporal-stride must be positive")
    if not 0.0 <= args.min_temporal_valid_rate <= 1.0:
        parser.error("--min-temporal-valid-rate must be in [0, 1]")

    device = resolve_device(args.device)
    model, checkpoint, version = load_model(
        args.checkpoint,
        device,
        model_version=args.model_version,
        dinov2_checkpoint=args.dinov2_checkpoint,
        dinov2_repo=args.dinov2_repo,
    )
    frames_dir0 = args.frames_dir0 or Path(checkpoint["frames_dir0"])
    frames_dir1 = args.frames_dir1
    if frames_dir1 is None and checkpoint.get("frames_dir1"):
        frames_dir1 = Path(checkpoint["frames_dir1"])
    root = args.root or Path(checkpoint["root"])
    stereo_joints = args.stereo_joints or Path(checkpoint["stereo_joints"])
    mano = args.mano or Path(checkpoint["mano"])
    boxes = args.boxes or Path(checkpoint["boxes"])
    stored_stride = checkpoint.get("temporal_stride", 12)
    if args.temporal_stride is not None:
        checkpoint["temporal_stride"] = args.temporal_stride

    print(
        f"Model={version} Device={device} checkpoint_stride={stored_stride} "
        f"evaluation_stride={checkpoint.get('temporal_stride', stored_stride)}",
        flush=True,
    )
    records = predict_frames_dir(
        model,
        checkpoint,
        frames_dir0,
        frames_dir1,
        root,
        stereo_joints,
        mano,
        boxes,
        args.subjects,
        args.batch_size,
        args.workers,
        device,
        args.limit,
        args.allow_synthesized_calibration,
        args.min_temporal_valid_rate,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_submission_jsonl(args.out, records)
    print(f"Wrote {len(records)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
