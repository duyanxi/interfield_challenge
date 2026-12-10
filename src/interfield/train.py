"""Unified training entrypoint for Stereo-InterField V2 and V3."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .backbone import (
    DINOV2_DEFAULT_MODEL,
    DINOV2_DEFAULT_POOL_SIZE,
    DINOV2_DEFAULT_SPATIAL_DIM,
)
from .data import (
    TENSOR_KEYS,
    StereoInterFieldDataset,
    collate_batch,
    discover_action_aliases,
    discover_object_aliases,
    discover_subjects,
)
from .ema import ModelEMA
from .models import (
    StereoInterFieldV2Model,
    build_model,
    compute_interfield_loss,
)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is unavailable")
        return torch.device("cuda")
    if value.isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError(
                "A CUDA device index was requested but CUDA is unavailable"
            )
        return torch.device(f"cuda:{value}")
    return torch.device(value)


def make_loader(dataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        drop_last=shuffle,
        collate_fn=collate_batch,
        persistent_workers=workers > 0,
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: batch[key].to(device, non_blocking=True) for key in TENSOR_KEYS}


def forward_model(model: torch.nn.Module, tensors: dict, *, return_aux: bool):
    return model(
        tensors["image0"],
        tensors["image1"],
        tensors["crop_confidence"],
        tensors["stereo_joints"],
        tensors["stereo_joint_confidence"],
        tensors["stereo_hand_confidence"],
        tensors["relative_transform"],
        tensors["camera_intrinsics"],
        tensors["joint_pixels"],
        tensors["joint_view_confidence"],
        tensors["mano_features"],
        tensors["mano_valid"],
        tensors["object_index"],
        tensors["action_index"],
        tensors["temporal_valid"],
        return_aux=return_aux,
    )


@torch.no_grad()
def evaluate(
    model: StereoInterFieldV2Model,
    loader: DataLoader,
    device: torch.device,
    target_scale_mm: float,
) -> dict[str, float]:
    model.eval()
    sums = np.zeros(2, dtype=np.float64)
    counts = np.zeros(2, dtype=np.int64)
    gate_sum = 0.0
    samples = 0
    for batch in loader:
        tensors = move_batch(batch, device)
        outputs = forward_model(model, tensors, return_aux=True)
        prediction = outputs["prediction"]
        per_hand = torch.linalg.vector_norm(
            prediction - tensors["target"], dim=-1
        ).mean(dim=-1)
        sums += (
            (per_hand * tensors["hand_mask"]).sum(dim=0).cpu().numpy()
            * target_scale_mm
        )
        counts += tensors["hand_mask"].sum(dim=0).cpu().numpy().astype(np.int64)
        gate_sum += float(outputs["cad_blend_gate"].mean()) * prediction.shape[0]
        samples += prediction.shape[0]
    per_side = sums / np.maximum(counts, 1)
    valid_sides = counts > 0
    return {
        "left_ade_mm": float(per_side[0]),
        "right_ade_mm": float(per_side[1]),
        "mean_ade_mm": float(per_side[valid_sides].mean()),
        "left_hands": int(counts[0]),
        "right_hands": int(counts[1]),
        "cad_gate": gate_sum / max(samples, 1),
    }


def load_compatible_checkpoint(
    model: StereoInterFieldV2Model, path: Path
) -> tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source = checkpoint.get("model_state", checkpoint)
    current = model.state_dict()
    compatible = {
        key: value
        for key, value in source.items()
        if key in current and current[key].shape == value.shape
    }
    model.load_state_dict(compatible, strict=False)
    return len(compatible), len(current)


def audit_clean_validation(
    args: argparse.Namespace,
    train_subjects: list[str],
    val_subjects: list[str],
) -> dict | None:
    """Reject learned inputs that have seen an outer validation subject."""
    if not args.strict_clean_val:
        return None
    if not val_subjects:
        raise ValueError("--strict-clean-val requires at least one validation subject")

    train_set = set(train_subjects)
    val_set = set(val_subjects)
    overlap = train_set & val_set
    if overlap:
        raise ValueError(f"Model train/validation subject overlap: {sorted(overlap)}")

    base_provenance: dict | None = None
    if args.base_checkpoint is not None:
        base = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(base, dict) or "train_subjects" not in base:
            raise ValueError(
                "Strict clean validation requires subject metadata in the "
                f"base checkpoint: {args.base_checkpoint}"
            )
        base_train = set(map(str, base.get("train_subjects", [])))
        base_val = set(map(str, base.get("val_subjects", [])))
        base_overlap = (base_train | base_val) & val_set
        if base_overlap:
            raise ValueError(
                "Base checkpoint has seen outer validation subjects: "
                f"{sorted(base_overlap)}"
            )
        base_provenance = {
            "path": str(args.base_checkpoint.resolve()),
            "train_subjects": sorted(base_train),
            "val_subjects": sorted(base_val),
        }

    boxes_provenance_path = (
        args.boxes_provenance
        if args.boxes_provenance is not None
        else args.boxes.with_suffix(".provenance.json")
    )
    if not boxes_provenance_path.is_file():
        raise ValueError(
            f"Strict clean validation requires detector provenance: {boxes_provenance_path}"
        )
    boxes_provenance = json.loads(boxes_provenance_path.read_text())
    detector_train = set(
        map(
            str,
            boxes_provenance.get(
                "detector_train_subjects",
                boxes_provenance.get("train_subjects", []),
            ),
        )
    )
    detector_val = set(
        map(
            str,
            boxes_provenance.get(
                "detector_val_subjects",
                boxes_provenance.get("val_subjects", []),
            ),
        )
    )
    excluded = set(map(str, boxes_provenance.get("excluded_subjects", [])))
    if not detector_train:
        raise ValueError(
            f"Detector provenance has no training subjects: {boxes_provenance_path}"
        )
    detector_overlap = (detector_train | detector_val) & val_set
    if detector_overlap:
        raise ValueError(
            "Detector training/selection has seen outer validation subjects: "
            f"{sorted(detector_overlap)}"
        )
    undeclared_exclusions = val_set - excluded
    if undeclared_exclusions:
        raise ValueError(
            "Detector provenance does not declare outer validation subjects as "
            f"excluded: {sorted(undeclared_exclusions)}"
        )
    unexpected_detector_subjects = (detector_train | detector_val) - train_set
    if unexpected_detector_subjects:
        raise ValueError(
            "Detector provenance contains subjects outside the model training fold: "
            f"{sorted(unexpected_detector_subjects)}"
        )
    missing_detector_subjects = train_set - (detector_train | detector_val)
    if missing_detector_subjects:
        raise ValueError(
            "Detector provenance is missing model-training subjects: "
            f"{sorted(missing_detector_subjects)}"
        )

    audit = {
        "strict_clean_val": True,
        "model_train_subjects": sorted(train_set),
        "outer_val_subjects": sorted(val_set),
        "base_checkpoint": base_provenance,
        "boxes": str(args.boxes.resolve()),
        "boxes_provenance": str(boxes_provenance_path.resolve()),
        "detector_train_subjects": sorted(detector_train),
        "detector_val_subjects": sorted(detector_val),
        "detector_excluded_subjects": sorted(excluded),
    }
    print(
        "Strict clean validation passed | "
        f"model_train={len(train_set)} detector_train={len(detector_train)} "
        f"outer_val={sorted(val_set)} base={'none' if base_provenance is None else 'clean'}",
        flush=True,
    )
    return audit


def make_wandb(args: argparse.Namespace):
    if args.wandb_project is None or args.wandb_mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as error:
        raise RuntimeError(
            "wandb is required when --wandb-project is set; install with: pip install '.[wandb]'"
        ) from error
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        mode=args.wandb_mode,
        config={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-version",
        choices=("v2", "v3"),
        default="v2",
        help="Model architecture: v2 (joint-anchored stereo-temporal + CAD) or v3 (frozen V2 + stereo object-center refinement).",
    )
    parser.add_argument("--frames-dir0", type=Path, required=True)
    parser.add_argument("--frames-dir1", type=Path, default=None)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stereo-joints", type=Path, required=True)
    parser.add_argument("--mano", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--boxes-provenance", type=Path, default=None)
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--strict-clean-val", action="store_true")
    parser.add_argument("--val-subjects", nargs="*", default=["XYZ109", "LYA722"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--temporal-radius", type=int, default=1)
    parser.add_argument("--temporal-stride", type=int, default=12)
    parser.add_argument("--target-scale-mm", type=float, default=100.0)
    parser.add_argument("--box-context-scale", type=float, default=1.5)
    parser.add_argument("--box-jitter", type=float, default=0.05)

    # V2 architecture parameters
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--object-embedding-dim", type=int, default=64)
    parser.add_argument("--action-embedding-dim", type=int, default=32)
    parser.add_argument("--mano-feature-dim", type=int, default=128)
    parser.add_argument("--cad-feature-dim", type=int, default=128)
    parser.add_argument("--pose-feature-dim", type=int, default=128)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--temporal-heads", type=int, default=8)
    parser.add_argument("--temporal-layers", type=int, default=1)
    parser.add_argument("--epipolar-samples", type=int, default=8)
    parser.add_argument("--roi-radius-pixels", type=float, default=42.0)
    parser.add_argument("--roi-grid-size", type=int, default=3)
    parser.add_argument("--cad-samples", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--view-dropout", type=float, default=0.05)

    # V3 object-center refinement parameters
    parser.add_argument("--locator-dim", type=int, default=256)
    parser.add_argument("--residual-hidden-dim", type=int, default=128)
    parser.add_argument("--residual-limit-mm", type=float, default=10.0)
    parser.add_argument("--translation-limit-mm", type=float, default=250.0)
    parser.add_argument("--heatmap-sigma-pixels", type=float, default=28.0)
    parser.add_argument("--center-3d-weight", type=float, default=0.30)
    parser.add_argument("--center-2d-weight", type=float, default=0.10)
    parser.add_argument("--reprojection-weight", type=float, default=0.05)
    parser.add_argument("--residual-weight", type=float, default=0.02)

    # Loss & optimization parameters
    parser.add_argument("--direct-loss-weight", type=float, default=0.25)
    parser.add_argument("--cad-field-loss-weight", type=float, default=0.15)
    parser.add_argument("--surface-loss-weight", type=float, default=0.08)
    parser.add_argument("--pose-loss-weight", type=float, default=0.05)
    parser.add_argument("--left-loss-weight", type=float, default=1.0)
    parser.add_argument("--right-loss-weight", type=float, default=1.0)

    # DINOv2 backbone
    parser.add_argument("--dinov2-model", default=DINOV2_DEFAULT_MODEL)
    parser.add_argument("--dinov2-checkpoint", type=Path, default=None)
    parser.add_argument("--dinov2-repo", type=Path, default=None)
    parser.add_argument(
        "--spatial-feature-dim", type=int, default=DINOV2_DEFAULT_SPATIAL_DIM
    )
    parser.add_argument(
        "--spatial-pool-size", type=int, default=DINOV2_DEFAULT_POOL_SIZE
    )
    parser.add_argument("--freeze-dinov2-epochs", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--backbone-lr", type=float, default=7.5e-6)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--pretrained", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/interfield.pt"))
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT"))
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=os.environ.get("WANDB_RUN_NAME"))
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=os.environ.get("WANDB_MODE", "disabled"),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum_steps < 1:
        parser.error("epochs, batch size, and grad accumulation must be positive")
    if args.temporal_radius < 0 or args.temporal_stride < 1:
        parser.error("invalid temporal radius/stride")
    if args.target_scale_mm <= 0:
        parser.error("--target-scale-mm must be positive")
    if args.model_version == "v3" and args.base_checkpoint is None:
        print(
            "WARNING: training V3 without --base-checkpoint leaves the frozen V2 weights randomly initialized.",
            flush=True,
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    use_amp = args.amp and device.type == "cuda"

    object_aliases = discover_object_aliases(args.frames_dir0)
    action_aliases = discover_action_aliases(args.frames_dir0)
    all_subjects = discover_subjects(args.frames_dir0)
    val_subjects = list(args.val_subjects)
    train_all = not val_subjects
    train_subjects = (
        all_subjects
        if train_all
        else [subject for subject in all_subjects if subject not in val_subjects]
    )
    clean_audit = audit_clean_validation(args, train_subjects, val_subjects)
    wandb_run = make_wandb(args)

    common = dict(
        frames_dir0=args.frames_dir0,
        frames_dir1=args.frames_dir1,
        root=args.root,
        object_aliases=object_aliases,
        action_aliases=action_aliases,
        stereo_joints=args.stereo_joints,
        mano=args.mano,
        boxes=args.boxes,
        image_width=args.image_width,
        image_height=args.image_height,
        target_scale_mm=args.target_scale_mm,
        temporal_radius=args.temporal_radius,
        temporal_stride=args.temporal_stride,
        box_context_scale=args.box_context_scale,
        box_jitter=args.box_jitter,
    )
    train_dataset = StereoInterFieldDataset(
        **common,
        subjects=train_subjects,
        train=True,
        require_labels=True,
        limit=args.train_limit,
    )
    train_loader = make_loader(
        train_dataset, args.batch_size, args.workers, shuffle=True
    )
    val_loader = None
    if not train_all:
        val_dataset = StereoInterFieldDataset(
            **common,
            subjects=val_subjects,
            train=False,
            require_labels=True,
            limit=args.val_limit,
        )
        val_loader = make_loader(
            val_dataset, args.batch_size, args.workers, shuffle=False
        )

    model_kwargs = dict(
        pretrained=args.pretrained,
        dinov2_model=args.dinov2_model,
        dinov2_checkpoint=(
            None if args.dinov2_checkpoint is None else str(args.dinov2_checkpoint)
        ),
        dinov2_repo=None if args.dinov2_repo is None else str(args.dinov2_repo),
        spatial_feature_dim=args.spatial_feature_dim,
        spatial_pool_size=args.spatial_pool_size,
        feature_dim=args.feature_dim,
        object_embedding_dim=args.object_embedding_dim,
        action_embedding_dim=args.action_embedding_dim,
        mano_input_dim=train_dataset.mano.feature_dim,
        mano_feature_dim=args.mano_feature_dim,
        cad_feature_dim=args.cad_feature_dim,
        pose_feature_dim=args.pose_feature_dim,
        decoder_layers=args.decoder_layers,
        attention_heads=args.attention_heads,
        temporal_heads=args.temporal_heads,
        temporal_layers=args.temporal_layers,
        epipolar_samples=args.epipolar_samples,
        roi_radius_pixels=args.roi_radius_pixels,
        roi_grid_size=args.roi_grid_size,
        cad_samples=args.cad_samples,
        target_scale_mm=args.target_scale_mm,
        dropout=args.dropout,
        view_dropout=args.view_dropout,
        freeze_backbone=args.freeze_dinov2_epochs > 0,
    )
    if args.model_version == "v3":
        model_kwargs.update(
            locator_dim=args.locator_dim,
            residual_hidden_dim=args.residual_hidden_dim,
            residual_limit_mm=args.residual_limit_mm,
            translation_limit_mm=args.translation_limit_mm,
            heatmap_sigma_pixels=args.heatmap_sigma_pixels,
            center_3d_weight=args.center_3d_weight,
            center_2d_weight=args.center_2d_weight,
            reprojection_weight=args.reprojection_weight,
            residual_weight=args.residual_weight,
        )

    model = build_model(
        args.model_version, object_aliases, action_aliases, **model_kwargs
    ).to(device)
    if args.base_checkpoint is not None:
        loaded, total = load_compatible_checkpoint(model, args.base_checkpoint)
        print(
            f"Warm-started {loaded}/{total} tensors from {args.base_checkpoint}",
            flush=True,
        )

    ema = ModelEMA(model, decay=args.ema_decay)
    if args.model_version == "v3":
        param_groups = [
            {
                "params": [p for p in model.parameters() if p.requires_grad],
                "lr": args.lr,
            }
        ]
    else:
        dino_parameters = list(model.backbone.backbone.parameters())
        dino_ids = {id(parameter) for parameter in dino_parameters}
        head_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in dino_ids
        ]
        param_groups = [
            {"params": head_parameters, "lr": args.lr},
            {"params": dino_parameters, "lr": args.backbone_lr},
        ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    hand_weights = torch.tensor(
        [args.left_loss_weight, args.right_loss_weight], device=device
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history_path = args.out.with_name(args.out.stem + "_history.json")
    history: list[dict] = []
    best_ade = float("inf")

    initial_trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(
        f"Model={args.model_version} Device={device} AMP={use_amp} "
        f"train={len(train_dataset)} val={len(val_loader.dataset) if val_loader else 'none'} "
        f"objects={len(object_aliases)} actions={len(action_aliases)} "
        f"temporal_stride={args.temporal_stride} "
        f"effective_batch={args.batch_size * args.grad_accum_steps} "
        f"trainable_parameters={initial_trainable:,}",
        flush=True,
    )

    nonfinite_skips = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.set_backbone_trainable(epoch > args.freeze_dinov2_epochs)
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        optimizer.zero_grad(set_to_none=True)
        started = time.time()
        running: dict[str, float] = {}
        batches = 0
        for iteration, batch in enumerate(train_loader, start=1):
            tensors = move_batch(batch, device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = forward_model(model, tensors, return_aux=True)
                losses = compute_interfield_loss(
                    model,
                    outputs,
                    tensors["target"],
                    tensors["hand_mask"],
                    tensors["object_index"],
                    tensors["object_rotation_camera"],
                    tensors["object_translation_camera"],
                    tensors["object_pose_valid"],
                    hand_weights,
                    direct_weight=args.direct_loss_weight,
                    cad_field_weight=args.cad_field_loss_weight,
                    surface_weight=args.surface_loss_weight,
                    pose_weight=args.pose_loss_weight,
                )
                scaled_loss = losses["total"] / args.grad_accum_steps
            if not torch.isfinite(losses["total"]):
                nonfinite_skips += 1
                sample_ids = [
                    str(meta.get("sample_id", "unknown")) for meta in batch["meta"]
                ]
                print(
                    f"WARNING: skipped non-finite loss at epoch={epoch} "
                    f"iteration={iteration} samples={sample_ids}",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.update(max(float(scaler.get_scale()) * 0.5, 1.0))
                if nonfinite_skips >= 10:
                    raise FloatingPointError(
                        "Aborting after 10 non-finite batches; no corrupt checkpoint saved"
                    )
                continue

            scaler.scale(scaled_loss).backward()
            should_step = (
                iteration % args.grad_accum_steps == 0
                or iteration == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                try:
                    torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        args.grad_clip if args.grad_clip > 0 else float("inf"),
                        error_if_nonfinite=True,
                    )
                except RuntimeError as error:
                    nonfinite_skips += 1
                    print(
                        f"WARNING: skipped non-finite gradients at epoch={epoch} "
                        f"iteration={iteration}: {error}",
                        flush=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp:
                        scaler.update(max(float(scaler.get_scale()) * 0.5, 1.0))
                    if nonfinite_skips >= 10:
                        raise FloatingPointError(
                            "Aborting after 10 non-finite batches; no corrupt checkpoint saved"
                        ) from error
                    continue
                scaler.step(optimizer)
                scaler.update()
                parameters_finite = torch.stack(
                    [torch.isfinite(parameter).all() for parameter in trainable_parameters]
                ).all()
                if not bool(parameters_finite):
                    raise FloatingPointError(
                        "Optimizer produced a non-finite parameter; aborting before save"
                    )
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            for key, value in losses.items():
                running[key] = running.get(key, 0.0) + float(value.detach())
            batches += 1
            if iteration % 50 == 0 or iteration == 1:
                variant_metrics = ""
                if "object_center_3d_ade" in losses:
                    variant_metrics = (
                        f" object3d={float(losses['object_center_3d_ade']) * args.target_scale_mm:.1f}mm"
                        f" object2d={float(losses['object_center_2d_error_pixels']):.1f}px"
                        f" reproj={float(losses['object_reprojection_error_pixels']):.1f}px"
                        f" residual={float(losses['residual_norm']) * args.target_scale_mm:.2f}mm"
                    )
                print(
                    f"epoch {epoch} it {iteration}/{len(train_loader)} "
                    f"total={float(losses['total']):.4f} "
                    f"ade={float(losses['primary_ade']) * args.target_scale_mm:.2f}mm "
                    f"surface={float(losses['surface']):.4f} "
                    f"cad_gate={float(losses['cad_gate']):.3f}"
                    f"{variant_metrics}",
                    flush=True,
                )

        scheduler.step()
        val_metrics = (
            evaluate(ema.module, val_loader, device, args.target_scale_mm)
            if val_loader is not None
            else None
        )
        averages = {key: value / max(batches, 1) for key, value in running.items()}
        row = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": averages,
            "val": val_metrics,
        }
        history.append(row)
        history_path.write_text(json.dumps(history, indent=2))
        score = val_metrics["mean_ade_mm"] if val_metrics else float(epoch)
        checkpoint = {
            "arch": getattr(ema.module, "arch", StereoInterFieldV2Model.arch),
            "model_state": ema.module.state_dict(),
            "online_model_state": model.state_dict(),
            "epoch": epoch,
            "val": val_metrics,
            "object_aliases": object_aliases,
            "action_aliases": action_aliases,
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "frames_dir0": str(args.frames_dir0),
            "frames_dir1": None if args.frames_dir1 is None else str(args.frames_dir1),
            "root": str(args.root),
            "stereo_joints": str(args.stereo_joints),
            "mano": str(args.mano),
            "boxes": str(args.boxes),
            "boxes_provenance": (
                None if args.boxes_provenance is None else str(args.boxes_provenance)
            ),
            "base_checkpoint": (
                None if args.base_checkpoint is None else str(args.base_checkpoint)
            ),
            "clean_validation_audit": clean_audit,
            "image_width": args.image_width,
            "image_height": args.image_height,
            "target_scale_mm": args.target_scale_mm,
            "temporal_radius": args.temporal_radius,
            "temporal_stride": args.temporal_stride,
            "box_context_scale": args.box_context_scale,
            "feature_dim": args.feature_dim,
            "object_embedding_dim": args.object_embedding_dim,
            "action_embedding_dim": args.action_embedding_dim,
            "mano_input_dim": train_dataset.mano.feature_dim,
            "mano_feature_dim": args.mano_feature_dim,
            "cad_feature_dim": args.cad_feature_dim,
            "pose_feature_dim": args.pose_feature_dim,
            "decoder_layers": args.decoder_layers,
            "attention_heads": args.attention_heads,
            "temporal_heads": args.temporal_heads,
            "temporal_layers": args.temporal_layers,
            "epipolar_samples": args.epipolar_samples,
            "roi_radius_pixels": args.roi_radius_pixels,
            "roi_grid_size": args.roi_grid_size,
            "cad_samples": args.cad_samples,
            "dropout": args.dropout,
            "view_dropout": args.view_dropout,
            "dinov2_model": model.dinov2_model,
            "dinov2_checkpoint": model.dinov2_checkpoint,
            "spatial_feature_dim": model.spatial_feature_dim,
            "spatial_pool_size": model.spatial_pool_size,
            "ema_decay": args.ema_decay,
            "left_loss_weight": args.left_loss_weight,
            "right_loss_weight": args.right_loss_weight,
        }
        checkpoint.update(ema.module.checkpoint_metadata())
        torch.save(checkpoint, args.out.with_suffix(".last.pt"))
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(
                checkpoint,
                args.out.with_name(f"{args.out.stem}.epoch{epoch:02d}.pt"),
            )
        if train_all or score < best_ade:
            if val_metrics:
                best_ade = score
            torch.save(checkpoint, args.out)
        if wandb_run is not None:
            log = {f"train/{key}": value for key, value in averages.items()}
            log["epoch"] = epoch
            if val_metrics:
                log.update({f"val/{key}": value for key, value in val_metrics.items()})
            wandb_run.log(log)
        print(
            f"[epoch {epoch}] train ADE={averages.get('primary_ade', 0) * args.target_scale_mm:.2f}mm "
            f"val={val_metrics['mean_ade_mm'] if val_metrics else 'none'}",
            flush=True,
        )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
