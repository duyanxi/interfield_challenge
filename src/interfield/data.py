"""Stereo-temporal SHOW3D dataset with hand-joint, MANO, YOLO box, and CAD supervision."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from show3d.dataset import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    Show3DFrameRef,
    Show3DPaths,
    _load_json_mapping,
    load_object_pose_frame,
    object_alias_from_scene_id,
)

from .backbone import IMAGENET_MEAN, IMAGENET_STD, NUM_HANDS, NUM_JOINTS

UNKNOWN_ACTION = "<unknown>"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")))
            stream.write("\n")


def alias_for_row(row: dict[str, Any]) -> str:
    alias = row.get("object_alias") or object_alias_from_scene_id(row["scene_id"])
    if not alias:
        raise ValueError(f"Cannot infer object alias for {row['scene_id']}")
    return str(alias)


def action_alias_from_scene_id(scene_id: str, object_alias: str) -> str:
    prefix = f"{object_alias}_"
    remainder = scene_id[len(prefix) :] if scene_id.startswith(prefix) else scene_id
    action, separator, _ = remainder.rpartition("_")
    return action if separator and action else UNKNOWN_ACTION


def discover_object_aliases(frames_dir: str | Path) -> list[str]:
    rows = read_jsonl(Path(frames_dir) / "index.jsonl")
    return sorted({alias_for_row(row) for row in rows if row.get("view") == "headset0"})


def discover_action_aliases(frames_dir: str | Path) -> list[str]:
    actions = {
        action_alias_from_scene_id(row["scene_id"], alias_for_row(row))
        for row in read_jsonl(Path(frames_dir) / "index.jsonl")
        if row.get("view") == "headset0"
    }
    return [UNKNOWN_ACTION] + sorted(actions - {UNKNOWN_ACTION})


def discover_subjects(frames_dir: str | Path) -> list[str]:
    rows = read_jsonl(Path(frames_dir) / "index.jsonl")
    return sorted({row["subject_id"] for row in rows if row.get("view") == "headset0"})


def read_world_from_camera(
    calibration_path: Path,
    frame_index: int,
    cache: dict,
    *,
    allow_synthesized: bool = False,
) -> np.ndarray | None:
    if not calibration_path.exists():
        return None
    data = _load_json_mapping(calibration_path, cache)
    by_index = data.get("T_WorldFromCamera_by_index")
    if not isinstance(by_index, dict):
        return None
    entry = by_index.get(str(frame_index))
    if not isinstance(entry, dict):
        return None
    if entry.get("is_synthesized", False) and not allow_synthesized:
        return None
    matrix = entry.get("T_WorldFromCamera")
    if matrix is None:
        return None
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        return None
    return transform


def read_rotation_world_from_camera(
    calibration_path: Path,
    frame_index: int,
    cache: dict,
    *,
    allow_synthesized: bool = False,
) -> np.ndarray | None:
    transform = read_world_from_camera(
        calibration_path,
        frame_index,
        cache,
        allow_synthesized=allow_synthesized,
    )
    return None if transform is None else transform[:3, :3]


def resize_letterbox_rgb_with_transform(
    image_rgb: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resize RGB preserving aspect ratio and return the 3x3 pixel affine matrix."""
    source_height, source_width = image_rgb.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    interpolation = cv2.INTER_AREA if scale <= 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        image_rgb, (resized_width, resized_height), interpolation=interpolation
    )
    canvas = np.zeros((height, width, 3), dtype=resized.dtype)
    x0 = (width - resized_width) // 2
    y0 = (height - resized_height) // 2
    canvas[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
    affine = np.asarray(
        [[scale, 0.0, x0], [0.0, scale, y0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return canvas, affine


def normalize_rgb(image_rgb: np.ndarray) -> torch.Tensor:
    array = image_rgb.astype(np.float32) / 255.0
    array = array.transpose(2, 0, 1)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return torch.from_numpy((array - mean) / std)


def crop_confidence_from_box(
    box: Sequence[float] | None,
    box_confidence: float,
    image_shape: tuple[int, int],
    *,
    context_scale: float,
    jitter: float,
) -> float:
    """Validate a YOLO box and return its clipped confidence."""
    if box is None or len(box) != 4:
        return 0.0
    x0, y0, x1, y1 = (float(value) for value in box)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    height, width = image_shape
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * float(context_scale)
    if jitter > 0.0:
        cx += random.uniform(-jitter, jitter) * max(x1 - x0, 1.0)
        cy += random.uniform(-jitter, jitter) * max(y1 - y0, 1.0)
        side *= random.uniform(1.0 - jitter, 1.0 + jitter)
    half = max(side / 2.0, 8.0)
    left = max(0, int(round(cx - half)))
    top = max(0, int(round(cy - half)))
    right = min(width, int(round(cx + half)))
    bottom = min(height, int(round(cy + half)))
    if right <= left or bottom <= top:
        return 0.0
    return float(np.clip(box_confidence, 0.0, 1.0))


class StereoHandSidecar:
    """Indexed NPZ archive of stereo 3D hand joints, 2D keypoints, and camera geometry."""

    REQUIRED = (
        "sample_id",
        "hand_joints_camera_mm",
        "hand_keypoints_2d",
        "hand_confidence",
        "hand_keypoint_confidence",
        "camera_intrinsics",
        "camera_from_camera0",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with np.load(self.path, allow_pickle=True) as archive:
            self.arrays = {key: archive[key] for key in archive.files}
        missing = [key for key in self.REQUIRED if key not in self.arrays]
        if missing:
            raise ValueError(f"Stereo sidecar is missing keys {missing}: {self.path}")
        self.sample_ids = [str(value) for value in self.arrays["sample_id"]]
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError(f"Duplicate sample_id values in {self.path}")
        self.index = {sample_id: i for i, sample_id in enumerate(self.sample_ids)}
        count = len(self.sample_ids)
        expected = {
            "hand_joints_camera_mm": (count, NUM_HANDS, NUM_JOINTS, 3),
            "hand_confidence": (count, NUM_HANDS),
            "hand_keypoint_confidence": (count, 2, NUM_HANDS, NUM_JOINTS),
            "camera_from_camera0": (count, 2, 4, 4),
        }
        for key, shape in expected.items():
            actual = tuple(self.arrays[key].shape)
            if actual != shape:
                raise ValueError(f"{key}: expected {shape}, got {actual}")
            if not np.isfinite(self.arrays[key]).all():
                raise ValueError(f"{key} contains non-finite values")

    def row(self, sample_id: str) -> dict[str, np.ndarray]:
        if sample_id not in self.index:
            raise KeyError(f"No stereo hand sidecar row for {sample_id}")
        index = self.index[sample_id]
        return {
            "joints_camera0_mm": self.arrays["hand_joints_camera_mm"][index],
            "hand_confidence": self.arrays["hand_confidence"][index],
            "keypoint_confidence": self.arrays["hand_keypoint_confidence"][index],
            "camera_intrinsics": self.arrays["camera_intrinsics"][index],
            "camera_from_camera0": self.arrays["camera_from_camera0"][index],
        }


class ManoSidecar:
    """Indexed NPZ archive of fitted MANO hand parameters per SHOW3D sample_id."""

    REQUIRED = (
        "sample_id",
        "mano_hand_pose_rotmat",
        "mano_betas",
        "mano_global_rotation_camera",
        "mano_translation_camera_mm",
        "mano_fit_reprojection_error_px",
        "wilor_view_confidence",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with np.load(self.path, allow_pickle=True) as archive:
            self.arrays = {key: archive[key] for key in archive.files}
        missing = [key for key in self.REQUIRED if key not in self.arrays]
        if missing:
            raise ValueError(f"MANO sidecar is missing {missing}: {self.path}")
        sample_ids = [str(value) for value in self.arrays["sample_id"]]
        self.index = {sample_id: index for index, sample_id in enumerate(sample_ids)}
        if len(self.index) != len(sample_ids):
            raise ValueError(f"Duplicate sample IDs in MANO sidecar: {self.path}")
        self.feature_dim = 15 * 9 + 10 + 9 + 3 + 1 + 2

    def row(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        index = self.index.get(sample_id)
        if index is None:
            return (
                np.zeros((2, self.feature_dim), dtype=np.float32),
                np.zeros(2, dtype=np.float32),
            )
        pose = np.asarray(
            self.arrays["mano_hand_pose_rotmat"][index], dtype=np.float32
        ).reshape(2, -1)
        betas = np.asarray(self.arrays["mano_betas"][index], dtype=np.float32)
        global_rotation = np.asarray(
            self.arrays["mano_global_rotation_camera"][index], dtype=np.float32
        ).reshape(2, -1)
        translation = (
            np.asarray(
                self.arrays["mano_translation_camera_mm"][index], dtype=np.float32
            )
            / 100.0
        )
        reprojection = np.asarray(
            self.arrays["mano_fit_reprojection_error_px"][index], dtype=np.float32
        ).reshape(2, 1)
        reprojection = np.log1p(np.clip(reprojection, 0.0, 1e4)) / 5.0
        view_confidence = np.asarray(
            self.arrays["wilor_view_confidence"][index], dtype=np.float32
        )
        features = np.concatenate(
            (pose, betas, global_rotation, translation, reprojection, view_confidence),
            axis=-1,
        )
        valid = np.isfinite(features).all(axis=-1).astype(np.float32)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features.astype(np.float32), valid


class StereoInterFieldDataset(Dataset):
    """Temporal stereo SHOW3D dataset for V2 and V3 interaction-field models."""

    def __init__(
        self,
        frames_dir0: str | Path,
        root: str | Path,
        *,
        object_aliases: Sequence[str],
        action_aliases: Sequence[str],
        stereo_joints: str | Path,
        mano: str | Path,
        frames_dir1: str | Path | None = None,
        boxes: str | Path | None = None,
        subjects: Sequence[str] | None = None,
        image_width: int = 384,
        image_height: int = 480,
        target_scale_mm: float = 100.0,
        train: bool = False,
        require_labels: bool = True,
        limit: int | None = None,
        temporal_radius: int = 1,
        temporal_stride: int = 12,
        box_context_scale: float = 1.5,
        box_jitter: float = 0.05,
    ) -> None:
        self.frames_dir0 = Path(frames_dir0)
        self.frames_dir1 = Path(frames_dir1) if frames_dir1 is not None else None
        self.root = Path(root)
        self.paths = Show3DPaths(root)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.target_scale_mm = float(target_scale_mm)
        self.train = bool(train)
        self.temporal_radius = int(temporal_radius)
        self.temporal_stride = int(temporal_stride)
        self.temporal_offsets = tuple(
            range(-self.temporal_radius, self.temporal_radius + 1)
        )
        self.box_context_scale = float(box_context_scale)
        self.box_jitter = float(box_jitter)

        self.alias_to_index = {
            alias: index for index, alias in enumerate(object_aliases)
        }
        self.action_to_index = {
            action: index for index, action in enumerate(action_aliases)
        }
        if UNKNOWN_ACTION not in self.action_to_index:
            raise ValueError(f"action_aliases must contain {UNKNOWN_ACTION!r}")

        self.sidecar = StereoHandSidecar(stereo_joints)
        self.mano = ManoSidecar(mano)
        self._calibration_cache: dict = {}
        self._object_pose_cache: dict = {}
        self._video_captures: dict[Path, cv2.VideoCapture] = {}

        labels_path = self.frames_dir0 / "labels.jsonl"
        labels = read_jsonl(labels_path) if labels_path.exists() else []
        self.labels = {row["sample_id"]: row for row in labels}

        box_path = (
            Path(boxes) if boxes is not None else self.frames_dir0 / "hand_boxes.jsonl"
        )
        self.boxes = (
            {row["sample_id"]: row for row in read_jsonl(box_path)}
            if box_path.exists()
            else {}
        )

        subject_set = set(subjects) if subjects is not None else None
        index_rows = read_jsonl(self.frames_dir0 / "index.jsonl")
        self._rows_by_key = {
            (row["subject_id"], row["scene_id"], int(row["frame_index"])): row
            for row in index_rows
            if row.get("view") == "headset0"
        }
        self._sidecar_rows_by_scene: dict[tuple[str, str], list[dict]] = {}
        for row in index_rows:
            if (
                row.get("view") != "headset0"
                or row["sample_id"] not in self.sidecar.index
            ):
                continue
            scene_key = (row["subject_id"], row["scene_id"])
            self._sidecar_rows_by_scene.setdefault(scene_key, []).append(row)
        for rows in self._sidecar_rows_by_scene.values():
            rows.sort(key=lambda value: int(value["frame_index"]))

        self.items: list[dict] = []
        for row in index_rows:
            if row.get("view") != "headset0":
                continue
            if subject_set is not None and row["subject_id"] not in subject_set:
                continue
            if require_labels and row["sample_id"] not in self.labels:
                continue
            if row["sample_id"] not in self.sidecar.index:
                continue
            alias = alias_for_row(row)
            if alias not in self.alias_to_index:
                raise ValueError(f"Unknown object alias {alias!r}")
            self.items.append(row)
            if limit is not None and len(self.items) >= limit:
                break

        if not self.items:
            raise RuntimeError(
                "StereoInterFieldDataset is empty; check frames, labels, "
                "subjects, and stereo sidecar sample_ids"
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_video_captures"] = {}
        return state

    def temporal_neighbor_valid_rate(self) -> float:
        """Return exact-neighbor coverage across non-center temporal slots."""
        offsets = [offset for offset in self.temporal_offsets if offset != 0]
        if not offsets:
            return 1.0
        valid = 0
        total = len(self.items) * len(offsets)
        for center in self.items:
            for offset in offsets:
                key = (
                    center["subject_id"],
                    center["scene_id"],
                    int(center["frame_index"]) + offset * self.temporal_stride,
                )
                row = self._rows_by_key.get(key)
                if row is not None and row["sample_id"] in self.sidecar.index:
                    valid += 1
        return valid / max(total, 1)

    def _temporal_rows(self, center: dict) -> tuple[list[dict], np.ndarray]:
        rows: list[dict] = []
        valid = np.ones(len(self.temporal_offsets), dtype=np.float32)
        for position, offset in enumerate(self.temporal_offsets):
            target_frame = int(center["frame_index"]) + offset * self.temporal_stride
            key = (center["subject_id"], center["scene_id"], target_frame)
            row = self._rows_by_key.get(key)
            if row is None or row["sample_id"] not in self.sidecar.index:
                candidates = self._sidecar_rows_by_scene.get(
                    (center["subject_id"], center["scene_id"]), []
                )
                if candidates:
                    row = min(
                        candidates,
                        key=lambda candidate: abs(
                            int(candidate["frame_index"]) - target_frame
                        ),
                    )
                else:
                    row = center
                valid[position] = 0.0
            rows.append(row)
        return rows, valid

    @staticmethod
    def _sample_photometric_parameters() -> tuple[float, float, float]:
        return (
            float(np.random.uniform(0.8, 1.2)),
            float(np.random.uniform(0.8, 1.2)),
            float(np.random.uniform(0.85, 1.2)),
        )

    @staticmethod
    def _photometric_augmentation(
        image: np.ndarray, parameters: tuple[float, float, float]
    ) -> np.ndarray:
        array = image.astype(np.float32) / 255.0
        brightness, contrast, gamma = parameters
        array *= brightness
        channel_mean = array.mean(axis=(0, 1), keepdims=True)
        array = (array - channel_mean) * contrast + channel_mean
        array = np.clip(array, 0.0, 1.0) ** gamma
        array += np.random.normal(0.0, 0.01, size=array.shape)
        return (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)

    @staticmethod
    def _headset1_relative_path(row: dict) -> Path:
        parts = list(Path(row["image"]).parts)
        try:
            index = parts.index("headset0")
            parts[index] = "headset1"
            return Path(*parts)
        except ValueError:
            return (
                Path(row["subject_id"])
                / row["scene_id"]
                / "headset1"
                / Path(row["image"]).name
            )

    def _read_video_frame(self, path: Path, frame_index: int) -> np.ndarray:
        capture = self._video_captures.get(path)
        if capture is None:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open stereo video {path}")
            self._video_captures[path] = capture
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame_bgr = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot decode frame {frame_index} from {path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def _read_raw_image(self, row: dict, camera_index: int) -> np.ndarray:
        frame_index = int(row["frame_index"])
        if camera_index == 0:
            path = self.frames_dir0 / row["image"]
        elif self.frames_dir1 is not None:
            path = self.frames_dir1 / self._headset1_relative_path(row)
        else:
            reference = Show3DFrameRef(
                subject_id=row["subject_id"],
                scene_id=row["scene_id"],
                frame_index=frame_index,
                object_alias=alias_for_row(row),
            )
            path = self.paths.headset_path(reference, 1)
        image_bgr = (
            cv2.imread(str(path), cv2.IMREAD_COLOR)
            if camera_index == 0 or self.frames_dir1 is not None
            else None
        )
        image_rgb = (
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            if image_bgr is not None
            else self._read_video_frame(path, frame_index)
        )
        if image_rgb is None:
            raise FileNotFoundError(path)
        return image_rgb

    def _joint_image_features(
        self, sample_id: str, adjusted_intrinsics: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        sidecar_index = self.sidecar.index[sample_id]
        arrays = self.sidecar.arrays
        raw_keypoints = np.asarray(
            arrays["hand_keypoints_2d"][sidecar_index], dtype=np.float32
        )
        view_confidence = np.asarray(
            arrays["hand_keypoint_confidence"][sidecar_index], dtype=np.float32
        )
        raw_intrinsics = np.asarray(
            arrays["camera_intrinsics"][sidecar_index], dtype=np.float32
        )
        transformed = np.empty_like(raw_keypoints)
        for camera_index in range(2):
            affine = adjusted_intrinsics[camera_index] @ np.linalg.inv(
                raw_intrinsics[camera_index]
            )
            homogeneous = np.concatenate(
                (
                    raw_keypoints[camera_index],
                    np.ones(
                        (*raw_keypoints[camera_index].shape[:-1], 1), dtype=np.float32
                    ),
                ),
                axis=-1,
            )
            transformed[camera_index] = (homogeneous @ affine.T)[..., :2]
        transformed[..., 0] = (
            transformed[..., 0] / max(self.image_width - 1, 1) * 2.0 - 1.0
        )
        transformed[..., 1] = (
            transformed[..., 1] / max(self.image_height - 1, 1) * 2.0 - 1.0
        )
        finite = np.isfinite(transformed).all(axis=-1)
        transformed = np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)
        view_confidence = np.nan_to_num(
            view_confidence, nan=0.0, posinf=0.0, neginf=0.0
        )
        view_confidence = np.clip(view_confidence, 0.0, 1.0) * finite
        transformed = np.transpose(transformed, (1, 2, 0, 3))
        view_confidence = np.transpose(view_confidence, (1, 2, 0))
        return transformed.astype(np.float32), view_confidence.astype(np.float32)

    def _object_pose_camera(self, row: dict) -> tuple[np.ndarray, np.ndarray, float]:
        rotation = np.eye(3, dtype=np.float32)
        translation = np.zeros(3, dtype=np.float32)
        frame_index = int(row["frame_index"])
        frame_ref = Show3DFrameRef(
            subject_id=row["subject_id"],
            scene_id=row["scene_id"],
            frame_index=frame_index,
            object_alias=alias_for_row(row),
        )
        object_pose_path = self.paths.object_pose_path(frame_ref)
        calibration_path = self.paths.camera_calibration_path(frame_ref, "headset0")
        if not object_pose_path.exists():
            return rotation, translation, 0.0
        object_pose = load_object_pose_frame(
            object_pose_path, frame_index, cache=self._object_pose_cache
        )
        world_from_camera = read_world_from_camera(
            calibration_path, frame_index, self._calibration_cache
        )
        if (
            object_pose is None
            or object_pose.confidence <= DEFAULT_CONFIDENCE_THRESHOLD
            or world_from_camera is None
        ):
            return rotation, translation, 0.0
        rotation_camera_from_world = world_from_camera[:3, :3].T
        rotation_camera_from_object = (
            rotation_camera_from_world @ object_pose.rotation
        )
        translation_camera = rotation_camera_from_world @ (
            object_pose.translation_mm - world_from_camera[:3, 3]
        )
        return (
            rotation_camera_from_object.astype(np.float32),
            (translation_camera / self.target_scale_mm).astype(np.float32),
            1.0,
        )

    def _frame_payload(
        self, row: dict, photometric: tuple[float, float, float] | None
    ) -> dict:
        sample_id = row["sample_id"]
        sidecar = self.sidecar.row(sample_id)
        raw0 = self._read_raw_image(row, 0)
        raw1 = self._read_raw_image(row, 1)
        image0, affine0 = resize_letterbox_rgb_with_transform(
            raw0, self.image_width, self.image_height
        )
        image1, affine1 = resize_letterbox_rgb_with_transform(
            raw1, self.image_width, self.image_height
        )
        box_row = self.boxes.get(sample_id, {})
        crop_confidence = [
            crop_confidence_from_box(
                box_row.get(key),
                float(box_row.get(f"{key}_confidence", 1.0)),
                raw0.shape[:2],
                context_scale=self.box_context_scale,
                jitter=self.box_jitter if self.train else 0.0,
            )
            for key in ("left_box", "right_box")
        ]
        if self.train and photometric is not None:
            image0 = self._photometric_augmentation(image0, photometric)
            image1 = self._photometric_augmentation(image1, photometric)

        joints = np.nan_to_num(
            np.asarray(sidecar["joints_camera0_mm"], dtype=np.float32)
            / self.target_scale_mm
        )
        hand_confidence = np.clip(
            np.asarray(sidecar["hand_confidence"], dtype=np.float32), 0.0, 1.0
        )
        keypoint_confidence = np.asarray(
            sidecar["keypoint_confidence"], dtype=np.float32
        )
        joint_confidence = np.clip(
            np.minimum(keypoint_confidence[0], keypoint_confidence[1]), 0.0, 1.0
        )
        relative_transform = np.asarray(
            sidecar["camera_from_camera0"], dtype=np.float32
        ).copy()
        raw_intrinsics = np.asarray(sidecar["camera_intrinsics"], dtype=np.float32)
        intrinsics = np.stack(
            (affine0 @ raw_intrinsics[0], affine1 @ raw_intrinsics[1])
        )

        frame_index = int(row["frame_index"])
        object_alias = alias_for_row(row)
        frame_ref = Show3DFrameRef(
            subject_id=row["subject_id"],
            scene_id=row["scene_id"],
            frame_index=frame_index,
            object_alias=object_alias,
        )
        rotation = read_rotation_world_from_camera(
            self.paths.camera_calibration_path(frame_ref, "headset0"),
            frame_index,
            self._calibration_cache,
        )
        target = np.zeros((NUM_HANDS, NUM_JOINTS, 3), dtype=np.float32)
        hand_mask = np.zeros(NUM_HANDS, dtype=np.float32)
        label = self.labels.get(sample_id, {})
        for hand_index, field_name in enumerate(("left_to_object", "right_to_object")):
            field_world = label.get(field_name)
            if field_world is None or rotation is None:
                continue
            field_world = np.asarray(field_world, dtype=np.float64)
            if field_world.shape != (NUM_JOINTS, 3):
                continue
            target[hand_index] = (
                field_world @ rotation / self.target_scale_mm
            ).astype(np.float32)
            hand_mask[hand_index] = 1.0

        joint_pixels, joint_view_confidence = self._joint_image_features(
            sample_id, intrinsics
        )
        mano_features, mano_valid = self.mano.row(sample_id)
        object_rotation, object_translation, object_pose_valid = (
            self._object_pose_camera(row)
        )
        action_alias = action_alias_from_scene_id(row["scene_id"], object_alias)
        action_index = self.action_to_index.get(
            action_alias, self.action_to_index[UNKNOWN_ACTION]
        )

        meta = {
            "sample_id": sample_id,
            "subject_id": row["subject_id"],
            "scene_id": row["scene_id"],
            "frame_index": frame_index,
            "object_alias": object_alias,
            "action_alias": action_alias,
        }
        return {
            "image0": normalize_rgb(image0),
            "image1": normalize_rgb(image1),
            "crop_confidence": torch.from_numpy(
                np.asarray(crop_confidence, dtype=np.float32)
            ),
            "stereo_joints": torch.from_numpy(joints),
            "stereo_joint_confidence": torch.from_numpy(joint_confidence),
            "stereo_hand_confidence": torch.from_numpy(hand_confidence),
            "relative_transform": torch.from_numpy(relative_transform),
            "camera_intrinsics": torch.from_numpy(intrinsics),
            "joint_pixels": torch.from_numpy(joint_pixels),
            "joint_view_confidence": torch.from_numpy(joint_view_confidence),
            "mano_features": torch.from_numpy(mano_features),
            "mano_valid": torch.from_numpy(mano_valid),
            "target": torch.from_numpy(target),
            "hand_mask": torch.from_numpy(hand_mask),
            "object_index": torch.tensor(
                self.alias_to_index[object_alias], dtype=torch.long
            ),
            "action_index": torch.tensor(action_index, dtype=torch.long),
            "object_rotation_camera": torch.from_numpy(object_rotation),
            "object_translation_camera": torch.from_numpy(object_translation),
            "object_pose_valid": torch.tensor(object_pose_valid, dtype=torch.float32),
            "meta": meta,
        }

    def __getitem__(self, index: int) -> dict:
        center = self.items[index]
        rows, temporal_valid = self._temporal_rows(center)
        photometric = self._sample_photometric_parameters() if self.train else None
        payloads = [self._frame_payload(row, photometric) for row in rows]
        center_payload = payloads[self.temporal_radius]
        temporal_keys = (
            "image0",
            "image1",
            "crop_confidence",
            "stereo_joints",
            "stereo_joint_confidence",
            "stereo_hand_confidence",
            "relative_transform",
            "camera_intrinsics",
            "joint_pixels",
            "joint_view_confidence",
            "mano_features",
            "mano_valid",
        )
        item = {
            key: torch.stack([payload[key] for payload in payloads])
            for key in temporal_keys
        }
        item.update(
            {
                "target": center_payload["target"],
                "hand_mask": center_payload["hand_mask"],
                "temporal_valid": torch.from_numpy(temporal_valid),
                "object_index": center_payload["object_index"],
                "action_index": center_payload["action_index"],
                "object_rotation_camera": center_payload["object_rotation_camera"],
                "object_translation_camera": center_payload[
                    "object_translation_camera"
                ],
                "object_pose_valid": center_payload["object_pose_valid"],
                "meta": center_payload["meta"],
            }
        )
        return item


TENSOR_KEYS = (
    "image0",
    "image1",
    "crop_confidence",
    "stereo_joints",
    "stereo_joint_confidence",
    "stereo_hand_confidence",
    "relative_transform",
    "camera_intrinsics",
    "joint_pixels",
    "joint_view_confidence",
    "mano_features",
    "mano_valid",
    "target",
    "hand_mask",
    "temporal_valid",
    "object_index",
    "action_index",
    "object_rotation_camera",
    "object_translation_camera",
    "object_pose_valid",
)


def collate_batch(batch: list[dict]) -> dict:
    result = {key: torch.stack([item[key] for item in batch]) for key in TENSOR_KEYS}
    result["meta"] = [item["meta"] for item in batch]
    return result
