# Stereo-Temporal InterField for the HANDS@ECCV 2026 SHOW3D Challenge

Codebase for our **7th-place** solution to the [HANDS@ECCV 2026 SHOW3D Challenge](https://www.codabench.org/competitions/17756/#/results-tab) on dense 3D hand-object interaction-field estimation from egocentric stereo views.

<p align="center">
  <img src="assets/teaser.jpg" alt="SHOW3D 3D hand-object interaction field visualization" width="520">
</p>

## Overview

Given synchronized egocentric Quest 3 stereo frames (`headset0`, `headset1`), the task is to predict, for each visible hand, a continuous 3D interaction vector field `(21, 3)` mapping every hand joint to the nearest surface point on the manipulated object.

Our core pipeline combines two stages:

1. **Stereo-InterField V2 (`--model-version v2`)**:
   - **Shared DINOv2 Spatial Backbone** (`dinov2_vits14_reg` by default) over letterboxed stereo RGB frames (`384×480`).
   - **Epipolar Cross-View Attention**: fuses `headset1` patch tokens sampled along calibrated epipolar lines derived from stereo camera intrinsics and `camera_from_camera0`.
   - **Per-Joint Geometry Decoder & Joint ROI Sampling**: builds 42 joint queries (`2 hands × 21 joints`) conditioned on stereo 3D joints, 2D projections, per-view confidence, MANO parameters, object/action embeddings, and YOLO hand-box confidence; each decoder layer combines local stereo ROI attention, 42-joint self-attention, and global epipolar cross-attention.
   - **Temporal Transformer Fusion**: aggregates joint and global context features across `[t-1, t, t+1]` at 5 FPS cadence (`temporal_stride=12` at 60 FPS source rate).
   - **Differentiable CAD Surface Prior**: predicts 6D object rotation + translation to transform sampled object CAD meshes into camera space, computes a nearest-surface interaction field prior, and blends it with direct regression via a learned per-joint gate.
2. **Stereo-InterField V3 (`--model-version v3`)**:
   - Freezes the trained V2 model and adds a **supervised stereo object-center locator**: predicts object-center 2D heatmaps in both views, performs detached stereo triangulation, refines the 3D object translation, and predicts a bounded zero-initialized field residual (`±10 mm`) supervised with 2D/3D center and stereo reprojection losses.
3. **YOLO Left/Right Hand Detector (`interfield.detector`)**:
   - Lightweight YOLOv8 detector predicting per-frame `left_box` / `right_box` and confidence scores with built-in provenance tracking for strict subject-disjoint validation.

## Repository Structure

```text
.
├── assets/
│   └── teaser.jpg               # Qualitative visualization
├── scripts/
│   ├── prepare_detector.sh      # Build YOLO dataset, train detector, predict boxes
│   ├── train_v2.sh              # Train V2 (dev split or all-subject full run)
│   ├── train_v3.sh              # Train V3 object-center refinement on frozen V2
│   └── evaluate.sh              # Extract test frames, predict, validate, zip submission
├── src/interfield/
│   ├── backbone.py              # DINOv2 spatial backbone (torch.hub + offline support)
│   ├── data.py                  # Stereo/MANO sidecars & temporal stereo dataset
│   ├── detector.py              # Ultralytics YOLOv8 hand detector utilities
│   ├── ema.py                   # Exponential moving average (EMA) wrapper
│   ├── epipolar.py              # Epipolar attention, Joint ROI sampler, temporal fusion
│   ├── models.py                # StereoInterFieldV2Model & StereoInterFieldV3Model
│   ├── predict.py               # Unified V2/V3 inference -> SHOW3D world-frame JSONL
│   └── train.py                 # Unified V2/V3 training CLI with strict-clean-val audit
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Installation

### 1. Install this package

```bash
conda create -n interfield python=3.10 -y
conda activate interfield

# Install core package (add [yolo] for hand detection, [wandb] for logging, or [all])
pip install -e ".[all]"
```

### 2. Install the official SHOW3D Dataset API

This repository depends on the official [SHOW3D-dataset-api](https://github.com/patrickqrim/SHOW3D-dataset-api) for dataset paths, CAD object meshes, frame extraction, and official submission validation (licensed separately under CC BY-NC 4.0):

```bash
git clone https://github.com/patrickqrim/SHOW3D-dataset-api.git
export SHOW3D_API_DIR="$PWD/SHOW3D-dataset-api"
export PYTHONPATH="$SHOW3D_API_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

### 3. DINOv2 Pretrained Weights

By default, `DinoV2SpatialBackbone` loads `dinov2_vits14_reg` via `torch.hub.load("facebookresearch/dinov2", ...)`. For offline environments, pass `--dinov2-checkpoint /path/to/dinov2_vits14_reg4_pretrain.pth` and optionally `--dinov2-repo /path/to/local/dinov2` (or set `DINOV2_REPO`).

## Data & Sidecar Preparation

1. **SHOW3D Dataset**: Download the public dataset from Hugging Face ([`facebook/show3d-dataset`](https://huggingface.co/datasets/facebook/show3d-dataset)) and set `SHOW3D_ROOT`.
2. **Extracted Stereo Frames**: Use `show3d.extract_images` to extract synchronized `headset0` and `headset1` RGB frames together with `index.jsonl` and `labels.jsonl`.
3. **Required NPZ Sidecars**: Training and inference consume two per-frame NPZ archives indexed by SHOW3D `sample_id` (generated offline via stereo hand-pose / WiLoR + MANO fitting):

| File | Required Keys | Shape |
|---|---|---|
| `train_hand.npz` / `test_hand.npz` (`--stereo-joints`) | `sample_id`, `hand_joints_camera_mm`, `hand_keypoints_2d`, `hand_confidence`, `hand_keypoint_confidence`, `camera_intrinsics`, `camera_from_camera0` | `(N,)`, `(N, 2, 21, 3)`, `(N, 2, 2, 21, 2)`, `(N, 2)`, `(N, 2, 2, 21)`, `(N, 2, 3, 3)`, `(N, 2, 4, 4)` |
| `train_hand_mano.npz` / `test_hand_mano.npz` (`--mano`) | `sample_id`, `mano_hand_pose_rotmat`, `mano_betas`, `mano_global_rotation_camera`, `mano_translation_camera_mm`, `mano_fit_reprojection_error_px`, `wilor_view_confidence` | `(N,)`, `(N, 2, 15, 3, 3)`, `(N, 2, 10)`, `(N, 2, 3, 3)`, `(N, 2, 3)`, `(N, 2)`, `(N, 2, 2)` |

4. **Hand Boxes JSONL (`--boxes`)**: Per-frame `{"sample_id": ..., "left_box": [x0, y0, x1, y1], "left_box_confidence": ..., "right_box": ..., "right_box_confidence": ...}`, generated by `interfield.detector`.

## Usage

### 1. Train & Run the YOLO Hand Detector

```bash
FRAMES_DIR=/path/to/frames_10fps_both \
GT_BOXES=/path/to/frames_10fps_both/hand_boxes.jsonl \
bash scripts/prepare_detector.sh all
```

For strict subject-disjoint validation (holding out `XYZ109` and `LYA722` from detector training):

```bash
FRAMES_DIR=/path/to/frames_10fps_both \
EXCLUDE_SUBJECTS="XYZ109 LYA722" \
OUT_ROOT=outputs/clean_fold0/detector \
bash scripts/prepare_detector.sh all
```

### 2. Train Stereo-InterField V2

Development split (`XYZ109`, `LYA722` held out):

```bash
MODE=dev \
SHOW3D_ROOT=/path/to/show3d \
FRAMES_ROOT=/path/to/frames_10fps_both \
STEREO_JOINTS=/path/to/train_hand.npz \
MANO_SIDECAR=/path/to/train_hand_mano.npz \
HAND_BOXES=outputs/detector/hand_boxes_yolo.jsonl \
bash scripts/train_v2.sh
```

Add `STRICT_CLEAN_VAL=1` to verify via provenance metadata that neither the YOLO detector nor any warm-start checkpoint saw the validation subjects.

Full training on all 10 released training subjects:

```bash
MODE=full \
SHOW3D_ROOT=/path/to/show3d \
FRAMES_ROOT=/path/to/frames_10fps_both \
STEREO_JOINTS=/path/to/train_hand.npz \
MANO_SIDECAR=/path/to/train_hand_mano.npz \
HAND_BOXES=outputs/detector/hand_boxes_yolo.jsonl \
OUT=checkpoints/interfield_v2_full.pt \
bash scripts/train_v2.sh
```

### 3. Train Stereo-InterField V3 (Stereo Object-Center Refinement)

Warm-start from a trained V2 checkpoint (V2 weights are automatically frozen):

```bash
MODE=full \
SHOW3D_ROOT=/path/to/show3d \
FRAMES_ROOT=/path/to/frames_10fps_both \
STEREO_JOINTS=/path/to/train_hand.npz \
MANO_SIDECAR=/path/to/train_hand_mano.npz \
HAND_BOXES=outputs/detector/hand_boxes_yolo.jsonl \
BASE_CHECKPOINT=checkpoints/interfield_v2_full.epoch10.pt \
OUT=checkpoints/interfield_v3_full.pt \
bash scripts/train_v3.sh
```

### 4. Predict & Package an Official Submission

`interfield.predict` automatically detects whether a checkpoint is V2 or V3:

```bash
SHOW3D_ROOT=/path/to/show3d \
TEST_MANIFEST="$SHOW3D_API_DIR/show3d/interaction_field/test_manifest_5fps_202607.jsonl" \
CHECKPOINT=checkpoints/interfield_v3_full.epoch02.pt \
STEREO_JOINTS=/path/to/test_hand.npz \
MANO_SIDECAR=/path/to/test_hand_mano.npz \
YOLO_MODEL=outputs/detector/show3d_hand/weights/best.pt \
PREDICTIONS=outputs/predictions_test.jsonl \
bash scripts/evaluate.sh
```

This extracts 5 FPS stereo test frames (if not already cached), runs YOLO hand detection (if boxes do not exist), generates world-frame predictions, verifies 100% left/right hand coverage with `show3d.interaction_field.validate_submission`, and creates `predictions_test.zip` for Codabench upload.

## Acknowledgements

- Built upon the [SHOW3D Dataset & API](https://github.com/patrickqrim/SHOW3D-dataset-api) (*SHOW3D: Capturing Scenes of 3D Hands and Objects in the Wild*, CVPR 2026).
- Uses [DINOv2](https://github.com/facebookresearch/dinov2) and [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).

## License

This codebase is released under the [MIT License](LICENSE). Note that the SHOW3D dataset and official `SHOW3D-dataset-api` are distributed separately under CC BY-NC 4.0.
