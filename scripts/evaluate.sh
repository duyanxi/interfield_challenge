#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$PROJECT_ROOT/src${SHOW3D_API_DIR:+:$SHOW3D_API_DIR}${PYTHONPATH:+:$PYTHONPATH}"

SHOW3D_ROOT="${SHOW3D_ROOT:?Set SHOW3D_ROOT to the SHOW3D dataset directory}"
TEST_MANIFEST="${TEST_MANIFEST:?Set TEST_MANIFEST to test_manifest_5fps_202607.jsonl}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to a trained V2 or V3 checkpoint}"
STEREO_JOINTS="${STEREO_JOINTS:?Set STEREO_JOINTS to the test stereo hand joints .npz sidecar}"
MANO_SIDECAR="${MANO_SIDECAR:?Set MANO_SIDECAR to the test MANO parameters .npz sidecar}"

TEST_FRAMES="${TEST_FRAMES:-$PROJECT_ROOT/outputs/test_frames_5fps_both}"
HAND_BOXES="${HAND_BOXES:-$TEST_FRAMES/hand_boxes_yolo.jsonl}"
YOLO_MODEL="${YOLO_MODEL:-}"
PREDICTIONS="${PREDICTIONS:-$PROJECT_ROOT/outputs/predictions.jsonl}"
ZIP="${ZIP:-${PREDICTIONS%.jsonl}.zip}"
TEMPORAL_STRIDE="${TEMPORAL_STRIDE:-12}"
MIN_TEMPORAL_VALID_RATE="${MIN_TEMPORAL_VALID_RATE:-0.95}"
BATCH_SIZE="${BATCH_SIZE:-2}"
WORKERS="${WORKERS:-8}"
EXTRACT_WORKERS="${EXTRACT_WORKERS:-16}"
PREPARE_TEST_FRAMES="${PREPARE_TEST_FRAMES:-1}"
DEVICE="${DEVICE:-auto}"

for required in "$CHECKPOINT" "$TEST_MANIFEST" "$STEREO_JOINTS" "$MANO_SIDECAR"; do
  if [[ ! -f "$required" ]]; then
    echo "Required file not found: $required" >&2
    exit 1
  fi
done

if [[ "$PREPARE_TEST_FRAMES" == "1" && ! -f "$TEST_FRAMES/index.jsonl" ]]; then
  "$PYTHON_BIN" -m show3d.extract_images \
    --root "$SHOW3D_ROOT" \
    --out "$TEST_FRAMES" \
    --manifest "$TEST_MANIFEST" \
    --fps 5 \
    --views headset0 headset1 \
    --workers "$EXTRACT_WORKERS" \
    --all-scenes
fi

if [[ ! -f "$TEST_FRAMES/index.jsonl" ]]; then
  echo "Test frame index not found: $TEST_FRAMES/index.jsonl" >&2
  exit 1
fi

if [[ ! -f "$HAND_BOXES" ]]; then
  if [[ -z "$YOLO_MODEL" || ! -f "$YOLO_MODEL" ]]; then
    echo "Neither HAND_BOXES nor YOLO_MODEL was found" >&2
    exit 1
  fi
  "$PYTHON_BIN" -m interfield.detector predict \
    --frames-dir "$TEST_FRAMES" \
    --model "$YOLO_MODEL" \
    --out "$HAND_BOXES" \
    --device "${YOLO_DEVICE:-0}"
fi

PREDICT_ARGS=(
  -m interfield.predict
  --checkpoint "$CHECKPOINT"
  --frames-dir0 "$TEST_FRAMES"
  --frames-dir1 "$TEST_FRAMES"
  --root "$SHOW3D_ROOT"
  --stereo-joints "$STEREO_JOINTS"
  --mano "$MANO_SIDECAR"
  --boxes "$HAND_BOXES"
  --temporal-stride "$TEMPORAL_STRIDE"
  --min-temporal-valid-rate "$MIN_TEMPORAL_VALID_RATE"
  --batch-size "$BATCH_SIZE"
  --workers "$WORKERS"
  --device "$DEVICE"
  --allow-synthesized-calibration
  --out "$PREDICTIONS"
)
[[ -n "${MODEL_VERSION:-}" ]] && PREDICT_ARGS+=(--model-version "$MODEL_VERSION")
[[ -n "${DINOV2_CHECKPOINT:-}" ]] && PREDICT_ARGS+=(--dinov2-checkpoint "$DINOV2_CHECKPOINT")
[[ -n "${DINOV2_REPO:-}" ]] && PREDICT_ARGS+=(--dinov2-repo "$DINOV2_REPO")

cd "$PROJECT_ROOT"
"$PYTHON_BIN" "${PREDICT_ARGS[@]}"

"$PYTHON_BIN" -m show3d.interaction_field.validate_submission \
  --manifest "$TEST_MANIFEST" \
  --submission "$PREDICTIONS"

"$PYTHON_BIN" - "$TEST_MANIFEST" "$PREDICTIONS" <<'PY'
import sys
from show3d.interaction_field import validate_submission

report = validate_submission(sys.argv[1], sys.argv[2])
if report.missing_sample_ids or report.unknown_sample_ids or report.malformed_fields:
    raise SystemExit(
        f"Invalid coverage: missing={len(report.missing_sample_ids)} "
        f"unknown={len(report.unknown_sample_ids)} "
        f"malformed={len(report.malformed_fields)}"
    )
if (
    report.left_predicted != report.num_manifest_samples
    or report.right_predicted != report.num_manifest_samples
):
    raise SystemExit("Both hands must be predicted for all manifest samples")
print(f"Strict full-recall check passed: {report.num_manifest_samples} samples")
PY

"$PYTHON_BIN" - "$PREDICTIONS" "$ZIP" <<'PY'
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

source, target = map(Path, sys.argv[1:])
target.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
    archive.write(source, arcname="predictions.jsonl")
print(f"Created {target}")
PY

unzip -t "$ZIP"
ls -lh "$PREDICTIONS" "$ZIP"
