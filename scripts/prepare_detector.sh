#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$PROJECT_ROOT/src${SHOW3D_API_DIR:+:$SHOW3D_API_DIR}${PYTHONPATH:+:$PYTHONPATH}"

OUT_ROOT="${OUT_ROOT:-$PROJECT_ROOT/outputs/detector}"
DETECTOR_DATASET="${DETECTOR_DATASET:-$OUT_ROOT/dataset}"
DETECTOR_RUN_NAME="${DETECTOR_RUN_NAME:-show3d_hand}"
DETECTOR_RUN="${DETECTOR_RUN:-$OUT_ROOT/$DETECTOR_RUN_NAME}"
FRAMES_DIR="${FRAMES_DIR:-$PROJECT_ROOT/data/frames_10fps_both}"
GT_BOXES="${GT_BOXES:-$FRAMES_DIR/hand_boxes.jsonl}"
YOLO_BASE_MODEL="${YOLO_BASE_MODEL:-yolov8n.pt}"
DETECTOR_WEIGHTS="${DETECTOR_WEIGHTS:-$DETECTOR_RUN/weights/last.pt}"
DETECTOR_PROVENANCE="${DETECTOR_PROVENANCE:-$DETECTOR_RUN/training_provenance.json}"
PRED_BOXES="${PRED_BOXES:-$OUT_ROOT/hand_boxes_yolo.jsonl}"
PRED_BOXES_PROVENANCE="${PRED_BOXES_PROVENANCE:-$OUT_ROOT/hand_boxes_yolo.provenance.json}"
EXCLUDE_SUBJECTS="${EXCLUDE_SUBJECTS:-}"
VAL_SUBJECTS="${VAL_SUBJECTS:-}"
DEVICE="${DEVICE:-0}"
STAGE="${1:-all}"

make_dataset() {
  local args=(
    -m interfield.detector make-dataset
    --frames-dir "$FRAMES_DIR"
    --boxes "$GT_BOXES"
    --out "$DETECTOR_DATASET"
  )
  if [[ -n "$VAL_SUBJECTS" ]]; then
    read -r -a val_arr <<< "$VAL_SUBJECTS"
    args+=(--val-subjects "${val_arr[@]}")
  else
    args+=(--val-subjects)
  fi
  if [[ -n "$EXCLUDE_SUBJECTS" ]]; then
    read -r -a exc_arr <<< "$EXCLUDE_SUBJECTS"
    args+=(--exclude-subjects "${exc_arr[@]}")
  fi
  "$PYTHON_BIN" "${args[@]}"
}

train_detector() {
  if [[ ! -f "$DETECTOR_DATASET/hand.yaml" ]]; then
    echo "Detector dataset not found: $DETECTOR_DATASET/hand.yaml" >&2
    exit 1
  fi
  "$PYTHON_BIN" -m interfield.detector train \
    --data "$DETECTOR_DATASET/hand.yaml" \
    --model "$YOLO_BASE_MODEL" \
    --epochs "${DETECTOR_EPOCHS:-50}" \
    --imgsz "${DETECTOR_IMAGE_SIZE:-640}" \
    --batch "${DETECTOR_BATCH_SIZE:-32}" \
    --device "$DEVICE" \
    --workers "${DETECTOR_WORKERS:-8}" \
    --project "$OUT_ROOT" \
    --name "$DETECTOR_RUN_NAME"
}

predict_boxes() {
  if [[ ! -f "$DETECTOR_WEIGHTS" ]]; then
    echo "Detector weights not found: $DETECTOR_WEIGHTS" >&2
    exit 1
  fi
  local args=(
    -m interfield.detector predict
    --frames-dir "$FRAMES_DIR"
    --model "$DETECTOR_WEIGHTS"
    --out "$PRED_BOXES"
    --conf "${DETECTOR_CONFIDENCE:-0.05}"
    --iou "${DETECTOR_IOU:-0.7}"
    --device "$DEVICE"
    --provenance-out "$PRED_BOXES_PROVENANCE"
  )
  [[ -f "$DETECTOR_PROVENANCE" ]] && args+=(--detector-provenance "$DETECTOR_PROVENANCE")
  "$PYTHON_BIN" "${args[@]}"
}

case "$STAGE" in
  dataset) make_dataset ;;
  detector) train_detector ;;
  boxes) predict_boxes ;;
  all)
    make_dataset
    train_detector
    predict_boxes
    ;;
  *)
    echo "Usage: $0 [dataset|detector|boxes|all]" >&2
    exit 2
    ;;
esac
