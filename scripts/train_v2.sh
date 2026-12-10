#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$PROJECT_ROOT/src${SHOW3D_API_DIR:+:$SHOW3D_API_DIR}${PYTHONPATH:+:$PYTHONPATH}"

MODE="${MODE:-dev}"  # dev | full
SHOW3D_ROOT="${SHOW3D_ROOT:?Set SHOW3D_ROOT to the SHOW3D dataset directory}"
FRAMES_ROOT="${FRAMES_ROOT:?Set FRAMES_ROOT to the extracted stereo frames directory}"
STEREO_JOINTS="${STEREO_JOINTS:?Set STEREO_JOINTS to the stereo hand joints .npz sidecar}"
MANO_SIDECAR="${MANO_SIDECAR:?Set MANO_SIDECAR to the MANO parameters .npz sidecar}"
HAND_BOXES="${HAND_BOXES:?Set HAND_BOXES to the YOLO hand boxes .jsonl file}"
OUT="${OUT:-$PROJECT_ROOT/checkpoints/interfield_v2_${MODE}.pt}"

ARGS=(
  -m interfield.train
  --model-version v2
  --frames-dir0 "$FRAMES_ROOT"
  --frames-dir1 "${FRAMES_DIR1:-$FRAMES_ROOT}"
  --root "$SHOW3D_ROOT"
  --stereo-joints "$STEREO_JOINTS"
  --mano "$MANO_SIDECAR"
  --boxes "$HAND_BOXES"
  --epochs "${EPOCHS:-12}"
  --batch-size "${BATCH_SIZE:-8}"
  --grad-accum-steps "${GRAD_ACCUM_STEPS:-2}"
  --workers "${WORKERS:-8}"
  --temporal-stride "${TEMPORAL_STRIDE:-12}"
  --decoder-layers "${DECODER_LAYERS:-2}"
  --roi-radius-pixels "${ROI_RADIUS_PIXELS:-42}"
  --roi-grid-size "${ROI_GRID_SIZE:-3}"
  --cad-samples "${CAD_SAMPLES:-128}"
  --left-loss-weight "${LEFT_LOSS_WEIGHT:-1.0}"
  --right-loss-weight "${RIGHT_LOSS_WEIGHT:-1.0}"
  --lr "${LR:-1.5e-4}"
  --backbone-lr "${BACKBONE_LR:-7.5e-6}"
  --ema-decay "${EMA_DECAY:-0.9999}"
  --device "${DEVICE:-auto}"
  --wandb-mode "${WANDB_MODE:-disabled}"
  --out "$OUT"
)

if [[ "$MODE" == "full" ]]; then
  ARGS+=(--val-subjects)
else
  read -r -a VAL_SUBJECT_ARRAY <<< "${VAL_SUBJECTS:-XYZ109 LYA722}"
  ARGS+=(--val-subjects "${VAL_SUBJECT_ARRAY[@]}")
fi

[[ -n "${BASE_CHECKPOINT:-}" ]] && ARGS+=(--base-checkpoint "$BASE_CHECKPOINT")
[[ -n "${DINOV2_CHECKPOINT:-}" ]] && ARGS+=(--dinov2-checkpoint "$DINOV2_CHECKPOINT")
[[ -n "${DINOV2_REPO:-}" ]] && ARGS+=(--dinov2-repo "$DINOV2_REPO")
[[ "${STRICT_CLEAN_VAL:-0}" == "1" ]] && ARGS+=(--strict-clean-val)
[[ -n "${BOXES_PROVENANCE:-}" ]] && ARGS+=(--boxes-provenance "$BOXES_PROVENANCE")
[[ -n "${TRAIN_LIMIT:-}" ]] && ARGS+=(--train-limit "$TRAIN_LIMIT")
[[ -n "${VAL_LIMIT:-}" ]] && ARGS+=(--val-limit "$VAL_LIMIT")
[[ -n "${WANDB_PROJECT:-}" ]] && ARGS+=(--wandb-project "$WANDB_PROJECT")
[[ -n "${WANDB_ENTITY:-}" ]] && ARGS+=(--wandb-entity "$WANDB_ENTITY")
[[ -n "${WANDB_RUN_NAME:-}" ]] && ARGS+=(--wandb-run-name "$WANDB_RUN_NAME")

cd "$PROJECT_ROOT"
exec "$PYTHON_BIN" "${ARGS[@]}"
