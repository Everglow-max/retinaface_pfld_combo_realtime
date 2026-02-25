#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CONDA_BIN="${CONDA_BIN:-$HOME/miniconda3/bin/conda}"
ENV_NAME="${COMBO_ENV:-pfld}"
RETINA_MODEL="${RETINA_MODEL:-/home/everglow/Downloads/rknn/rknn/examples/RetinaFace/model/RetinaFace_mobile320.onnx}"
PFLD_MODEL="${PFLD_MODEL:-/home/everglow/PFLD-pytorch/checkpoint/snapshot/checkpoint_best.pth.tar}"
PFLD_REPO="${PFLD_REPO:-/home/everglow/PFLD-pytorch}"
CAMERA_ID="${CAMERA_ID:-0}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-480}"
RETINA_PROVIDER="${RETINA_PROVIDER:-cpu}"
RETINA_THREADS="${RETINA_THREADS:-2}"
PFLD_DEVICE="${PFLD_DEVICE:-cpu}"
PFLD_THREADS="${PFLD_THREADS:-2}"
SCORE_THRESH="${SCORE_THRESH:-0.6}"
NMS_THRESH="${NMS_THRESH:-0.4}"
CROP_SCALE="${CROP_SCALE:-1.2}"
MAX_FACES="${MAX_FACES:-5}"
DETECT_INTERVAL="${DETECT_INTERVAL:-1}"
MEAN_VALUES="${MEAN_VALUES:-104,117,123}"
KEYPOINT_MODE="${KEYPOINT_MODE:-fixed}"
NOSE_SOURCE="${NOSE_SOURCE:-retina}"
NOSE_INDEX="${NOSE_INDEX:-57}"
UPPER_LIP_INDEX="${UPPER_LIP_INDEX:-79}"
LOWER_LIP_INDEX="${LOWER_LIP_INDEX:-85}"
UL_STABILIZE="${UL_STABILIZE:-1}"
UL_SMOOTH_ALPHA="${UL_SMOOTH_ALPHA:-0.25}"
UL_MAX_JUMP_RATIO="${UL_MAX_JUMP_RATIO:-0.08}"
TRACK_MATCH_RATIO="${TRACK_MATCH_RATIO:-0.6}"
TRACK_TTL="${TRACK_TTL:-10}"

if [ ! -x "$CONDA_BIN" ]; then
  echo "Conda not found: $CONDA_BIN"
  echo "Set CONDA_BIN to your conda executable path."
  exit 1
fi

if [ ! -f "$RETINA_MODEL" ]; then
  echo "RetinaFace model not found: $RETINA_MODEL"
  exit 1
fi

if [ ! -f "$PFLD_MODEL" ]; then
  echo "PFLD model not found: $PFLD_MODEL"
  exit 1
fi

echo "env=$ENV_NAME camera_id=$CAMERA_ID"
echo "retina_model=$RETINA_MODEL"
echo "pfld_model=$PFLD_MODEL"
echo "video=${WIDTH}x${HEIGHT}"
echo "retina_provider=$RETINA_PROVIDER retina_threads=$RETINA_THREADS"
echo "pfld_device=$PFLD_DEVICE pfld_threads=$PFLD_THREADS"
echo "keypoints: mode=$KEYPOINT_MODE source=$NOSE_SOURCE nose=$NOSE_INDEX upper=$UPPER_LIP_INDEX lower=$LOWER_LIP_INDEX"
echo "ul_stabilize=$UL_STABILIZE alpha=$UL_SMOOTH_ALPHA max_jump_ratio=$UL_MAX_JUMP_RATIO match_ratio=$TRACK_MATCH_RATIO ttl=$TRACK_TTL"

echo "Running RetinaFace + PFLD realtime demo..."

cmd=(
  "$CONDA_BIN" run -n "$ENV_NAME" python "$ROOT/combo_camera.py"
  --retina_model "$RETINA_MODEL"
  --pfld_model "$PFLD_MODEL"
  --pfld_repo "$PFLD_REPO"
  --camera_id "$CAMERA_ID"
  --width "$WIDTH"
  --height "$HEIGHT"
  --retina_provider "$RETINA_PROVIDER"
  --retina_threads "$RETINA_THREADS"
  --pfld_device "$PFLD_DEVICE"
  --pfld_threads "$PFLD_THREADS"
  --score_thresh "$SCORE_THRESH"
  --nms_thresh "$NMS_THRESH"
  --crop_scale "$CROP_SCALE"
  --max_faces "$MAX_FACES"
  --detect_interval "$DETECT_INTERVAL"
  --mean_values "$MEAN_VALUES"
  --keypoint_mode "$KEYPOINT_MODE"
  --nose_source "$NOSE_SOURCE"
  --nose_index "$NOSE_INDEX"
  --upper_lip_index "$UPPER_LIP_INDEX"
  --lower_lip_index "$LOWER_LIP_INDEX"
  --ul_smooth_alpha "$UL_SMOOTH_ALPHA"
  --ul_max_jump_ratio "$UL_MAX_JUMP_RATIO"
  --track_match_ratio "$TRACK_MATCH_RATIO"
  --track_ttl "$TRACK_TTL"
)

if [ "$UL_STABILIZE" = "0" ]; then
  cmd+=(--no_ul_stabilize)
fi

exec "${cmd[@]}"
