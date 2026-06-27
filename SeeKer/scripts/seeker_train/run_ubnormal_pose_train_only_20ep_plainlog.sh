#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-configs/seeker_train/v1_ubnormal_pose_20ep.yaml}"
VERSION="${VERSION:-v1_ubnormal_pose_train_only_20ep_plainlog}"
EPOCHS="${EPOCHS:-20}"
RUNS_DIR="${RUNS_DIR:-runs/seeker_train}"

next_run_id() {
  local n candidate
  n=1
  while :; do
    candidate="$(printf '%s_run%02d' "$VERSION" "$n")"
    if [ ! -e "$RUNS_DIR/$candidate" ] && [ ! -e "exp_dir/UBnormal/$candidate" ]; then
      printf '%s\n' "$candidate"
      return 0
    fi
    n=$((n + 1))
  done
}

RUN_ID="${RUN_ID:-$(next_run_id)}"
RUN_DIR="$RUNS_DIR/$RUN_ID"
LOG_PATH="$RUN_DIR/train.log"
PLAIN_LOG_PATH="$RUN_DIR/plain_log.txt"
COMMAND_PATH="$RUN_DIR/command.sh"
MANIFEST_PATH="$RUN_DIR/manifest.json"
CKPT_DIR="exp_dir/UBnormal/$RUN_ID"

mkdir -p "$RUN_DIR"
cp "$CONFIG_PATH" "$RUN_DIR/config.yaml"

log() {
  printf '%s\n' "$*" | tee -a "$LOG_PATH"
}

require_dir() {
  if [ ! -d "$1" ]; then
    log "ERROR missing directory: $1"
    exit 1
  fi
}

prepare_gt_split() {
  local split="$1"
  local pose_dir="data/UBnormal/pose/$split"
  local gt_root="data/UBnormal/gt"
  local gt_split_dir="$gt_root/$split"
  local created=0
  local existing=0
  local missing=0
  local mismatched=0

  require_dir "$pose_dir"
  require_dir "$gt_root"
  mkdir -p "$gt_split_dir"

  shopt -s nullglob
  local pose_file base gt_name src dst target
  for pose_file in "$pose_dir"/*_alphapose_tracked_person.json; do
    base="$(basename "$pose_file")"
    gt_name="${base%_alphapose_tracked_person.json}_tracks.txt"
    src="$gt_root/$gt_name"
    dst="$gt_split_dir/$gt_name"

    if [ ! -f "$src" ]; then
      log "ERROR missing GT for $split: $src"
      missing=$((missing + 1))
      continue
    fi

    if [ -L "$dst" ]; then
      target="$(readlink "$dst")"
      if [ "$target" = "../$gt_name" ]; then
        existing=$((existing + 1))
      else
        log "ERROR existing symlink points elsewhere: $dst -> $target"
        mismatched=$((mismatched + 1))
      fi
    elif [ -e "$dst" ]; then
      existing=$((existing + 1))
    else
      ln -s "../$gt_name" "$dst"
      created=$((created + 1))
    fi
  done
  shopt -u nullglob

  log "GT split=$split created=$created existing=$existing missing=$missing mismatched=$mismatched"
  if [ "$missing" -ne 0 ] || [ "$mismatched" -ne 0 ]; then
    exit 1
  fi
}

require_dir "data/UBnormal/pose/train"
require_dir "data/UBnormal/pose/test"
prepare_gt_split "test"

TRAIN_CMD=(
  "$PYTHON_BIN" "scripts/seeker_train/train_ubnormal_pose_train_only.py"
  "--dataset" "UBnormal"
  "--data_dir" "data"
  "--epochs" "$EPOCHS"
  "--model_lr" "0.001"
  "--batch_size" "256"
  "--seg_len" "24"
  "--seg_stride" "1"
  "--model_optimizer" "adam"
  "--n_layers" "1"
  "--expansion_factor" "3"
  "--droppout" "0"
  "--filter_conf" "0"
  "--train_seg_conf_th" "0.0"
  "--device" "cuda"
  "--num_workers" "0"
  "--seed" "999"
  "--run_dir" "$RUN_DIR"
  "--output_ckpt_dir" "$CKPT_DIR"
)

{
  printf '#!/usr/bin/env bash\n'
  printf 'cd %q\n' "$REPO_ROOT"
  printf 'PYTHON_BIN=%q CONFIG_PATH=%q bash scripts/seeker_train/run_ubnormal_pose_train_only_20ep_plainlog.sh\n' "$PYTHON_BIN" "$CONFIG_PATH"
  printf '\n# Direct training command used by this run:\n'
  printf '%q ' "${TRAIN_CMD[@]}"
  printf '\n'
} > "$COMMAND_PATH"

{
  printf 'Đang train SeeKer trên data được trích từ STGNF_PoseFlow 20e.\n'
  printf 'Dataset: UBnormal pose\n'
  printf 'Input train: data/UBnormal/pose/train\n'
  printf 'Input test: data/UBnormal/pose/test\n'
  printf 'Mode: train-only, không validate theo epoch vì UBnormal validation GT không có đủ trong data/UBnormal/gt.\n'
  printf 'Run folder: %s\n' "$RUN_DIR"
  printf 'Checkpoint epoch 20: %s/checkpoint_epoch_%s.pth\n' "$CKPT_DIR" "$EPOCHS"
} > "$PLAIN_LOG_PATH"

while IFS= read -r line; do
  log "$line"
done < "$PLAIN_LOG_PATH"

log "=== SeeKer UBnormal pose train-only start ==="
log "repo=$REPO_ROOT"
log "run_dir=$RUN_DIR"
log "python=$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
log "config=$CONFIG_PATH"
log "checkpoint_dir=$CKPT_DIR"
log "command=${TRAIN_CMD[*]}"

set +e
"${TRAIN_CMD[@]}" 2>&1 | tee -a "$LOG_PATH"
train_exit=${PIPESTATUS[0]}
set -e

if [ "$train_exit" -ne 0 ]; then
  log "FAILED train exit=$train_exit"
  exit "$train_exit"
fi

checkpoint_epoch="$CKPT_DIR/checkpoint_epoch_${EPOCHS}.pth"
if [ ! -f "$checkpoint_epoch" ]; then
  log "ERROR train finished but checkpoint not found: $checkpoint_epoch"
  exit 1
fi

{
  printf '{\n'
  printf '  "version": "%s",\n' "$VERSION"
  printf '  "run_id": "%s",\n' "$RUN_ID"
  printf '  "status": "complete",\n'
  printf '  "epochs": %s,\n' "$EPOCHS"
  printf '  "run_dir": "%s",\n' "$RUN_DIR"
  printf '  "config": "%s",\n' "$RUN_DIR/config.yaml"
  printf '  "log": "%s",\n' "$LOG_PATH"
  printf '  "plain_log": "%s",\n' "$PLAIN_LOG_PATH"
  printf '  "command": "%s",\n' "$COMMAND_PATH"
  printf '  "checkpoint_dir": "%s",\n' "$CKPT_DIR"
  printf '  "checkpoint_epoch": "%s"\n' "$checkpoint_epoch"
  printf '}\n'
} > "$MANIFEST_PATH"

log "=== TRAIN COMPLETE ==="
log "checkpoint_epoch=$checkpoint_epoch"
log "manifest=$MANIFEST_PATH"
