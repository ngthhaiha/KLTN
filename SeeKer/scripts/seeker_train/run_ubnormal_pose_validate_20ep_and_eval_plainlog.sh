#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
VERSION="${VERSION:-v2_ubnormal_pose_validate_20ep}"
RUNS_DIR="${RUNS_DIR:-runs/seeker_train}"
EVAL_RUNS_DIR="${EVAL_RUNS_DIR:-runs/seeker_eval}"
EPOCHS="${EPOCHS:-20}"
CONFIG_PATH="${CONFIG_PATH:-configs/seeker_train/v1_ubnormal_pose_20ep.yaml}"
UBNORMAL_RAW_ROOT="${UBNORMAL_RAW_ROOT:-/home/imagenet/imagenet/UBnormal}"

next_run_id() {
  local n candidate
  n=1
  while :; do
    candidate="$(printf '%s_run%02d' "$VERSION" "$n")"
    if [ ! -e "$RUNS_DIR/$candidate" ] && [ ! -e "$EVAL_RUNS_DIR/${candidate}_test_eval" ] && [ ! -e "exp_dir/UBnormal/$candidate" ]; then
      printf '%s\n' "$candidate"
      return 0
    fi
    n=$((n + 1))
  done
}

RUN_ID="${RUN_ID:-$(next_run_id)}"
RUN_DIR="$RUNS_DIR/$RUN_ID"
EVAL_RUN_DIR="$EVAL_RUNS_DIR/${RUN_ID}_test_eval"
LOG_PATH="$RUN_DIR/train.log"
PLAIN_LOG_PATH="$RUN_DIR/plain_log.txt"
COMMAND_PATH="$RUN_DIR/command.sh"
MANIFEST_PATH="$RUN_DIR/manifest.json"
CKPT_DIR="exp_dir/UBnormal/$RUN_ID"

EVAL_LOG_PATH="$EVAL_RUN_DIR/eval.log"
EVAL_PLAIN_LOG_PATH="$EVAL_RUN_DIR/plain_log.txt"
EVAL_COMMAND_PATH="$EVAL_RUN_DIR/command.sh"
EVAL_MANIFEST_PATH="$EVAL_RUN_DIR/manifest.json"
EVAL_METRICS_PATH="$EVAL_RUN_DIR/metrics_corrected.json"

mkdir -p "$RUN_DIR" "$EVAL_RUN_DIR"
cp "$CONFIG_PATH" "$RUN_DIR/config.yaml"

log() {
  printf '%s\n' "$*" | tee -a "$LOG_PATH"
}

elog() {
  printf '%s\n' "$*" | tee -a "$EVAL_LOG_PATH"
}

require_dir() {
  if [ ! -d "$1" ]; then
    log "ERROR missing directory: $1"
    exit 1
  fi
}

require_file() {
  if [ ! -f "$1" ]; then
    log "ERROR missing file: $1"
    exit 1
  fi
}

find_gt_source() {
  local gt_name="$1"
  local clip_base scene_id direct flat found
  clip_base="${gt_name%_tracks.txt}"
  scene_id="$(printf '%s\n' "$clip_base" | sed -n 's/.*_scene_\([0-9][0-9]*\)_.*/\1/p')"

  if [ -n "$scene_id" ]; then
    direct="$UBNORMAL_RAW_ROOT/Scene${scene_id}/${clip_base}_annotations/$gt_name"
    if [ -f "$direct" ]; then
      printf '%s\n' "$direct"
      return 0
    fi
  fi

  flat="data/UBnormal/gt/$gt_name"
  if [ -f "$flat" ]; then
    printf '%s\n' "$flat"
    return 0
  fi

  found="$(find "$UBNORMAL_RAW_ROOT" -path "*/${clip_base}_annotations/$gt_name" -print -quit)"
  if [ -n "$found" ]; then
    printf '%s\n' "$found"
    return 0
  fi

  return 1
}

prepare_gt_split() {
  local split="$1"
  local pose_dir="data/UBnormal/pose/$split"
  local gt_split_dir="data/UBnormal/gt/$split"
  local created=0
  local existing=0
  local generated_normal=0
  local missing=0

  require_dir "$pose_dir"
  mkdir -p "$gt_split_dir"

  shopt -s nullglob
  local pose_file base gt_name src dst
  for pose_file in "$pose_dir"/*_alphapose_tracked_person.json; do
    base="$(basename "$pose_file")"
    gt_name="${base%_alphapose_tracked_person.json}_tracks.txt"
    dst="$gt_split_dir/$gt_name"

    if [ -e "$dst" ]; then
      existing=$((existing + 1))
      continue
    fi

    if ! src="$(find_gt_source "$gt_name")"; then
      if [[ "$gt_name" == normal_* ]]; then
        "$PYTHON_BIN" - "$pose_file" "$dst" <<'PYGT'
import json
import sys

import numpy as np

pose_path, out_path = sys.argv[1], sys.argv[2]
with open(pose_path, "r", encoding="utf-8") as f:
    pose = json.load(f)

frame_ids = []
for person_tracks in pose.values():
    frame_ids.extend(int(frame_id) for frame_id in person_tracks.keys())

if not frame_ids:
    raise SystemExit(f"Cannot infer frame count from {pose_path}")

gt = np.ones(max(frame_ids) + 1, dtype=np.float32)
with open(out_path, "wb") as f:
    np.save(f, gt)
PYGT
        generated_normal=$((generated_normal + 1))
        continue
      fi
      log "ERROR missing GT for $split: $gt_name"
      missing=$((missing + 1))
      continue
    fi

    ln -s "$src" "$dst"
    created=$((created + 1))
  done
  shopt -u nullglob

  log "GT split=$split created=$created generated_normal=$generated_normal existing=$existing missing=$missing"
  if [ "$missing" -ne 0 ]; then
    exit 1
  fi
}


normalize_validation_gt() {
  "$PYTHON_BIN" - "$UBNORMAL_RAW_ROOT" <<'PYVAL'
import json
import sys
from pathlib import Path

import numpy as np

raw_root = Path(sys.argv[1])
pose_dir = Path("data/UBnormal/pose/validation")
gt_dir = Path("data/UBnormal/gt/validation")
gt_dir.mkdir(parents=True, exist_ok=True)
converted = 0

for pose_path in sorted(pose_dir.glob("*_alphapose_tracked_person.json")):
    clip_base = pose_path.name.replace("_alphapose_tracked_person.json", "")
    gt_path = gt_dir / f"{clip_base}_tracks.txt"

    with open(pose_path, "r", encoding="utf-8") as f:
        pose = json.load(f)

    frame_ids = []
    for person_tracks in pose.values():
        frame_ids.extend(int(frame_id) for frame_id in person_tracks.keys())
    if not frame_ids:
        raise SystemExit(f"Cannot infer frame count from {pose_path}")

    gt = np.ones(max(frame_ids) + 1, dtype=np.float32)
    if clip_base.startswith("abnormal_"):
        scene_id = clip_base.split("_scene_", 1)[1].split("_", 1)[0]
        raw_gt = raw_root / f"Scene{scene_id}" / f"{clip_base}_annotations" / f"{clip_base}_tracks.txt"
        if not raw_gt.exists():
            raise SystemExit(f"Missing raw validation GT: {raw_gt}")
        for line in raw_gt.read_text(encoding="utf-8").splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 3:
                continue
            start = max(0, int(float(parts[1])))
            end = min(len(gt), int(float(parts[2])))
            gt[start:end] = 0.0

    if gt_path.exists() or gt_path.is_symlink():
        gt_path.unlink()
    with open(gt_path, "wb") as f:
        np.save(f, gt)
    converted += 1

print(f"GT validation normalized_npy={converted}")
PYVAL
}

require_dir "$UBNORMAL_RAW_ROOT"
require_dir "data/UBnormal/pose/train"
require_dir "data/UBnormal/pose/validation"
require_dir "data/UBnormal/pose/test"

prepare_gt_split "validation"
normalize_validation_gt
prepare_gt_split "test"

TRAIN_CMD=(
  "$PYTHON_BIN" "scripts/seeker_train/train_ubnormal_pose_validate_corrected_gt.py"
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
  printf 'bash scripts/seeker_train/run_ubnormal_pose_validate_20ep_and_eval_plainlog.sh\n'
  printf '\n# Direct training command used by this run:\n'
  printf '%q ' "${TRAIN_CMD[@]}"
  printf '\n'
} > "$COMMAND_PATH"

{
  printf 'Train lại SeeKer trên UBnormal pose data được trích từ STGNF_PoseFlow, 20 epochs.\n'
  printf 'Lần này có validate theo epoch bằng GT validation lấy từ /home/imagenet/imagenet/UBnormal.\n'
  printf 'Metric validation chính: corrected GT direction, vì GT local đang có normal_* = 1 nên dùng 0 là abnormal.\n'
  printf 'Input train: data/UBnormal/pose/train\n'
  printf 'Input validation: data/UBnormal/pose/validation\n'
  printf 'Input test: data/UBnormal/pose/test\n'
  printf 'Run folder: %s\n' "$RUN_DIR"
  printf 'Checkpoint folder: %s\n' "$CKPT_DIR"
} > "$PLAIN_LOG_PATH"

while IFS= read -r line; do
  log "$line"
done < "$PLAIN_LOG_PATH"

log "=== SeeKer UBnormal train with validation start ==="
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
require_file "$checkpoint_epoch"

VAL_AUC="$(grep -a 'AUC on val corrected:' "$LOG_PATH" | tail -n 1 | awk '{print $5}')"
VAL_FPR95="$(grep -a 'FPR@95 on val corrected:' "$LOG_PATH" | tail -n 1 | awk '{print $5}')"
VAL_AP="$(grep -a 'Average Precision on val corrected:' "$LOG_PATH" | tail -n 1 | awk '{print $6}')"
VAL_ORIG_AUC="$(grep -a 'AUC on val original:' "$LOG_PATH" | tail -n 1 | awk '{print $5}')"

{
  printf 'Validation corrected AUC cuối: %s\n' "$VAL_AUC"
  printf 'Validation corrected FPR@95 cuối: %s\n' "$VAL_FPR95"
  printf 'Validation corrected Average Precision cuối: %s\n' "$VAL_AP"
  printf 'Validation original-code AUC cuối: %s\n' "$VAL_ORIG_AUC"
  printf 'Checkpoint epoch 20: %s\n' "$checkpoint_epoch"
} >> "$PLAIN_LOG_PATH"

EVAL_CMD=(
  "$PYTHON_BIN" "scripts/seeker_train/eval_ubnormal_pose_test_corrected_gt.py"
  "--run_dir" "$EVAL_RUN_DIR"
  "--dataset" "UBnormal"
  "--data_dir" "data"
  "--checkpoint" "$checkpoint_epoch"
  "--batch_size" "256"
  "--seg_len" "24"
  "--seg_stride" "1"
  "--model_optimizer" "adam"
  "--model_lr" "0.001"
  "--n_layers" "1"
  "--expansion_factor" "3"
  "--droppout" "0"
  "--filter_conf" "0"
  "--train_seg_conf_th" "0.0"
  "--device" "cuda"
  "--num_workers" "0"
  "--seed" "999"
)

{
  printf '#!/usr/bin/env bash\n'
  printf 'cd %q\n' "$REPO_ROOT"
  printf '%q ' "${EVAL_CMD[@]}"
  printf '\n'
} > "$EVAL_COMMAND_PATH"

{
  printf 'Evaluate SeeKer checkpoint mới trên test UBnormal pose data được trích từ STGNF_PoseFlow.\n'
  printf 'Checkpoint: %s\n' "$checkpoint_epoch"
  printf 'Input test: data/UBnormal/pose/test\n'
  printf 'GT test: data/UBnormal/gt/test\n'
  printf 'Metric chính: corrected GT direction, dùng 0 là abnormal.\n'
  printf 'Run folder: %s\n' "$EVAL_RUN_DIR"
} > "$EVAL_PLAIN_LOG_PATH"

while IFS= read -r line; do
  elog "$line"
done < "$EVAL_PLAIN_LOG_PATH"

elog "=== SeeKer UBnormal corrected test eval start ==="
elog "repo=$REPO_ROOT"
elog "run_dir=$EVAL_RUN_DIR"
elog "python=$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
elog "checkpoint=$checkpoint_epoch"
elog "command=${EVAL_CMD[*]}"

set +e
"${EVAL_CMD[@]}" 2>&1 | tee -a "$EVAL_LOG_PATH"
eval_exit=${PIPESTATUS[0]}
set -e

if [ "$eval_exit" -ne 0 ]; then
  elog "FAILED eval exit=$eval_exit"
  exit "$eval_exit"
fi

TEST_AUC="$(grep -a 'AUC corrected:' "$EVAL_LOG_PATH" | tail -n 1 | awk '{print $3}')"
TEST_FPR95="$(grep -a 'FPR@95 corrected:' "$EVAL_LOG_PATH" | tail -n 1 | awk '{print $3}')"
TEST_AP="$(grep -a 'Average Precision corrected:' "$EVAL_LOG_PATH" | tail -n 1 | awk '{print $4}')"
TEST_ORIG_AUC="$(grep -a 'AUC original:' "$EVAL_LOG_PATH" | tail -n 1 | awk '{print $3}')"

{
  printf 'AUC test corrected: %s\n' "$TEST_AUC"
  printf 'FPR@95 corrected: %s\n' "$TEST_FPR95"
  printf 'Average Precision corrected: %s\n' "$TEST_AP"
  printf 'AUC original code: %s\n' "$TEST_ORIG_AUC"
} >> "$EVAL_PLAIN_LOG_PATH"

{
  printf 'Test corrected AUC: %s\n' "$TEST_AUC"
  printf 'Test corrected FPR@95: %s\n' "$TEST_FPR95"
  printf 'Test corrected Average Precision: %s\n' "$TEST_AP"
  printf 'Eval run folder: %s\n' "$EVAL_RUN_DIR"
} >> "$PLAIN_LOG_PATH"

{
  printf '{\n'
  printf '  "version": "%s",\n' "$VERSION"
  printf '  "run_id": "%s",\n' "$RUN_ID"
  printf '  "status": "complete",\n'
  printf '  "epochs": %s,\n' "$EPOCHS"
  printf '  "dataset": "UBnormal",\n'
  printf '  "run_dir": "%s",\n' "$RUN_DIR"
  printf '  "log": "%s",\n' "$LOG_PATH"
  printf '  "plain_log": "%s",\n' "$PLAIN_LOG_PATH"
  printf '  "command": "%s",\n' "$COMMAND_PATH"
  printf '  "checkpoint_dir": "%s",\n' "$CKPT_DIR"
  printf '  "checkpoint_epoch": "%s",\n' "$checkpoint_epoch"
  printf '  "validation_auc_corrected": "%s",\n' "$VAL_AUC"
  printf '  "validation_fpr_at_95_corrected": "%s",\n' "$VAL_FPR95"
  printf '  "validation_average_precision_corrected": "%s",\n' "$VAL_AP"
  printf '  "test_auc_corrected": "%s",\n' "$TEST_AUC"
  printf '  "test_fpr_at_95_corrected": "%s",\n' "$TEST_FPR95"
  printf '  "test_average_precision_corrected": "%s",\n' "$TEST_AP"
  printf '  "eval_run_dir": "%s"\n' "$EVAL_RUN_DIR"
  printf '}\n'
} > "$MANIFEST_PATH"

{
  printf '{\n'
  printf '  "version": "%s_test_eval",\n' "$VERSION"
  printf '  "run_id": "%s_test_eval",\n' "$RUN_ID"
  printf '  "status": "complete",\n'
  printf '  "dataset": "UBnormal",\n'
  printf '  "split": "test",\n'
  printf '  "checkpoint": "%s",\n' "$checkpoint_epoch"
  printf '  "run_dir": "%s",\n' "$EVAL_RUN_DIR"
  printf '  "log": "%s",\n' "$EVAL_LOG_PATH"
  printf '  "plain_log": "%s",\n' "$EVAL_PLAIN_LOG_PATH"
  printf '  "metrics": "%s",\n' "$EVAL_METRICS_PATH"
  printf '  "command": "%s",\n' "$EVAL_COMMAND_PATH"
  printf '  "auc_corrected": "%s",\n' "$TEST_AUC"
  printf '  "fpr_at_95_corrected": "%s",\n' "$TEST_FPR95"
  printf '  "average_precision_corrected": "%s",\n' "$TEST_AP"
  printf '  "auc_original_code": "%s"\n' "$TEST_ORIG_AUC"
  printf '}\n'
} > "$EVAL_MANIFEST_PATH"

log "=== TRAIN AND EVAL COMPLETE ==="
log "checkpoint_epoch=$checkpoint_epoch"
log "validation_auc_corrected=$VAL_AUC"
log "test_auc_corrected=$TEST_AUC"
log "manifest=$MANIFEST_PATH"
elog "=== EVAL COMPLETE ==="
elog "AUC corrected=$TEST_AUC"
elog "FPR@95 corrected=$TEST_FPR95"
elog "Average Precision corrected=$TEST_AP"
elog "manifest=$EVAL_MANIFEST_PATH"
