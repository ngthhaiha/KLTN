#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
VERSION="${VERSION:-v3_ubnormal_pose_official_gt_20ep}"
RUNS_DIR="${RUNS_DIR:-runs/seeker_train}"
EVAL_RUNS_DIR="${EVAL_RUNS_DIR:-runs/seeker_eval}"
EPOCHS="${EPOCHS:-20}"
CONFIG_PATH="${CONFIG_PATH:-configs/seeker_train/v1_ubnormal_pose_20ep.yaml}"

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
AUDIT_LOG_PATH="$RUN_DIR/gt_audit_before_train.txt"
CKPT_DIR="exp_dir/UBnormal/$RUN_ID"

EVAL_LOG_PATH="$EVAL_RUN_DIR/eval.log"
EVAL_PLAIN_LOG_PATH="$EVAL_RUN_DIR/plain_log.txt"
EVAL_COMMAND_PATH="$EVAL_RUN_DIR/command.sh"
EVAL_MANIFEST_PATH="$EVAL_RUN_DIR/manifest.json"
EVAL_METRICS_PATH="$EVAL_RUN_DIR/metrics_official.json"

mkdir -p "$RUN_DIR" "$EVAL_RUN_DIR"
cp "$CONFIG_PATH" "$RUN_DIR/config.yaml"

log() {
  printf '%s\n' "$*" | tee -a "$LOG_PATH"
}

elog() {
  printf '%s\n' "$*" | tee -a "$EVAL_LOG_PATH"
}

require_file() {
  if [ ! -f "$1" ]; then
    log "ERROR missing file: $1"
    exit 1
  fi
}

TRAIN_CMD=(
  "$PYTHON_BIN" "scripts/seeker_train/train_ubnormal_pose_official_gt.py"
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
  printf 'bash scripts/seeker_train/run_ubnormal_pose_official_gt_20ep_and_eval_plainlog.sh\n'
  printf '\n# Direct training command used by this run:\n'
  printf '%q ' "${TRAIN_CMD[@]}"
  printf '\n'
} > "$COMMAND_PATH"
chmod +x "$COMMAND_PATH"

{
  printf 'Train SeeKer trên UBnormal pose data được trích từ STGNF_PoseFlow, 20 epochs.\n'
  printf 'GT đã được fix theo official UBnormal trước khi train.\n'
  printf 'Metric validation dùng trực tiếp official GT: 1 = abnormal, 0 = normal.\n'
  printf 'Input train: data/UBnormal/pose/train\n'
  printf 'Input validation: data/UBnormal/pose/validation\n'
  printf 'Input test: data/UBnormal/pose/test\n'
  printf 'GT validation: data/UBnormal/gt/validation\n'
  printf 'GT test: data/UBnormal/gt/test\n'
  printf 'Run folder: %s\n' "$RUN_DIR"
  printf 'Checkpoint folder: %s\n' "$CKPT_DIR"
} > "$PLAIN_LOG_PATH"

while IFS= read -r line; do
  log "$line"
done < "$PLAIN_LOG_PATH"

log "=== UBnormal official GT audit before train ==="
"$PYTHON_BIN" scripts/seeker_train/audit_rebuild_ubnormal_official_split_gt.py 2>&1 | tee "$AUDIT_LOG_PATH" | tee -a "$LOG_PATH"

if grep -Eq 'missing=[1-9]|extra=[1-9]|bad_load=[1-9]|mismatch=[1-9]|non_binary=[1-9]|short_vs_pose=[1-9]' "$AUDIT_LOG_PATH"; then
  log "ERROR GT/pose audit failed. Train stopped."
  exit 1
fi

log "=== SeeKer UBnormal official-GT train start ==="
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

VAL_AUC="$(grep -a 'AUC on val:' "$LOG_PATH" | tail -n 1 | awk '{print $4}')"
VAL_FPR95="$(grep -a 'FPR@95:' "$LOG_PATH" | tail -n 1 | awk '{print $2}')"
VAL_AP="$(grep -a 'Average Precision:' "$LOG_PATH" | tail -n 1 | awk '{print $3}')"

{
  printf 'Validation AUC cuối official GT: %s\n' "$VAL_AUC"
  printf 'Validation FPR@95 cuối official GT: %s\n' "$VAL_FPR95"
  printf 'Validation Average Precision cuối official GT: %s\n' "$VAL_AP"
  printf 'Checkpoint epoch 20: %s\n' "$checkpoint_epoch"
} >> "$PLAIN_LOG_PATH"

EVAL_CMD=(
  "$PYTHON_BIN" "scripts/seeker_train/eval_ubnormal_pose_test_official_gt.py"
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
chmod +x "$EVAL_COMMAND_PATH"

{
  printf 'Evaluate SeeKer checkpoint mới trên test UBnormal pose data được trích từ STGNF_PoseFlow.\n'
  printf 'Checkpoint: %s\n' "$checkpoint_epoch"
  printf 'Input test: data/UBnormal/pose/test\n'
  printf 'GT test: data/UBnormal/gt/test\n'
  printf 'Metric chính: official UBnormal GT, 1 = abnormal, 0 = normal.\n'
  printf 'Run folder: %s\n' "$EVAL_RUN_DIR"
} > "$EVAL_PLAIN_LOG_PATH"

while IFS= read -r line; do
  elog "$line"
done < "$EVAL_PLAIN_LOG_PATH"

elog "=== SeeKer UBnormal official-GT test eval start ==="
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

TEST_AUC="$(grep -a 'AUC official:' "$EVAL_LOG_PATH" | tail -n 1 | awk '{print $3}')"
TEST_FPR95="$(grep -a 'FPR@95 official:' "$EVAL_LOG_PATH" | tail -n 1 | awk '{print $3}')"
TEST_AP="$(grep -a 'Average Precision official:' "$EVAL_LOG_PATH" | tail -n 1 | awk '{print $4}')"

{
  printf 'AUC test official GT: %s\n' "$TEST_AUC"
  printf 'FPR@95 test official GT: %s\n' "$TEST_FPR95"
  printf 'Average Precision test official GT: %s\n' "$TEST_AP"
} >> "$EVAL_PLAIN_LOG_PATH"

{
  printf 'Test AUC official GT: %s\n' "$TEST_AUC"
  printf 'Test FPR@95 official GT: %s\n' "$TEST_FPR95"
  printf 'Test Average Precision official GT: %s\n' "$TEST_AP"
  printf 'Eval run folder: %s\n' "$EVAL_RUN_DIR"
} >> "$PLAIN_LOG_PATH"

{
  printf '{\n'
  printf '  "version": "%s",\n' "$VERSION"
  printf '  "run_id": "%s",\n' "$RUN_ID"
  printf '  "status": "complete",\n'
  printf '  "epochs": %s,\n' "$EPOCHS"
  printf '  "dataset": "UBnormal",\n'
  printf '  "gt_convention": "official UBnormal, 1=abnormal, 0=normal",\n'
  printf '  "run_dir": "%s",\n' "$RUN_DIR"
  printf '  "log": "%s",\n' "$LOG_PATH"
  printf '  "plain_log": "%s",\n' "$PLAIN_LOG_PATH"
  printf '  "command": "%s",\n' "$COMMAND_PATH"
  printf '  "checkpoint_dir": "%s",\n' "$CKPT_DIR"
  printf '  "checkpoint_epoch": "%s",\n' "$checkpoint_epoch"
  printf '  "validation_auc": "%s",\n' "$VAL_AUC"
  printf '  "validation_fpr_at_95": "%s",\n' "$VAL_FPR95"
  printf '  "validation_average_precision": "%s",\n' "$VAL_AP"
  printf '  "test_auc": "%s",\n' "$TEST_AUC"
  printf '  "test_fpr_at_95": "%s",\n' "$TEST_FPR95"
  printf '  "test_average_precision": "%s",\n' "$TEST_AP"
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
  printf '  "gt_convention": "official UBnormal, 1=abnormal, 0=normal",\n'
  printf '  "checkpoint": "%s",\n' "$checkpoint_epoch"
  printf '  "run_dir": "%s",\n' "$EVAL_RUN_DIR"
  printf '  "log": "%s",\n' "$EVAL_LOG_PATH"
  printf '  "plain_log": "%s",\n' "$EVAL_PLAIN_LOG_PATH"
  printf '  "metrics": "%s",\n' "$EVAL_METRICS_PATH"
  printf '  "command": "%s",\n' "$EVAL_COMMAND_PATH"
  printf '  "auc": "%s",\n' "$TEST_AUC"
  printf '  "fpr_at_95": "%s",\n' "$TEST_FPR95"
  printf '  "average_precision": "%s"\n' "$TEST_AP"
  printf '}\n'
} > "$EVAL_MANIFEST_PATH"

log "=== TRAIN AND EVAL COMPLETE ==="
log "checkpoint_epoch=$checkpoint_epoch"
log "validation_auc=$VAL_AUC"
log "test_auc=$TEST_AUC"
log "manifest=$MANIFEST_PATH"
elog "=== EVAL COMPLETE ==="
elog "AUC official=$TEST_AUC"
elog "FPR@95 official=$TEST_FPR95"
elog "Average Precision official=$TEST_AP"
elog "manifest=$EVAL_MANIFEST_PATH"
