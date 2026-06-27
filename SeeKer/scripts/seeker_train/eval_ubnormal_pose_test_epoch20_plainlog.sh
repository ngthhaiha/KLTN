#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
VERSION="${VERSION:-v1_ubnormal_pose_train_only_20ep_test_eval_plainlog}"
RUNS_DIR="${RUNS_DIR:-runs/seeker_eval}"
CHECKPOINT="${CHECKPOINT:-exp_dir/UBnormal/v1_ubnormal_pose_train_only_20ep_20260625_033444/checkpoint_epoch_20.pth}"

next_run_id() {
  local n candidate
  n=1
  while :; do
    candidate="$(printf '%s_run%02d' "$VERSION" "$n")"
    if [ ! -e "$RUNS_DIR/$candidate" ]; then
      printf '%s\n' "$candidate"
      return 0
    fi
    n=$((n + 1))
  done
}

RUN_ID="${RUN_ID:-$(next_run_id)}"
RUN_DIR="$RUNS_DIR/$RUN_ID"
LOG_PATH="$RUN_DIR/eval.log"
PLAIN_LOG_PATH="$RUN_DIR/plain_log.txt"
COMMAND_PATH="$RUN_DIR/command.sh"
MANIFEST_PATH="$RUN_DIR/manifest.json"

mkdir -p "$RUN_DIR"

log() {
  printf '%s\n' "$*" | tee -a "$LOG_PATH"
}

require_file() {
  if [ ! -f "$1" ]; then
    log "ERROR missing file: $1"
    exit 1
  fi
}

require_dir() {
  if [ ! -d "$1" ]; then
    log "ERROR missing directory: $1"
    exit 1
  fi
}

require_file "$CHECKPOINT"
require_dir "data/UBnormal/pose/test"
require_dir "data/UBnormal/gt/test"

EVAL_CMD=(
  "$PYTHON_BIN" "seeker.py"
  "--dataset" "UBnormal"
  "--data_dir" "data"
  "--checkpoint" "$CHECKPOINT"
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
  printf 'CHECKPOINT=%q bash scripts/seeker_train/eval_ubnormal_pose_test_epoch20_plainlog.sh\n' "$CHECKPOINT"
  printf '\n# Direct eval command used by this run:\n'
  printf '%q ' "${EVAL_CMD[@]}"
  printf '\n'
} > "$COMMAND_PATH"

{
  printf 'Evaluate SeeKer trên test UBnormal pose data được trích từ STGNF_PoseFlow.\n'
  printf 'Checkpoint: %s\n' "$CHECKPOINT"
  printf 'Input test: data/UBnormal/pose/test\n'
  printf 'GT test: data/UBnormal/gt/test\n'
  printf 'Run folder: %s\n' "$RUN_DIR"
} > "$PLAIN_LOG_PATH"

while IFS= read -r line; do
  log "$line"
done < "$PLAIN_LOG_PATH"

log "=== SeeKer UBnormal test eval start ==="
log "repo=$REPO_ROOT"
log "run_dir=$RUN_DIR"
log "python=$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
log "checkpoint=$CHECKPOINT"
log "command=${EVAL_CMD[*]}"

set +e
"${EVAL_CMD[@]}" 2>&1 | tee -a "$LOG_PATH"
eval_exit=${PIPESTATUS[0]}
set -e

if [ "$eval_exit" -ne 0 ]; then
  log "FAILED eval exit=$eval_exit"
  exit "$eval_exit"
fi

AUC="$(grep -a 'AUC on test forward:' "$LOG_PATH" | tail -n 1 | awk '{print $5}')"
FPR95="$(grep -a 'FPR@95:' "$LOG_PATH" | tail -n 1 | awk '{print $2}')"
AVG_PRECISION="$(grep -a 'Average Precision:' "$LOG_PATH" | tail -n 1 | awk '{print $3}')"

{
  printf '{\n'
  printf '  "version": "%s",\n' "$VERSION"
  printf '  "run_id": "%s",\n' "$RUN_ID"
  printf '  "status": "complete",\n'
  printf '  "dataset": "UBnormal",\n'
  printf '  "split": "test",\n'
  printf '  "checkpoint": "%s",\n' "$CHECKPOINT"
  printf '  "run_dir": "%s",\n' "$RUN_DIR"
  printf '  "log": "%s",\n' "$LOG_PATH"
  printf '  "plain_log": "%s",\n' "$PLAIN_LOG_PATH"
  printf '  "command": "%s",\n' "$COMMAND_PATH"
  printf '  "auc": "%s",\n' "$AUC"
  printf '  "fpr_at_95": "%s",\n' "$FPR95"
  printf '  "average_precision": "%s"\n' "$AVG_PRECISION"
  printf '}\n'
} > "$MANIFEST_PATH"

{
  printf 'AUC test: %s\n' "$AUC"
  printf 'FPR@95: %s\n' "$FPR95"
  printf 'Average Precision: %s\n' "$AVG_PRECISION"
} >> "$PLAIN_LOG_PATH"

log "=== EVAL COMPLETE ==="
log "AUC test=$AUC"
log "FPR@95=$FPR95"
log "Average Precision=$AVG_PRECISION"
log "manifest=$MANIFEST_PATH"
