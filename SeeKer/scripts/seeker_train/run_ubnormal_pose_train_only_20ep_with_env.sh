#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH+:$PYTHONPATH}"

exec bash "$REPO_ROOT/scripts/seeker_train/run_ubnormal_pose_train_only_20ep.sh"
