#!/usr/bin/env bash
# Run ReID tracking with a versioned YAML config.
# Usage:
#   ./scripts/reid_tracking/run_tracking.sh test
#   ./scripts/reid_tracking/run_tracking.sh test configs/reid_tracking/v1_osnet_x1_0_market1501.yaml
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${2:-configs/reid_tracking/v2_osnet_ain_x1_0_multi_source.yaml}"
SPLIT="${1:?Usage: run_tracking.sh <train|test> [config.yaml]}"

PYTHON="${REPO_ROOT}/.venv/Scripts/python.exe"
if [[ ! -f "$PYTHON" ]]; then
  PYTHON="${REPO_ROOT}/.venv/bin/python"
fi

echo "=== ReID tracking run ==="
echo "Config: $CONFIG"
echo "Split : $SPLIT"

"$PYTHON" scripts/reid_tracking/download_checkpoint.py --config "$CONFIG"
"$PYTHON" scripts/run_reid_tracking.py --config "$CONFIG" --split "$SPLIT" "${@:3}"
