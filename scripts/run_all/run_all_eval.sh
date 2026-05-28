#!/usr/bin/env bash
# Aggregate-only entry: skips train/inference and just rebuilds metrics + tables.
# Useful after manual edits to {personality,capability}/summary.json.
# Usage: bash scripts/run_all/run_all_eval.sh <BACKBONE>

set -euo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKBONE=${1:?"Usage: $0 <BACKBONE>"}

"$PYTHON_BIN" eval/aggregate/compute_metrics.py --backbone "$BACKBONE"
"$PYTHON_BIN" eval/aggregate/build_table.py --backbone "$BACKBONE"
