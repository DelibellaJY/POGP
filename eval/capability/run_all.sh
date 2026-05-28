#!/usr/bin/env bash
# Run all 6 capability benchmarks for a given run_id, then summarize.
# Usage: bash eval/capability/run_all.sh <RUN_ID> [--max_samples N]

set -uo pipefail

RUN_ID=${1:?"Usage: $0 <RUN_ID> [--max_samples N]"}
shift || true

PYTHON_BIN="${PYTHON_BIN:-python3}"
THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

EXTRA_ARGS=("$@")
BENCHMARKS=(mmlu csqa gsm8k svamp truthfulqa socialiqa)
EXIT=0
for bench in "${BENCHMARKS[@]}"; do
  echo "[INFO] Running ${bench} for ${RUN_ID} ..."
  if ! "$PYTHON_BIN" "eval/capability/${bench}.py" --run_id "$RUN_ID" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; then
    echo "[FAIL] ${bench} for ${RUN_ID}" >&2
    EXIT=1
  fi
done

"$PYTHON_BIN" -m eval.capability._summarize --run_id "$RUN_ID" || EXIT=1
exit "$EXIT"
