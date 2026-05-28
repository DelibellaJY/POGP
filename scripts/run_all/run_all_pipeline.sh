#!/usr/bin/env bash
# Full pipeline orchestrator for one backbone.
#
# Usage:
#   bash scripts/run_all/run_all_pipeline.sh <BACKBONE> <METHOD_or_all> \
#       [--methods sft,dpo,...] [--traits openness,...] [--levels high,low] \
#       [--num_gpus 8] [--skip_train] [--smoke]
#
# Single-cell failures are isolated (sub-shell) and logged to
# output/_batch_logs/{timestamp}.log; subsequent cells continue running.

set -uo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
ALL_METHODS="base prompt_inst prompt_demo p2 vector_injection sft dpo replay_sft anchor pogp_sft pogp_dpo"
ALL_TRAITS="openness conscientiousness extraversion agreeableness neuroticism"
ALL_LEVELS="high low"

BACKBONE=${1:?"Usage: $0 <BACKBONE> <METHOD_or_all> [opts]"}
METHOD_ARG=${2:?"Usage: $0 <BACKBONE> <METHOD_or_all> [opts]"}
shift 2 || true

NUM_GPUS=1
SKIP_TRAIN=0
TRAITS_FILTER=""
LEVELS_FILTER=""
METHODS_FILTER=""

while [ $# -gt 0 ]; do
  case "$1" in
    --methods)   METHODS_FILTER="${2//,/ }"; shift 2 ;;
    --traits)    TRAITS_FILTER="${2//,/ }";  shift 2 ;;
    --levels)    LEVELS_FILTER="${2//,/ }";  shift 2 ;;
    --num_gpus)  NUM_GPUS="$2";              shift 2 ;;
    --skip_train) SKIP_TRAIN=1;              shift ;;
    --smoke)     export POGP_SMOKE=1;        shift ;;
    *) shift ;;
  esac
done

if [ "${POGP_SMOKE:-0}" = "1" ]; then
  echo "[INFO] POGP_SMOKE=1 — running in smoke mode."
fi

# Resolve method list.
if [ -n "$METHODS_FILTER" ]; then
  METHODS="$METHODS_FILTER"
elif [ "$METHOD_ARG" = "all" ]; then
  METHODS="$ALL_METHODS"
else
  METHODS="$METHOD_ARG"
fi

TRAITS=${TRAITS_FILTER:-$ALL_TRAITS}
LEVELS=${LEVELS_FILTER:-$ALL_LEVELS}

# Preflight diagnostics.
if ! "$PYTHON_BIN" tools/diagnostics/check_pipeline.py --backbone "$BACKBONE"; then
  echo "[ERROR] check_pipeline failed; aborting." >&2
  exit 1
fi

mkdir -p output/_batch_logs
TS=$(date -u +%Y%m%dT%H%M%SZ)
BATCH_LOG="output/_batch_logs/${TS}.log"
echo "Batch start ${TS} backbone=${BACKBONE} methods='${METHODS}' " \
     "traits='${TRAITS}' levels='${LEVELS}' num_gpus=${NUM_GPUS}" | tee "$BATCH_LOG"

run_one() {
  local backbone="$1" method="$2" trait="$3" level="$4"
  local rid
  if [ "$method" = "base" ]; then
    rid="${backbone}__base__default"
  else
    rid="${backbone}__${method}__${trait}__${level}"
  fi
  local started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  if [ "$SKIP_TRAIN" -eq 1 ]; then
    (
      bash scripts/inference/run_inference.sh "$backbone" "$method" "$trait" "$level" --eval all
    )
  else
    (
      bash scripts/run_all/_unit.sh "$backbone" "$method" "$trait" "$level" "$NUM_GPUS"
    )
  fi
  local rc=$?
  local ended=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  if [ "$rc" -eq 0 ]; then
    echo "[OK]   ${rid} started=${started} ended=${ended}" | tee -a "$BATCH_LOG"
  else
    echo "[FAIL] ${rid} started=${started} ended=${ended} exit=${rc}" \
        | tee -a "$BATCH_LOG"
  fi
}

for method in $METHODS; do
  if [ "$method" = "base" ]; then
    run_one "$BACKBONE" base default default
    continue
  fi
  for trait in $TRAITS; do
    for level in $LEVELS; do
      run_one "$BACKBONE" "$method" "$trait" "$level"
    done
  done
done

# Aggregate at the end.
"$PYTHON_BIN" eval/aggregate/compute_metrics.py --backbone "$BACKBONE" \
  | tee -a "$BATCH_LOG"
"$PYTHON_BIN" eval/aggregate/build_table.py --backbone "$BACKBONE" \
  | tee -a "$BATCH_LOG"

echo "Batch end $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$BATCH_LOG"
