#!/usr/bin/env bash
# Run only the training segment for each cell.
# Usage: same as run_all_pipeline.sh.

set -uo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
ALL_METHODS="sft dpo replay_sft anchor pogp_sft pogp_dpo"
ALL_TRAITS="openness conscientiousness extraversion agreeableness neuroticism"
ALL_LEVELS="high low"

BACKBONE=${1:?"Usage: $0 <BACKBONE> <METHOD_or_all> [--methods ...] [--traits ...] [--levels ...] [--num_gpus N]"}
METHOD_ARG=${2:?"Usage: $0 <BACKBONE> <METHOD_or_all> [opts]"}
shift 2 || true

NUM_GPUS=1
TRAITS_FILTER=""
LEVELS_FILTER=""
METHODS_FILTER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --methods)  METHODS_FILTER="${2//,/ }"; shift 2 ;;
    --traits)   TRAITS_FILTER="${2//,/ }";  shift 2 ;;
    --levels)   LEVELS_FILTER="${2//,/ }";  shift 2 ;;
    --num_gpus) NUM_GPUS="$2";              shift 2 ;;
    --smoke)    export POGP_SMOKE=1;        shift ;;
    *) shift ;;
  esac
done

if [ -n "$METHODS_FILTER" ]; then
  METHODS="$METHODS_FILTER"
elif [ "$METHOD_ARG" = "all" ]; then
  METHODS="$ALL_METHODS"
else
  METHODS="$METHOD_ARG"
fi
TRAITS=${TRAITS_FILTER:-$ALL_TRAITS}
LEVELS=${LEVELS_FILTER:-$ALL_LEVELS}

for method in $METHODS; do
  for trait in $TRAITS; do
    for level in $LEVELS; do
      ( bash "scripts/train/run_${method}.sh" "$BACKBONE" "$trait" "$level" "$NUM_GPUS" ) \
        || echo "[FAIL] train ${BACKBONE}__${method}__${trait}__${level}"
    done
  done
done
