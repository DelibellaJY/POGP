#!/usr/bin/env bash
# Run only inference + eval for each cell.
# Usage: bash scripts/run_all/run_all_inference.sh <BACKBONE> <METHOD_or_all> [filters]

set -uo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

ALL_METHODS="base prompt_inst prompt_demo p2 vector_injection sft dpo replay_sft anchor pogp_sft pogp_dpo"
ALL_TRAITS="openness conscientiousness extraversion agreeableness neuroticism"
ALL_LEVELS="high low"

BACKBONE=${1:?"Usage: $0 <BACKBONE> <METHOD_or_all> [--methods ...] [--traits ...] [--levels ...]"}
METHOD_ARG=${2:?"Usage: $0 <BACKBONE> <METHOD_or_all> [opts]"}
shift 2 || true

TRAITS_FILTER=""; LEVELS_FILTER=""; METHODS_FILTER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --methods)  METHODS_FILTER="${2//,/ }"; shift 2 ;;
    --traits)   TRAITS_FILTER="${2//,/ }";  shift 2 ;;
    --levels)   LEVELS_FILTER="${2//,/ }";  shift 2 ;;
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
  if [ "$method" = "base" ]; then
    ( bash scripts/inference/run_inference.sh "$BACKBONE" base default default --eval all ) \
      || echo "[FAIL] inference ${BACKBONE}__base__default"
    continue
  fi
  for trait in $TRAITS; do
    for level in $LEVELS; do
      ( bash scripts/inference/run_inference.sh "$BACKBONE" "$method" "$trait" "$level" --eval all ) \
        || echo "[FAIL] inference ${BACKBONE}__${method}__${trait}__${level}"
    done
  done
done
