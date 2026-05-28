#!/usr/bin/env bash
# One experiment unit: train (if needed) → personality eval → capability eval.
# Usage: bash scripts/run_all/_unit.sh <BACKBONE> <METHOD> <TRAIT> <LEVEL> [NUM_GPUS]

set -euo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

BACKBONE=${1:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> [NUM_GPUS]"}
METHOD=${2:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> [NUM_GPUS]"}
TRAIT=${3:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> [NUM_GPUS]"}
LEVEL=${4:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> [NUM_GPUS]"}
NUM_GPUS=${5:-1}

NEEDS_TRAIN_RE='^(sft|dpo|replay_sft|anchor|pogp_sft|pogp_dpo)$'

if [[ "$METHOD" =~ $NEEDS_TRAIN_RE ]]; then
  if [ "${POGP_SMOKE:-0}" = "1" ]; then
    # In smoke mode there is no LLaMA-Factory or GPU. Skip training but
    # still create the run dir + manifest so downstream eval has context.
    OUT_DIR="output/${BACKBONE}/${METHOD}/${TRAIT}_${LEVEL}"
    mkdir -p "$OUT_DIR"
    echo "[INFO] POGP_SMOKE=1 — skipping training for ${METHOD}/${TRAIT}_${LEVEL}"
  else
    bash "scripts/train/run_${METHOD}.sh" "$BACKBONE" "$TRAIT" "$LEVEL" "$NUM_GPUS"
  fi
fi

bash scripts/inference/run_inference.sh "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL" --eval all
