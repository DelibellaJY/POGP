#!/usr/bin/env bash
# Standard SFT training (no POGP, no anchor, no replay).
# Usage: bash scripts/train/run_sft.sh <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS]

set -euo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export REPO_ROOT PYTHON_BIN

# shellcheck source=_common.sh
source "$THIS_DIR/_common.sh"

BACKBONE=${1:?"Usage: $0 <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS]"}
TRAIT=${2:?"Usage: $0 <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS]"}
LEVEL=${3:?"Usage: $0 <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS]"}
NUM_GPUS=${4:-1}

METHOD="sft"
validate_args "$TRAIT" "$LEVEL"

RUN_ID=$(resolve_run_id "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
OUT_DIR=$(resolve_output_dir "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
mkdir_p_output "$OUT_DIR"

resolve_config "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL"
CONFIG_PATH="configs/${BACKBONE}/${METHOD}/${TRAIT}_${LEVEL}.yaml"
preflight_method "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL"

CMDLINE_QUOTED=$(printf "%q " "$0" "$@")
write_manifest_pre "$OUT_DIR" "$RUN_ID" "$CMDLINE_QUOTED" "$CFG_JSON"

summarize_run "$RUN_ID" "$CONFIG_PATH" "$NUM_GPUS"

if [ "$NUM_GPUS" -gt 1 ]; then
  LAUNCHER=("torchrun" "--nproc_per_node=${NUM_GPUS}" "--master_port=29500")
  LF_BIN=("llamafactory-cli" "train")
  CMD=("${LAUNCHER[@]}" "src/train.py")
else
  CMD=("llamafactory-cli" "train")
fi

LOG_PATH="$OUT_DIR/train.log"
START_TS=$(date +%s)
set +e
tee_log "$LOG_PATH" "$RUN_ID" \
  "${CMD[@]}" $CFG_FLAGS
EXIT_CODE=$?
set -e
END_TS=$(date +%s)
WALL=$((END_TS - START_TS))

write_manifest_post "$OUT_DIR" "$WALL" "$EXIT_CODE" "$LOG_PATH"
log_info "Run ${RUN_ID} finished in ${WALL}s with exit=${EXIT_CODE}"
exit "$EXIT_CODE"
