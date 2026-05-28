#!/usr/bin/env bash
# Replay-SFT: trains big5_chat_sft mixed with capability_ref_sft.
# Usage: bash scripts/train/run_replay_sft.sh <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS] [--replay_ratio R]

set -euo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export REPO_ROOT PYTHON_BIN

# shellcheck source=_common.sh
source "$THIS_DIR/_common.sh"

BACKBONE=${1:?"Usage: $0 <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS] [--replay_ratio R]"}
TRAIT=${2:?"Usage: $0 <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS] [--replay_ratio R]"}
LEVEL=${3:?"Usage: $0 <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS] [--replay_ratio R]"}
NUM_GPUS=${4:-1}
shift 4 || true

REPLAY_RATIO=0.5
while [ $# -gt 0 ]; do
  case "$1" in
    --replay_ratio) REPLAY_RATIO="$2"; shift 2 ;;
    *) shift ;;
  esac
done

METHOD="replay_sft"
validate_args "$TRAIT" "$LEVEL"

RUN_ID=$(resolve_run_id "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
OUT_DIR=$(resolve_output_dir "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
mkdir_p_output "$OUT_DIR"

resolve_config "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL"
CONFIG_PATH="configs/${BACKBONE}/${METHOD}/${TRAIT}_${LEVEL}.yaml"

# Compute the inverse to express interleave_probs as "$REPLAY_RATIO,$INV".
INV_RATIO=$( awk -v r="$REPLAY_RATIO" 'BEGIN { printf "%.6g", 1.0 - r }' )
EXTRA_FLAGS=( "--mix_strategy" "interleave_under" \
              "--interleave_probs" "${REPLAY_RATIO},${INV_RATIO}" )

CMDLINE_QUOTED=$(printf "%q " "$0" "$@")
write_manifest_pre "$OUT_DIR" "$RUN_ID" "$CMDLINE_QUOTED" "$CFG_JSON"
summarize_run "$RUN_ID" "$CONFIG_PATH" "$NUM_GPUS"

if [ "$NUM_GPUS" -gt 1 ]; then
  CMD=("torchrun" "--nproc_per_node=${NUM_GPUS}" "--master_port=29502" "src/train.py")
else
  CMD=("llamafactory-cli" "train")
fi

LOG_PATH="$OUT_DIR/train.log"
START_TS=$(date +%s)
set +e
tee_log "$LOG_PATH" "$RUN_ID" "${CMD[@]}" $CFG_FLAGS "${EXTRA_FLAGS[@]}"
EXIT_CODE=$?
set -e
END_TS=$(date +%s)
WALL=$((END_TS - START_TS))

write_manifest_post "$OUT_DIR" "$WALL" "$EXIT_CODE" "$LOG_PATH"
log_info "Run ${RUN_ID} finished in ${WALL}s with exit=${EXIT_CODE}"
exit "$EXIT_CODE"
