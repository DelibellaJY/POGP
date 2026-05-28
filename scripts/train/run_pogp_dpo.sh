#!/usr/bin/env bash
# POGP-DPO: DPO with orthogonal gradient projection.
# Loads the SFT checkpoint at output/{backbone}/pogp_sft/{trait}_{level}/.
# Usage: bash scripts/train/run_pogp_dpo.sh <BACKBONE> <TRAIT> <LEVEL> [NUM_GPUS]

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

METHOD="pogp_dpo"
validate_args "$TRAIT" "$LEVEL"

RUN_ID=$(resolve_run_id "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
OUT_DIR=$(resolve_output_dir "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
mkdir_p_output "$OUT_DIR"

resolve_config "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL"
CONFIG_PATH="configs/${BACKBONE}/${METHOD}/${TRAIT}_${LEVEL}.yaml"
preflight_method "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL"

POGP_DATASET=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
  "import json,sys; d=json.load(sys.stdin)['pogp']; print(d.get('base_dataset','capability_ref_dpo'))" )
POGP_NUM_SAMPLES=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
  "import json,sys; d=json.load(sys.stdin)['pogp']; print(d.get('base_num_samples',1200))" )
POGP_NUM_STEPS=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
  "import json,sys; d=json.load(sys.stdin)['pogp']; print(d.get('base_num_steps',20))" )
POGP_METHOD_NAME=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
  "import json,sys; d=json.load(sys.stdin)['pogp']; print(d.get('base_method','orthogonal_projection'))" )
POGP_THRESHOLD=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
  "import json,sys; d=json.load(sys.stdin)['pogp']; print(d.get('base_threshold',0))" )
POGP_SCALE=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
  "import json,sys; d=json.load(sys.stdin)['pogp']; print(d.get('base_scale',1.0))" )

CMDLINE_QUOTED=$(printf "%q " "$0" "$@")
write_manifest_pre "$OUT_DIR" "$RUN_ID" "$CMDLINE_QUOTED" "$CFG_JSON"
summarize_run "$RUN_ID" "$CONFIG_PATH" "$NUM_GPUS"

if [ "$NUM_GPUS" -gt 1 ]; then
  CMD=("torchrun" "--nproc_per_node=${NUM_GPUS}" "--master_port=29505" "src/train.py")
else
  CMD=("llamafactory-cli" "train")
fi

LOG_PATH="$OUT_DIR/train.log"
START_TS=$(date +%s)
set +e
tee_log "$LOG_PATH" "$RUN_ID" "${CMD[@]}" $CFG_FLAGS \
  --base_dataset "$POGP_DATASET" \
  --base_num_samples "$POGP_NUM_SAMPLES" \
  --base_num_steps "$POGP_NUM_STEPS" \
  --base_method "$POGP_METHOD_NAME" \
  --base_threshold "$POGP_THRESHOLD" \
  --base_scale "$POGP_SCALE"
EXIT_CODE=$?
set -e
END_TS=$(date +%s)
WALL=$((END_TS - START_TS))

write_manifest_post "$OUT_DIR" "$WALL" "$EXIT_CODE" "$LOG_PATH"
log_info "Run ${RUN_ID} finished in ${WALL}s with exit=${EXIT_CODE}"
exit "$EXIT_CODE"
