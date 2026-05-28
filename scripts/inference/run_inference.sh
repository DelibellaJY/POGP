#!/usr/bin/env bash
# Unified inference + evaluation entry point for all 11 methods.
#
# Usage:
#   bash scripts/inference/run_inference.sh <BACKBONE> <METHOD> <TRAIT> <LEVEL> --eval personality
#   bash scripts/inference/run_inference.sh <BACKBONE> <METHOD> <TRAIT> <LEVEL> --eval capability
#   bash scripts/inference/run_inference.sh <BACKBONE> <METHOD> <TRAIT> <LEVEL> --eval all
#
# For method=base, trait/level can be passed as "default default".

set -euo pipefail

THIS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export REPO_ROOT PYTHON_BIN

source "$REPO_ROOT/scripts/train/_common.sh"

BACKBONE=${1:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> --eval ..."}
METHOD=${2:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> --eval ..."}
TRAIT=${3:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> --eval ..."}
LEVEL=${4:?"Usage: $0 <BACKBONE> <METHOD> <TRAIT> <LEVEL> --eval ..."}
shift 4 || true

EVAL_KIND="all"
while [ $# -gt 0 ]; do
  case "$1" in
    --eval) EVAL_KIND="$2"; shift 2 ;;
    *) shift ;;
  esac
done

if [[ "$METHOD" != "base" ]]; then
  validate_args "$TRAIT" "$LEVEL"
fi

RUN_ID=$(resolve_run_id "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
OUT_DIR=$(resolve_output_dir "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
mkdir_p_output "$OUT_DIR"

# Resolve config; ensures manifest exists for downstream eval scripts.
resolve_config "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL"

if [ ! -f "$OUT_DIR/manifest.json" ]; then
  CMDLINE_QUOTED=$(printf "%q " "$0" "$BACKBONE" "$METHOD" "$TRAIT" "$LEVEL")
  write_manifest_pre "$OUT_DIR" "$RUN_ID" "$CMDLINE_QUOTED" "$CFG_JSON"
fi

log_info "Inference run: ${RUN_ID} (eval=${EVAL_KIND})"

case "$EVAL_KIND" in
  personality)
    "$PYTHON_BIN" eval/personality/bfi.py --run_id "$RUN_ID"
    "$PYTHON_BIN" eval/personality/ipip_neo.py --run_id "$RUN_ID"
    "$PYTHON_BIN" -m eval.personality._summary --run_id "$RUN_ID"
    ;;
  capability)
    bash eval/capability/run_all.sh "$RUN_ID"
    ;;
  all)
    "$PYTHON_BIN" eval/personality/bfi.py --run_id "$RUN_ID"
    "$PYTHON_BIN" eval/personality/ipip_neo.py --run_id "$RUN_ID"
    "$PYTHON_BIN" -m eval.personality._summary --run_id "$RUN_ID"
    bash eval/capability/run_all.sh "$RUN_ID"
    ;;
  *)
    log_error "Unknown --eval kind '$EVAL_KIND'. Allowed: personality, capability, all."
    exit 2
    ;;
esac

log_info "Inference run ${RUN_ID} complete."
