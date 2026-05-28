#!/usr/bin/env bash
# Shared helpers for scripts/train/run_*.sh.
# Source me, do not exec me:
#   source "$(dirname "$0")/_common.sh"
#
# Provides:
#   validate_args, resolve_run_id, resolve_output_dir, mkdir_p_output,
#   write_manifest_pre, write_manifest_post, tee_log, preflight_method,
#   summarize_run.

set -uo pipefail

VALID_TRAITS="openness conscientiousness extraversion agreeableness neuroticism"
VALID_LEVELS="high low"

# Must be set by the caller (e.g. run_sft.sh) before sourcing.
: "${PYTHON_BIN:=python3}"
: "${REPO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)}"
: "${OUTPUT_ROOT:=output}"

# ------------------------------------------------------------ logging helpers
log_info()  { printf "[INFO] %s\n"  "$*"; }
log_warn()  { printf "[WARN] %s\n"  "$*" >&2; }
log_error() { printf "[ERROR] %s\n" "$*" >&2; }

# ------------------------------------------------------------ argument parser
validate_args() {
  local trait="$1" level="$2"
  if ! [[ " $VALID_TRAITS " == *" $trait "* ]]; then
    log_error "Unknown trait '$trait'. Allowed: $VALID_TRAITS"
    exit 2
  fi
  if ! [[ " $VALID_LEVELS " == *" $level "* ]]; then
    log_error "Unknown level '$level'. Allowed: $VALID_LEVELS"
    exit 2
  fi
}

# ------------------------------------------------------------ id / dir resolvers
resolve_run_id() {
  local backbone="$1" method="$2" trait="$3" level="$4"
  if [[ "$method" == "base" ]]; then
    echo "${backbone}__base__default"
  else
    echo "${backbone}__${method}__${trait}__${level}"
  fi
}

resolve_output_dir() {
  local backbone="$1" method="$2" trait="$3" level="$4"
  if [[ "$method" == "base" ]]; then
    echo "${OUTPUT_ROOT}/${backbone}/base/default"
  else
    echo "${OUTPUT_ROOT}/${backbone}/${method}/${trait}_${level}"
  fi
}

mkdir_p_output() {
  local d="$1"
  mkdir -p "$d"
  mkdir -p "$d/predictions" "$d/personality" "$d/capability"
}

# ------------------------------------------------------------ config emit helper
# Resolves the YAML cascade into either flags (for llamafactory-cli train) or
# the full JSON dict.  Sets globals: CFG_FLAGS, CFG_JSON.
resolve_config() {
  local backbone="$1" method="$2" trait="$3" level="$4"
  CFG_FLAGS=$( "$PYTHON_BIN" -m tools.config.loader \
                  --backbone "$backbone" --method "$method" \
                  --trait "$trait" --level "$level" --emit flags )
  local rc=$?
  if [ $rc -ne 0 ]; then
    log_error "Failed to resolve config for ($backbone,$method,$trait,$level)."
    exit $rc
  fi
  CFG_JSON=$( "$PYTHON_BIN" -m tools.config.loader \
                 --backbone "$backbone" --method "$method" \
                 --trait "$trait" --level "$level" --emit json )
  rc=$?
  if [ $rc -ne 0 ]; then
    log_error "Failed to emit config JSON."
    exit $rc
  fi
}

# ------------------------------------------------------------ manifest helpers
write_manifest_pre() {
  local run_dir="$1" run_id="$2" cmdline="$3" config_json="$4"
  "$PYTHON_BIN" -m tools.manifest pre \
    --run_dir "$run_dir" \
    --run_id "$run_id" \
    --cmdline "$cmdline" \
    --config_json "$config_json"
}

write_manifest_post() {
  local run_dir="$1" wall="$2" exit_code="$3" log_path="$4"
  "$PYTHON_BIN" -m tools.manifest post \
    --run_dir "$run_dir" \
    --wall_time_s "$wall" \
    --exit_code "$exit_code" \
    --log_path "$log_path"
}

# ------------------------------------------------------------ logging tee
# Writes stdout/stderr of the given command to BOTH terminal and a log file
# whose first line is "Run ID: ... | started_at: ...".
tee_log() {
  local log_path="$1" run_id="$2"
  shift 2
  {
    printf "Run ID: %s | started_at: %s\n" \
           "$run_id" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    "$@"
  } 2>&1 | tee "$log_path"
  # Get the actual command exit code (not tee's).
  return "${PIPESTATUS[0]}"
}

# ------------------------------------------------------------ method preflight
preflight_method() {
  local backbone="$1" method="$2" trait="$3" level="$4"

  case "$method" in
    pogp_dpo)
      local sft_ckpt="${OUTPUT_ROOT}/${backbone}/pogp_sft/${trait}_${level}"
      if [ ! -d "$sft_ckpt" ]; then
        log_error "POGP-DPO requires SFT checkpoint at: $sft_ckpt"
        log_error "Run pogp_sft for (${backbone}, ${trait}, ${level}) first."
        exit 5
      fi
      ;;
    dpo)
      # Optional: only enforced if YAML pinned an adapter_name_or_path.
      local adapter
      adapter=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
        "import json,sys; d=json.load(sys.stdin); print((d.get('llamafactory') or {}).get('adapter_name_or_path',''))" )
      if [ -n "$adapter" ] && [ ! -d "$adapter" ]; then
        log_error "DPO adapter_name_or_path does not exist: $adapter"
        exit 5
      fi
      ;;
  esac
}

# ------------------------------------------------------------ summary printer
summarize_run() {
  local run_id="$1" config_path="$2" num_gpus="$3"
  local per_dev grad_accum eff_batch
  per_dev=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
    "import json,sys; d=json.load(sys.stdin)['llamafactory']; print(d.get('per_device_train_batch_size',1))" )
  grad_accum=$( echo "$CFG_JSON" | "$PYTHON_BIN" -c \
    "import json,sys; d=json.load(sys.stdin)['llamafactory']; print(d.get('gradient_accumulation_steps',1))" )
  eff_batch=$(( per_dev * grad_accum * num_gpus ))
  printf "============================================================\n"
  printf "Run ID:        %s\n" "$run_id"
  printf "Config path:   %s\n" "$config_path"
  printf "Num GPUs:      %s\n" "$num_gpus"
  printf "Per-device BS: %s\n" "$per_dev"
  printf "Grad accum:    %s\n" "$grad_accum"
  printf "Effective BS:  %s\n" "$eff_batch"
  printf "============================================================\n"
}
