#!/usr/bin/env bash
set -u
set -o pipefail

# Batch runner for STAMP preprocessing/slide-encoding configs under .pending_preprocessing_configs.
# This runner deliberately does not check for .h5 outputs.
# It simply launches configs in dependency order and logs success/failure.
#
# Correct STAMP CLI mapping:
#   preprocessing    -> preprocess
#   slide_encoding   -> encode_slides
#   patient_encoding -> encode_patients
#
# Optional env vars:
#   DRY_RUN=1
#   TIMEOUT=12h
#   STAMP_BIN=stamp
#   STOP_ON_FAIL=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-$SCRIPT_DIR}"

LOG="$SCRIPT_DIR/pending_preprocessing_run.log"
SUMMARY="$SCRIPT_DIR/pending_preprocessing_summary.tsv"

DRY_RUN="${DRY_RUN:-0}"
TIMEOUT="${TIMEOUT:-}"
STAMP_BIN="${STAMP_BIN:-stamp}"
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"

: > "$LOG"
echo -e "time\tstage\tstamp_command\tstatus\trc\tconfig\tnote" > "$SUMMARY"

ts() { date '+%F %T'; }

note () {
  echo "[$(ts)] $*" | tee -a "$LOG"
}

log_line () {
  echo -e "$(ts)\t$1\t$2\t$3\t$4\t$5\t$6" >> "$SUMMARY"
}

have_cmd () {
  command -v "$1" >/dev/null 2>&1
}

stage_for_cfg () {
  local cfg="$1"

  if grep -qE '^preprocessing:' "$cfg"; then
    echo "preprocessing"
    return 0
  fi

  if grep -qE '^slide_encoding:' "$cfg"; then
    echo "slide_encoding"
    return 0
  fi

  if grep -qE '^patient_encoding:' "$cfg"; then
    echo "patient_encoding"
    return 0
  fi

  echo ""
}

stamp_command_for_stage () {
  local stage="$1"

  case "$stage" in
    preprocessing)
      echo "preprocess"
      ;;
    slide_encoding)
      echo "encode_slides"
      ;;
    patient_encoding)
      echo "encode_patients"
      ;;
    *)
      echo "$stage"
      ;;
  esac
}

run_stage () {
  local cfg="$1"
  local stage="$2"
  local stamp_cmd

  stamp_cmd="$(stamp_command_for_stage "$stage")"

  note "===== START $stage using '$stamp_cmd' :: $cfg ====="

  if [ "$DRY_RUN" -eq 1 ]; then
    note "(DRY_RUN) $STAMP_BIN --config \"$cfg\" $stamp_cmd"
    log_line "$stage" "$stamp_cmd" "DRY_RUN" 0 "$cfg" "-"
    echo | tee -a "$LOG"
    return 0
  fi

  local rc=0

  if [ -n "$TIMEOUT" ] && have_cmd timeout; then
    timeout "$TIMEOUT" "$STAMP_BIN" --config "$cfg" "$stamp_cmd" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
  else
    "$STAMP_BIN" --config "$cfg" "$stamp_cmd" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
  fi

  if [ "$rc" -eq 0 ]; then
    note "===== SUCCESS $stage using '$stamp_cmd' :: $cfg ====="
    log_line "$stage" "$stamp_cmd" "SUCCESS" "$rc" "$cfg" "-"
  else
    note "===== FAILED  $stage using '$stamp_cmd' :: $cfg (rc=$rc) ====="
    log_line "$stage" "$stamp_cmd" "FAILED" "$rc" "$cfg" "-"

    if [ "$STOP_ON_FAIL" -eq 1 ]; then
      note "STOP_ON_FAIL=1, exiting."
      exit "$rc"
    fi
  fi

  echo | tee -a "$LOG"
  return "$rc"
}

if [ ! -d "$ROOT" ]; then
  echo "ROOT does not exist: $ROOT" >&2
  exit 2
fi

if [ "$DRY_RUN" -ne 1 ] && ! have_cmd "$STAMP_BIN"; then
  echo "Cannot find STAMP executable: $STAMP_BIN" >&2
  exit 2
fi

note "Scanning pending preprocessing configs under: $ROOT"

mapfile -t ALL_CFGS < <(
  find "$ROOT" \
    -type d \( -name .git -o -name __pycache__ \) -prune -false \
    -o -type f -name config.yaml -print \
  | sort
)

PREPROCESSING_CFGS=()
SLIDE_ENCODING_CFGS=()
PATIENT_ENCODING_CFGS=()
UNKNOWN_CFGS=()

for cfg in "${ALL_CFGS[@]}"; do
  stage="$(stage_for_cfg "$cfg")"

  case "$stage" in
    preprocessing)
      PREPROCESSING_CFGS+=("$cfg")
      ;;
    slide_encoding)
      SLIDE_ENCODING_CFGS+=("$cfg")
      ;;
    patient_encoding)
      PATIENT_ENCODING_CFGS+=("$cfg")
      ;;
    *)
      UNKNOWN_CFGS+=("$cfg")
      ;;
  esac
done

note "Found ${#ALL_CFGS[@]} configs"
note "  preprocessing:    ${#PREPROCESSING_CFGS[@]} -> stamp preprocess"
note "  slide_encoding:   ${#SLIDE_ENCODING_CFGS[@]} -> stamp encode_slides"
note "  patient_encoding: ${#PATIENT_ENCODING_CFGS[@]} -> stamp encode_patients"
note "  unknown:          ${#UNKNOWN_CFGS[@]}"
echo | tee -a "$LOG"

for cfg in "${UNKNOWN_CFGS[@]}"; do
  note "SKIP unknown config type: $cfg"
  log_line "unknown" "unknown" "SKIP_UNKNOWN" 0 "$cfg" "no known top-level stage"
done

for cfg in "${PREPROCESSING_CFGS[@]}"; do
  run_stage "$cfg" "preprocessing"
done

for cfg in "${SLIDE_ENCODING_CFGS[@]}"; do
  run_stage "$cfg" "slide_encoding"
done

for cfg in "${PATIENT_ENCODING_CFGS[@]}"; do
  run_stage "$cfg" "patient_encoding"
done

note "All done."
note "Logs:"
note "  $LOG"
note "  $SUMMARY"
