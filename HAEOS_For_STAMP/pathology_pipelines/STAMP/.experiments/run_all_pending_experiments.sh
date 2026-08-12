#!/usr/bin/env bash
set -u
set -o pipefail  # catch errors in pipes; DO NOT set -e (we continue on failures)

# =========================
# Batch runner for STAMP experiments under .experiments/
# Completeness detection is based on *actual produced files*:
#   Crossval complete iff for all splits: cross_val_output/split-i/patient-preds.csv exists
#   Statistics complete iff cross_val_output/statistics/*-stats_aggregated.csv exists
#
# Expected number of splits is parsed from run_id folder basename:
#   ..._cv5_...  -> 5
#   ...cv5...    -> 5
# Fallback to YAML n_splits only if path parsing fails.
#
# Optional env vars:
#   DRY_RUN=1            -> don't run stamp, just print/log what would happen
#   TIMEOUT=12h          -> wrap stamp calls with timeout (if available)
#   STAMP_BIN=stamp      -> override stamp executable path/name
#   STRICT_STATS=1       -> require both *-stats_aggregated.csv AND *-stats_individual.csv
# =========================

# Default ROOT = directory containing this script (so placing it in STAMP/.experiments "just works")
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-$SCRIPT_DIR}"

# Always log into .experiments (SCRIPT_DIR), not wherever ROOT points
LOG="$SCRIPT_DIR/batch_run.log"
SUMMARY="$SCRIPT_DIR/batch_summary.tsv"

DRY_RUN="${DRY_RUN:-0}"
TIMEOUT="${TIMEOUT:-}"          # e.g. 12h, 3600, 90m
STAMP_BIN="${STAMP_BIN:-stamp}"
STRICT_STATS="${STRICT_STATS:-0}"

: > "$LOG"
echo -e "time\tstage\tstatus\trc\tconfig\tnote" > "$SUMMARY"

ts() { date '+%F %T'; }

log_line () {
  # stage status rc cfg note
  echo -e "$(ts)\t$1\t$2\t$3\t$4\t$5" >> "$SUMMARY"
}

note () {
  # to terminal + log
  echo "[$(ts)] $*" | tee -a "$LOG"
}

have_cmd () { command -v "$1" >/dev/null 2>&1; }

# Prefer parsing expected splits from run_id folder basename:
#   kfold_cv5_... -> 5
#   ...cv3...     -> 3 (fallback)
# If not found, fallback to searching YAML for n_splits.
get_expected_splits () {
  local run_dir="$1"
  local cfg="$run_dir/config.yaml"
  local base expected

  base="$(basename "$run_dir")"

  # Strict-ish pattern: underscore-delimited cvN (handles kfold_cv5_...)
  expected="$(printf "%s" "$base" | sed -nE 's/.*(^|_)cv([0-9]+)($|_).*/\2/p' | head -n1)"
  if [ -n "$expected" ]; then
    echo "$expected"
    return 0
  fi

  # Fallback: any "cvN" anywhere (handles odd naming)
  expected="$(printf "%s" "$base" | sed -nE 's/.*cv([0-9]+).*/\1/p' | head -n1)"
  if [ -n "$expected" ]; then
    echo "$expected"
    return 0
  fi

  # Last resort: YAML (more permissive than a strict top-level grep)
  if [ -f "$cfg" ]; then
    expected="$(grep -E 'n_splits:[[:space:]]*[0-9]+' "$cfg" 2>/dev/null | head -n1 | sed -nE 's/.*n_splits:[[:space:]]*([0-9]+).*/\1/p')"
    [ -n "$expected" ] && echo "$expected" && return 0
  fi

  echo ""
  return 0
}

# One split is DONE iff patient-preds.csv exists (your ground truth)
split_done () {
  local split_dir="$1"
  [ -f "$split_dir/patient-preds.csv" ]
}

# Print reason if incomplete, empty if complete
crossval_incomplete_reason () {
  local run_dir="$1"
  local cfg="$run_dir/config.yaml"

  [ -f "$cfg" ] || { echo "missing config.yaml"; return 0; }

  local expected
  expected="$(get_expected_splits "$run_dir")"
  [ -n "$expected" ] || { echo "cannot_determine_expected_splits (no cvN in run_id, no n_splits in yaml)"; return 0; }

  local cv_dir="$run_dir/cross_val_output"
  [ -d "$cv_dir" ] || { echo "missing cross_val_output/"; return 0; }

  # Splits are ordered dirs: split-0 ... split-(N-1)
  local i=0
  while [ "$i" -lt "$expected" ]; do
    local d="$cv_dir/split-$i"
    [ -d "$d" ] || { echo "missing split-$i dir"; return 0; }
    if ! split_done "$d"; then
      echo "split-$i missing patient-preds.csv"
      return 0
    fi
    i=$((i+1))
  done

  echo ""
  return 0
}

is_crossval_complete () {
  local run_dir="$1"
  local reason
  reason="$(crossval_incomplete_reason "$run_dir")"
  [ -z "$reason" ]
}

# Stats are complete if aggregated stats exist in:
#   cross_val_output/statistics/<TARGET>_categorical-stats_aggregated.csv
#   cross_val_output/statistics/<TARGET>_regression-stats_aggregated.csv
# We don't assume target name; just search for "*-stats_aggregated.csv".
# If STRICT_STATS=1, also require "*-stats_individual.csv".
is_stats_done () {
  local run_dir="$1"
  local stats_dir="$run_dir/cross_val_output/statistics"

  [ -d "$stats_dir" ] || return 1

  # aggregated required (NOTE: dash form "-stats_aggregated.csv")
  if ! find "$stats_dir" -maxdepth 1 -type f -name "*-stats_aggregated.csv" -print -quit | grep -q .; then
    return 1
  fi

  if [ "$STRICT_STATS" -eq 1 ]; then
    find "$stats_dir" -maxdepth 1 -type f -name "*-stats_individual.csv" -print -quit | grep -q .
    return $?
  fi

  return 0
}

run_stage () {
  local cfg="$1"
  local stage="$2"

  note "===== START $stage :: $cfg ====="

  if [ "$DRY_RUN" -eq 1 ]; then
    note "(DRY_RUN) $STAMP_BIN --config \"$cfg\" $stage"
    log_line "$stage" "DRY_RUN" 0 "$cfg" "-"
    note "===== DRY_OK $stage :: $cfg ====="
    echo | tee -a "$LOG"
    return 0
  fi

  local rc=0

  if [ -n "$TIMEOUT" ] && have_cmd timeout; then
    timeout "$TIMEOUT" "$STAMP_BIN" --config "$cfg" "$stage" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
  else
    "$STAMP_BIN" --config "$cfg" "$stage" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
  fi

  if [ "$rc" -eq 0 ]; then
    note "===== SUCCESS $stage :: $cfg ====="
    log_line "$stage" "SUCCESS" "$rc" "$cfg" "-"
  else
    note "===== FAILED  $stage :: $cfg (rc=$rc) ====="
    log_line "$stage" "FAILED" "$rc" "$cfg" "-"
  fi

  echo | tee -a "$LOG"
  return "$rc"
}

# -------------------------
# Sanity checks
# -------------------------
if [ ! -d "$ROOT" ]; then
  echo "ROOT does not exist or is not a directory: $ROOT" >&2
  exit 2
fi

if [ "$DRY_RUN" -ne 1 ] && ! have_cmd "$STAMP_BIN"; then
  echo "Cannot find STAMP executable: $STAMP_BIN" >&2
  echo "Set STAMP_BIN=/path/to/stamp if needed." >&2
  exit 2
fi

note "Scanning for experiment config.yaml under: $ROOT"

# Only configs under .experiments
mapfile -t CFGS < <(
  find "$ROOT" \
    -type d \( \
      -name .git \
      -o -name __pycache__ \
      -o -name lightning_logs \
      -o -name .pending_preprocessing_configs \
      -o -name .preprocessing \
      -o -name .cache \
    \) -prune -false \
    -o -type f -name config.yaml -print \
  | grep -F "/.experiments/" \
  | sort
)

note "Found ${#CFGS[@]} configs"
echo | tee -a "$LOG"

for cfg in "${CFGS[@]}"; do
  run_dir="$(dirname "$cfg")"

  cv_complete=0
  st_done=0

  if is_crossval_complete "$run_dir"; then
    cv_complete=1
  fi

  if is_stats_done "$run_dir"; then
    st_done=1
  fi

  if [ "$cv_complete" -eq 1 ] && [ "$st_done" -eq 1 ]; then
    note "SKIP (crossval+statistics already done): $cfg"
    log_line "all" "SKIP_DONE" 0 "$cfg" "-"
    continue
  fi

  if [ "$cv_complete" -eq 0 ]; then
    reason="$(crossval_incomplete_reason "$run_dir")"
    note "RERUN (crossval incomplete -> overwrite): $cfg (${reason})"
    log_line "crossval" "RERUN_INCOMPLETE" 0 "$cfg" "${reason:-incomplete}"

    run_stage "$cfg" "crossval"
    rc_cv=$?

    if [ "$rc_cv" -ne 0 ] || ! is_crossval_complete "$run_dir"; then
      reason2="$(crossval_incomplete_reason "$run_dir")"
      note "SKIP statistics (crossval failed/incomplete): $cfg (${reason2})"
      log_line "statistics" "SKIP_DEPENDS" 0 "$cfg" "crossval_failed_or_incomplete:${reason2}"
      continue
    fi
  else
    note "SKIP crossval (complete): $cfg"
    log_line "crossval" "SKIP_COMPLETE" 0 "$cfg" "-"
  fi

  if is_stats_done "$run_dir"; then
    note "SKIP statistics (complete): $cfg"
    log_line "statistics" "SKIP_EXISTS" 0 "$cfg" "-"
  else
    run_stage "$cfg" "statistics"
  fi
done

note "All done."
note "Logs:"
note "  $LOG"
note "  $SUMMARY"