#!/usr/bin/env bash
set -u
set -o pipefail  # catch errors in pipes; DO NOT set -e (we continue on failures)

# =========================
# Batch runner for STAMP heatmap configs under .experiments/
#
# Usage:
#   ./.experiments/run_all_pending_heatmap_configs.sh
#   ./.experiments/run_all_pending_heatmap_configs.sh selected_experiments.txt
#
# Modes:
#   1) No selection file:
#        scans under SCRIPT_DIR for every heatmaps_config.yaml
#   2) With selection file:
#        reads one experiment run_dir per line from SCRIPT_DIR/<selection file>
#        and only looks for heatmaps_config.yaml under those run dirs
#
# This script runs every discovered heatmaps_config.yaml.
# It does not try to parse YAML to decide whether heatmaps are already complete.
# STAMP itself is treated as the source of truth.
#
# Optional env vars:
#   DRY_RUN=1            -> don't run stamp, just print/log what would happen
#   TIMEOUT=12h          -> wrap stamp calls with timeout (if available)
#   STAMP_BIN=stamp      -> override stamp executable path/name
# =========================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR"
SELECTION_BASENAME="${1:-}"
SELECTION_FILE=""

if [ -n "$SELECTION_BASENAME" ]; then
  SELECTION_FILE="$SCRIPT_DIR/$SELECTION_BASENAME"
fi

LOG="$SCRIPT_DIR/batch_heatmaps.log"
SUMMARY="$SCRIPT_DIR/batch_heatmaps_summary.tsv"

DRY_RUN="${DRY_RUN:-0}"
TIMEOUT="${TIMEOUT:-}"
STAMP_BIN="${STAMP_BIN:-stamp}"

: > "$LOG"
echo -e "time\tstage\tstatus\trc\tconfig\tnote" > "$SUMMARY"

ts() { date '+%F %T'; }

log_line () {
  # stage status rc cfg note
  echo -e "$(ts)\t$1\t$2\t$3\t$4\t$5" >> "$SUMMARY"
}

note () {
  echo "[$(ts)] $*" | tee -a "$LOG"
}

have_cmd () { command -v "$1" >/dev/null 2>&1; }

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

collect_configs_from_selection_file () {
  local selection_file="$1"
  local run_dir

  [ -f "$selection_file" ] || {
    echo "Selection file not found: $selection_file" >&2
    return 1
  }

  while IFS= read -r run_dir || [ -n "$run_dir" ]; do
    # strip Windows CR if present
    run_dir="${run_dir%$'\r'}"

    # skip blank lines
    [[ -z "${run_dir//[[:space:]]/}" ]] && continue

    # skip comments
    [[ "$run_dir" =~ ^[[:space:]]*# ]] && continue

    if [ ! -d "$run_dir" ]; then
      note "WARN selection entry is not a directory: $run_dir" >&2
      continue
    fi

    find "$run_dir" \
      -type d \( -name .git -o -name __pycache__ -o -name lightning_logs \) -prune -false \
      -o -type f -name heatmaps_config.yaml -print
  done < "$selection_file"
}

# -------------------------
# Sanity checks
# -------------------------
if [ ! -d "$ROOT" ]; then
  echo "ROOT does not exist or is not a directory: $ROOT" >&2
  exit 2
fi

if [ -n "$SELECTION_FILE" ] && [ ! -f "$SELECTION_FILE" ]; then
  echo "Selection file does not exist in script directory: $SELECTION_FILE" >&2
  exit 2
fi

if [ "$DRY_RUN" -ne 1 ] && ! have_cmd "$STAMP_BIN"; then
  echo "Cannot find STAMP executable: $STAMP_BIN" >&2
  echo "Set STAMP_BIN=/path/to/stamp if needed." >&2
  exit 2
fi

if [ -n "$SELECTION_FILE" ]; then
  note "Using selection file: $SELECTION_FILE"

  mapfile -t CFGS < <(
    collect_configs_from_selection_file "$SELECTION_FILE" | sort -u
  )
else
  note "Scanning for heatmaps_config.yaml under: $ROOT"

  mapfile -t CFGS < <(
    find "$ROOT" \
      -type d \( -name .git -o -name __pycache__ -o -name lightning_logs \) -prune -false \
      -o -type f -name heatmaps_config.yaml -print \
    | grep -F "/.experiments/" \
    | sort
  )
fi

if [ "${#CFGS[@]}" -eq 0 ]; then
  note "No heatmap configs found."
  note "Logs:"
  note "  $LOG"
  note "  $SUMMARY"
  exit 0
fi

note "Found ${#CFGS[@]} heatmap configs"
echo | tee -a "$LOG"

for cfg in "${CFGS[@]}"; do
  if [ ! -f "$cfg" ]; then
    note "SKIP (missing config): $cfg"
    log_line "heatmaps" "SKIP_MISSING_CONFIG" 0 "$cfg" "-"
    continue
  fi

  note "RUN heatmaps: $cfg"
  log_line "heatmaps" "RUN_PENDING" 0 "$cfg" "-"

  run_stage "$cfg" "heatmaps"
done

note "All done."
note "Logs:"
note "  $LOG"
note "  $SUMMARY"