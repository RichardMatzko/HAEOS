from __future__ import annotations

from collections import Counter
import csv
import json
import os
import queue
import random
import re
import statistics
import subprocess
import threading
from pathlib import Path, PureWindowsPath
from typing import Any

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import yaml


DEFAULT_EXPERIMENTS_ROOT = r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\STAMP\.experiments"
DEFAULT_DATA_ROOT_UNC = r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\data"
DEFAULT_CACHE_ROOT_UNC = r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\STAMP\.cache"
DEFAULT_WSL_DISTRO = "Ubuntu-22.04"

DEFAULT_PENDING_DIRNAME = ".pending_preprocessing_configs"
DEFAULT_DEVICE = "cuda"
DEFAULT_DEFAULT_SLIDE_MPP = 0.25
DEFAULT_MAX_WORKERS = 12

DEFAULT_PREPROCESSING_GENERATE_HASH = False
DEFAULT_SLIDE_ENCODING_GENERATE_HASH = True
DEFAULT_BLOCK_OVERWRITE = True

DEFAULT_EAGLE_AGG_EXTRACTOR = "virchow2"
DEFAULT_EAGLE_OUTPUT_TAG = f"eagle_plus_{DEFAULT_EAGLE_AGG_EXTRACTOR}"

# MPP diagnostic only. This does not alter generated configs.
DEFAULT_OPENSLIDE_BIN = r"D:\openslide-bin-4.0.0.11-windows-x64\bin"
DEFAULT_MPP_SAMPLE_COUNT = 20
SUPPORTED_WSI_EXTENSIONS = ("*.svs", "*.tif", "*.tiff", "*.mrxs", "*.ndpi")

# STAMP-valid extractor enum names only.
# These are the names STAMP accepts in preprocessing.extractor.
STAMP_EXTRACTORS = sorted(
    [
        "ctranspath",
        "chief-ctranspath",
        "dino-bloom",
        "conch",
        "conch1_5",
        "uni2",
        "virchow",
        "virchow2",
        "gigapath",
        "h-optimus-0",
        "h-optimus-1",
        "virchow-full",
        "mstar",
        "musk",
        "plip",
        "ticon",
    ],
    key=str.lower,
)

# Displayed slide encoders.
SUPPORTED_SLIDE_ENCODERS = ["titan", "gigapath", "cobra", "eagle", "prism"]

# Backward/friendly-name normalization.
STAMP_EXTRACTOR_NAME_MAP: dict[str, str] = {
    "ctranspath": "ctranspath",
    "chief_ctranspath": "chief-ctranspath",
    "chief-ctranspath": "chief-ctranspath",
    "DinoBloom": "dino-bloom",
    "dinobloom": "dino-bloom",
    "dino-bloom": "dino-bloom",
    "CONCH": "conch",
    "conch": "conch",
    "conch1_5": "conch1_5",
    "UNI": "uni",
    "uni": "uni",
    "UNI2": "uni2",
    "uni2": "uni2",
    "Virchow": "virchow",
    "virchow": "virchow",
    "VIRCHOW_FULL": "virchow-full",
    "virchow_full": "virchow-full",
    "virchow-full": "virchow-full",
    "virchow2": "virchow2",
    "Gigapath": "gigapath",
    "gigapath": "gigapath",
    "H-optimus-0": "h-optimus-0",
    "h-optimus-0": "h-optimus-0",
    "H-optimus-1": "h-optimus-1",
    "h-optimus-1": "h-optimus-1",
    "mSTAR": "mstar",
    "mstar": "mstar",
    "MUSK": "musk",
    "musk": "musk",
    "PLIP": "plip",
    "plip": "plip",
    "TICON": "ticon",
    "ticon": "ticon",
}

# Hardcoded legal slide-encoder matrix using STAMP-valid extractor names.
# CHIEF and MADELEINE intentionally omitted.
HARDCODED_LEGAL_SLIDE_ENCODER_EXTRACTORS: dict[str, set[str]] = {
    "titan": {"conch1_5"},
    "gigapath": {"gigapath"},
    "cobra": {"conch", "virchow2", "h-optimus-0"},
    "eagle": {"ctranspath", "chief-ctranspath"},
    "prism": {"virchow-full"},
}

HARDCODED_ENCODER_NOTES: dict[str, str] = {
    "titan": "requires conch1_5",
    "gigapath": "requires gigapath",
    "cobra": "requires conch, virchow2, or h-optimus-0",
    "eagle": f"requires ctranspath/chief-ctranspath + {DEFAULT_EAGLE_AGG_EXTRACTOR}",
    "prism": "requires virchow-full",
}


# ------------------------
# Helpers
# ------------------------


def save_yaml(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def to_extended_unc(p: str) -> str:
    if not p:
        return p
    p = p.strip()
    if p.startswith("\\\\?\\"):
        return p
    if p.startswith("\\\\"):
        return "\\\\?\\UNC\\" + p.lstrip("\\")
    return p


def win_wsl_unc_to_linux(p: str, distro: str) -> str:
    if not p:
        return p
    p = p.strip()

    if p.startswith("\\\\?\\UNC\\"):
        p = "\\\\" + p[len("\\\\?\\UNC\\") :]

    if p.startswith("/"):
        return p

    prefix = f"\\\\wsl.localhost\\{distro}\\"
    if p.lower().startswith(prefix.lower()):
        tail = p[len(prefix) :].lstrip("\\/")
        return "/" + tail.replace("\\", "/")

    try:
        wp = PureWindowsPath(p)
        if wp.drive and len(wp.drive) == 2 and wp.drive[1] == ":":
            drive = wp.drive[0].lower()
            rest = "/".join(wp.parts[1:]).replace("\\", "/")
            return f"/mnt/{drive}/{rest}"
    except Exception:
        pass

    return p


def sanitize_component(s: str) -> str:
    s = (s or "").strip().replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "item"

def mpp_tag_from_value(value: float | str) -> str:
    s = str(value).strip()
    s = s.replace(".", "_")
    s = re.sub(r"[^A-Za-z0-9_+-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return f"mpp_{s or 'unknown'}"

def _norm_name(s: str) -> str:
    return (s or "").strip().lower()


def stamp_extractor_name(extractor: str) -> str:
    raw = (extractor or "").strip()
    if raw in STAMP_EXTRACTOR_NAME_MAP:
        return STAMP_EXTRACTOR_NAME_MAP[raw]

    low = raw.lower()
    if low in STAMP_EXTRACTOR_NAME_MAP:
        return STAMP_EXTRACTOR_NAME_MAP[low]

    low = low.replace("_", "-")
    return STAMP_EXTRACTOR_NAME_MAP.get(low, low)


def build_stamp_command(config_yaml_unc: str, wsl_distro: str, subcommand: str) -> str:
    cfg_linux = win_wsl_unc_to_linux(config_yaml_unc, wsl_distro)
    return f'stamp --config "{cfg_linux}" {subcommand}'


def stamp_cli_subcommand_for_stage(stage: str) -> str:
    stage = (stage or "").strip()
    if stage == "preprocessing":
        return "preprocess"
    if stage == "slide_encoding":
        return "encode_slides"
    if stage == "patient_encoding":
        return "encode_patients"
    return stage


def is_slide_encoder_extractor_allowed(*, encoder: str, extractor: str) -> bool:
    encoder_n = _norm_name(encoder)
    extractor_n = stamp_extractor_name(extractor)
    allowed = HARDCODED_LEGAL_SLIDE_ENCODER_EXTRACTORS.get(encoder_n, set())
    return extractor_n in allowed


def slide_encoder_note(encoder: str) -> str:
    return HARDCODED_ENCODER_NOTES.get(_norm_name(encoder), "")


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def classify_mpp(mpp: float | None) -> str:
    if mpp is None:
        return "missing"
    if 0.20 <= mpp <= 0.30:
        return "~0.25 µm/px / 40x-ish"
    if 0.40 <= mpp <= 0.60:
        return "~0.50 µm/px / 20x-ish"
    if 0.30 < mpp < 0.40:
        return "intermediate 0.30-0.40"
    if 0.60 < mpp <= 0.80:
        return "coarse 0.60-0.80"
    return "outlier/nonstandard"


def classify_objective(obj: float | None) -> str:
    if obj is None:
        return "missing"
    if 35 <= obj <= 45:
        return "40x-ish"
    if 18 <= obj <= 25:
        return "20x-ish"
    if 8 <= obj <= 12:
        return "10x-ish"
    return "outlier/nonstandard"


def summarize_values(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {}

    vals = sorted(vals)
    n = len(vals)

    def q(p: float) -> float:
        if n == 1:
            return vals[0]
        idx = p * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return vals[lo] * (1 - frac) + vals[hi] * frac

    return {
        "n": n,
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "sd": statistics.stdev(vals) if n >= 2 else None,
        "min": min(vals),
        "q25": q(0.25),
        "q75": q(0.75),
        "max": max(vals),
    }


# ------------------------
# Deterministic path mapping only
# ------------------------


class DatasetAssets:
    def __init__(
        self,
        *,
        data_dir_unc: str | None = None,
        wsi_dir_unc: str | None = None,
        cache_dir_unc: str | None = None,
        note: str = "",
    ):
        self.data_dir_unc = data_dir_unc
        self.wsi_dir_unc = wsi_dir_unc
        self.cache_dir_unc = cache_dir_unc
        self.note = note


def discover_dataset_assets(*, dataset: str, data_root_unc: str, cache_root_unc: str) -> DatasetAssets:
    dataset = (dataset or "").strip()

    if not dataset:
        return DatasetAssets(note="No dataset selected.")

    data_dir = Path(data_root_unc) / dataset
    cache_dir = Path(cache_root_unc) / dataset
    wsi_dir = data_dir / "WSIs"

    return DatasetAssets(
        data_dir_unc=str(data_dir),
        wsi_dir_unc=str(wsi_dir),
        cache_dir_unc=str(cache_dir),
        note="",
    )


def derive_preprocessing_output_dir_unc(
    experiments_root_unc: str,
    dataset: str,
    extractor: str,
    default_slide_mpp: float | str,
) -> str:
    extractor = stamp_extractor_name(extractor)
    mpp_tag = mpp_tag_from_value(default_slide_mpp)

    return str(
        Path(experiments_root_unc)
        / ".preprocessing"
        / dataset
        / extractor
        / mpp_tag
    )


def derive_tile_feature_dir_unc(
    experiments_root_unc: str,
    dataset: str,
    extractor: str,
    default_slide_mpp: float | str,
) -> str:
    extractor = stamp_extractor_name(extractor)

    return str(
        Path(
            derive_preprocessing_output_dir_unc(
                experiments_root_unc,
                dataset,
                extractor,
                default_slide_mpp,
            )
        )
        / extractor
    )


def derive_slide_encoding_output_dir_unc(
    experiments_root_unc: str,
    dataset: str,
    base_extractor: str,
    encoder: str,
    default_slide_mpp: float | str,
) -> str:
    base_extractor = stamp_extractor_name(base_extractor)
    tag = DEFAULT_EAGLE_OUTPUT_TAG if encoder == "eagle" else sanitize_component(encoder)

    return str(
        Path(
            derive_tile_feature_dir_unc(
                experiments_root_unc,
                dataset,
                base_extractor,
                default_slide_mpp,
            )
        )
        / ".slide_encodings"
        / tag
    )


def pending_tile_config_path(
    pending_root_unc: str,
    dataset: str,
    extractor: str,
    default_slide_mpp: float | str,
) -> Path:
    extractor = stamp_extractor_name(extractor)
    mpp_tag = mpp_tag_from_value(default_slide_mpp)

    return (
        Path(pending_root_unc)
        / dataset
        / "tile"
        / sanitize_component(extractor)
        / mpp_tag
        / "config.yaml"
    )


def pending_slide_config_path(
    pending_root_unc: str,
    dataset: str,
    base_extractor: str,
    slide_encoder: str,
    default_slide_mpp: float | str,
) -> Path:
    base_extractor = stamp_extractor_name(base_extractor)
    tag = DEFAULT_EAGLE_OUTPUT_TAG if slide_encoder == "eagle" else sanitize_component(slide_encoder)
    mpp_tag = mpp_tag_from_value(default_slide_mpp)

    return (
        Path(pending_root_unc)
        / dataset
        / "slide"
        / sanitize_component(base_extractor)
        / mpp_tag
        / tag
        / "config.yaml"
    )


# ------------------------
# Config builders
# ------------------------


def build_tile_preprocessing_config(
    *,
    experiments_root_unc: str,
    data_root_unc: str,
    cache_root_unc: str,
    dataset: str,
    extractor: str,
    wsl_distro: str,
    device: str,
    default_slide_mpp: float,
    max_workers: int,
    generate_hash: bool,
) -> dict:
    extractor = stamp_extractor_name(extractor)
    data_dir = Path(data_root_unc) / dataset

    return {
        "preprocessing": {
            "output_dir": win_wsl_unc_to_linux(
                derive_preprocessing_output_dir_unc(
                    experiments_root_unc,
                    dataset,
                    extractor,
                    default_slide_mpp,
                ),
                wsl_distro,
            ),
            "wsi_dir": win_wsl_unc_to_linux(str(data_dir / "WSIs"), wsl_distro),
            "extractor": extractor,
            "device": device,
            "cache_dir": win_wsl_unc_to_linux(str(Path(cache_root_unc) / dataset), wsl_distro),
            "default_slide_mpp": float(default_slide_mpp),
            "max_workers": int(max_workers),
            "generate_hash": bool(generate_hash),
        }
    }


def build_slide_encoding_config(
    *,
    experiments_root_unc: str,
    dataset: str,
    base_extractor: str,
    slide_encoder: str,
    wsl_distro: str,
    device: str,
    generate_hash: bool,
    default_slide_mpp: float,
) -> dict:
    base_extractor = stamp_extractor_name(base_extractor)

    out = {
        "slide_encoding": {
            "encoder": slide_encoder,
            "feat_dir": win_wsl_unc_to_linux(
                derive_tile_feature_dir_unc(
                    experiments_root_unc,
                    dataset,
                    base_extractor,
                    default_slide_mpp,
                ),
                wsl_distro,
            ),
            "output_dir": win_wsl_unc_to_linux(
                derive_slide_encoding_output_dir_unc(
                    experiments_root_unc,
                    dataset,
                    base_extractor,
                    slide_encoder,
                    default_slide_mpp,
                ),
                wsl_distro,
            ),
            "device": device,
            "generate_hash": bool(generate_hash),
        }
    }

    if slide_encoder == "eagle":
        out["slide_encoding"]["agg_feat_dir"] = win_wsl_unc_to_linux(
            derive_tile_feature_dir_unc(
                experiments_root_unc,
                dataset,
                DEFAULT_EAGLE_AGG_EXTRACTOR,
                default_slide_mpp,
            ),
            wsl_distro,
        )

    return out


# ------------------------
# Runner script
# ------------------------


RUNNER_BASH = r'''#!/usr/bin/env bash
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
'''


def write_runner_script(pending_root_unc: str) -> Path:
    root = Path(pending_root_unc)
    root.mkdir(parents=True, exist_ok=True)

    out = root / "run_all_pending_preprocessing.sh"

    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(RUNNER_BASH)

    try:
        out.chmod(out.stat().st_mode | 0o111)
    except Exception:
        pass

    return out


# ------------------------
# GUI
# ------------------------


class App(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("STAMP Pending Preprocessing Config Builder")
        self.geometry("1320x820")

        self.experiments_root = tk.StringVar(value=DEFAULT_EXPERIMENTS_ROOT)
        self.pending_root = tk.StringVar(value=str(Path(DEFAULT_EXPERIMENTS_ROOT) / DEFAULT_PENDING_DIRNAME))
        self.data_root = tk.StringVar(value=DEFAULT_DATA_ROOT_UNC)
        self.cache_root = tk.StringVar(value=DEFAULT_CACHE_ROOT_UNC)
        self.wsl_distro = tk.StringVar(value=DEFAULT_WSL_DISTRO)

        self.device = tk.StringVar(value=DEFAULT_DEVICE)
        self.default_slide_mpp = tk.DoubleVar(value=DEFAULT_DEFAULT_SLIDE_MPP)
        self.max_workers = tk.IntVar(value=DEFAULT_MAX_WORKERS)
        self.preprocessing_generate_hash = tk.BooleanVar(value=DEFAULT_PREPROCESSING_GENERATE_HASH)
        self.slide_generate_hash = tk.BooleanVar(value=DEFAULT_SLIDE_ENCODING_GENERATE_HASH)
        self.block_overwrite = tk.BooleanVar(value=DEFAULT_BLOCK_OVERWRITE)
        self.auto_eagle_dependencies = tk.BooleanVar(value=True)

        self.openslide_bin = tk.StringVar(value=DEFAULT_OPENSLIDE_BIN)
        self.mpp_sample_count = tk.IntVar(value=DEFAULT_MPP_SAMPLE_COUNT)
        self.mpp_summary_var = tk.StringVar(value="MPP estimate: not run")

        self.cmd_var = tk.StringVar(value="")
        self.summary_var = tk.StringVar(value="No preview yet.")

        self.dataset_vars: dict[str, tk.BooleanVar] = {}
        self.extractor_vars: dict[str, tk.BooleanVar] = {}
        self.encoder_vars: dict[tuple[str, str], tk.BooleanVar] = {}

        self._preview_rows: list[dict[str, Any]] = []

        self._build()

        self.refresh_dataset_list()
        self.refresh_matrix()
        self.refresh_preview()

        for v in [
            self.experiments_root,
            self.pending_root,
            self.data_root,
            self.cache_root,
            self.wsl_distro,
            self.device,
            self.openslide_bin,
        ]:
            v.trace_add("write", lambda *_: self.refresh_preview())

        for v in [
            self.default_slide_mpp,
            self.max_workers,
            self.preprocessing_generate_hash,
            self.slide_generate_hash,
            self.block_overwrite,
            self.auto_eagle_dependencies,
            self.mpp_sample_count,
        ]:
            v.trace_add("write", lambda *_: self.refresh_preview())

    def _path(self, var: tk.StringVar) -> Path:
        return Path(to_extended_unc(var.get()))

    def _build(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        top = ttk.Frame(root)
        top.pack(fill="x")

        ttk.Label(
            top,
            text="Pending preprocessing config builder",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left")

        ttk.Button(
            top,
            text="Refresh preview",
            command=self.refresh_preview,
        ).pack(side="right")

        paths = ttk.LabelFrame(root, text="Roots")
        paths.pack(fill="x", pady=(8, 8))

        def row(parent, label, var, browse=None):
            r = ttk.Frame(parent)
            r.pack(fill="x", padx=8, pady=3)

            ttk.Label(r, text=label, width=18).pack(side="left")
            ttk.Entry(r, textvariable=var).pack(side="left", fill="x", expand=True, padx=6)

            if browse:
                ttk.Button(r, text="Browse", command=browse).pack(side="left")

        row(paths, "Experiments root", self.experiments_root, self.browse_experiments_root)
        row(paths, "Pending root", self.pending_root, self.browse_pending_root)
        row(paths, "Data root", self.data_root, self.browse_data_root)
        row(paths, "Cache root", self.cache_root, self.browse_cache_root)

        opts = ttk.Frame(paths)
        opts.pack(fill="x", padx=8, pady=3)

        ttk.Label(opts, text="WSL distro", width=18).pack(side="left")
        ttk.Entry(opts, textvariable=self.wsl_distro, width=22).pack(side="left", padx=6)

        ttk.Label(opts, text="Device").pack(side="left", padx=(10, 0))
        ttk.Entry(opts, textvariable=self.device, width=10).pack(side="left", padx=6)

        ttk.Label(opts, text="slide mpp").pack(side="left", padx=(10, 0))
        ttk.Entry(opts, textvariable=self.default_slide_mpp, width=8).pack(side="left", padx=6)

        ttk.Label(opts, text="workers").pack(side="left", padx=(10, 0))
        ttk.Spinbox(opts, from_=1, to=64, textvariable=self.max_workers, width=6).pack(side="left", padx=6)

        ttk.Checkbutton(opts, text="Block overwrite", variable=self.block_overwrite).pack(side="left", padx=10)
        ttk.Checkbutton(opts, text="Eagle auto deps", variable=self.auto_eagle_dependencies).pack(side="left", padx=10)

        mpp_row = ttk.Frame(paths)
        mpp_row.pack(fill="x", padx=8, pady=3)

        ttk.Label(mpp_row, text="OpenSlide bin", width=18).pack(side="left")
        ttk.Entry(mpp_row, textvariable=self.openslide_bin).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(mpp_row, text="Browse", command=self.browse_openslide_bin).pack(side="left")

        ttk.Label(mpp_row, text="Samples").pack(side="left", padx=(10, 0))
        ttk.Spinbox(mpp_row, from_=1, to=200, textvariable=self.mpp_sample_count, width=6).pack(side="left", padx=6)

        ttk.Button(
            mpp_row,
            text="Estimate MPP for selected datasets",
            command=self.estimate_mpp_for_selected_datasets,
        ).pack(side="left", padx=10)

        ttk.Button(
            mpp_row,
            text="Full MPP scan",
            command=self.full_mpp_scan_with_progress,
        ).pack(side="left", padx=6)

        ttk.Label(paths, textvariable=self.mpp_summary_var).pack(anchor="w", padx=8, pady=(0, 4))

        main = ttk.PanedWindow(root, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        right = ttk.Frame(main)

        main.add(left, weight=1)
        main.add(right, weight=1)

        ds_box = ttk.LabelFrame(left, text="Datasets")
        ds_box.pack(fill="x", pady=(0, 8))

        ds_btns = ttk.Frame(ds_box)
        ds_btns.pack(fill="x", padx=8, pady=4)

        ttk.Button(ds_btns, text="Rescan", command=self.refresh_dataset_list).pack(side="left")
        ttk.Button(ds_btns, text="All", command=lambda: self.set_all_datasets(True)).pack(side="left", padx=4)
        ttk.Button(ds_btns, text="None", command=lambda: self.set_all_datasets(False)).pack(side="left")

        self.ds_canvas = tk.Canvas(ds_box, height=120, highlightthickness=0)
        self.ds_scroll = ttk.Scrollbar(ds_box, orient="vertical", command=self.ds_canvas.yview)

        self.ds_canvas.configure(yscrollcommand=self.ds_scroll.set)

        self.ds_scroll.pack(side="right", fill="y")
        self.ds_canvas.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=(0, 8))

        self.ds_inner = ttk.Frame(self.ds_canvas)
        self.ds_inner_id = self.ds_canvas.create_window((0, 0), window=self.ds_inner, anchor="nw")

        self.ds_inner.bind(
            "<Configure>",
            lambda e: self.ds_canvas.configure(scrollregion=self.ds_canvas.bbox("all")),
        )
        self.ds_canvas.bind(
            "<Configure>",
            lambda e: self.ds_canvas.itemconfig(self.ds_inner_id, width=e.width),
        )

        matrix_box = ttk.LabelFrame(left, text="Extractor / slide encoder matrix")
        matrix_box.pack(fill="both", expand=True)

        matrix_btns = ttk.Frame(matrix_box)
        matrix_btns.pack(fill="x", padx=8, pady=4)

        ttk.Button(matrix_btns, text="Select common defaults", command=self.select_common_defaults).pack(side="left")
        ttk.Button(matrix_btns, text="Clear matrix", command=self.clear_matrix).pack(side="left", padx=4)
        ttk.Button(matrix_btns, text="Refresh matrix", command=self.refresh_matrix).pack(side="left")

        self.matrix_canvas = tk.Canvas(matrix_box, highlightthickness=0)
        self.matrix_scroll_y = ttk.Scrollbar(matrix_box, orient="vertical", command=self.matrix_canvas.yview)
        self.matrix_scroll_x = ttk.Scrollbar(matrix_box, orient="horizontal", command=self.matrix_canvas.xview)

        self.matrix_canvas.configure(
            yscrollcommand=self.matrix_scroll_y.set,
            xscrollcommand=self.matrix_scroll_x.set,
        )

        self.matrix_scroll_y.pack(side="right", fill="y")
        self.matrix_scroll_x.pack(side="bottom", fill="x")
        self.matrix_canvas.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=(0, 8))

        self.matrix_inner = ttk.Frame(self.matrix_canvas)
        self.matrix_inner_id = self.matrix_canvas.create_window((0, 0), window=self.matrix_inner, anchor="nw")

        self.matrix_inner.bind(
            "<Configure>",
            lambda e: self.matrix_canvas.configure(scrollregion=self.matrix_canvas.bbox("all")),
        )

        ttk.Label(right, text="Preview", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(right, textvariable=self.summary_var).pack(anchor="w", pady=(2, 6))

        cols = ("kind", "dataset", "extractor", "encoder", "status", "config_path")

        self.preview_tree = ttk.Treeview(
            right,
            columns=cols,
            show="headings",
            height=18,
            selectmode="browse",
        )

        for c, title, w in [
            ("kind", "Kind", 80),
            ("dataset", "Dataset", 180),
            ("extractor", "Extractor/base", 130),
            ("encoder", "Slide encoder", 120),
            ("status", "Status", 180),
            ("config_path", "Pending config", 520),
        ]:
            self.preview_tree.heading(c, text=title)
            self.preview_tree.column(c, width=w)

        self.preview_tree.pack(fill="both", expand=True)
        self.preview_tree.bind("<<TreeviewSelect>>", self.on_preview_select)

        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(8, 4))

        ttk.Button(btns, text="Generate pending configs", command=self.generate_configs).pack(side="left")
        ttk.Button(btns, text="Write runner script", command=self.write_runner).pack(side="left", padx=6)
        ttk.Button(btns, text="Open pending folder", command=self.open_pending_folder).pack(side="left", padx=6)
        ttk.Button(btns, text="Copy command", command=self.copy_cmd).pack(side="right")

        ttk.Label(right, text="Command").pack(anchor="w")
        ttk.Entry(right, textvariable=self.cmd_var).pack(fill="x")

        notes = ttk.LabelFrame(right, text="Notes")
        notes.pack(fill="x", pady=(8, 0))

        txt = (
            "Tile configs are generated for checked extractors. "
            "Slide configs are generated only for hardcoded legal encoder/extractor cells.\n"
            "Slide encoders require tile features; selected slide cells automatically imply the base tile config.\n"
            f"Eagle is special: allowed bases=ctranspath/chief-ctranspath, "
            f"agg={DEFAULT_EAGLE_AGG_EXTRACTOR}, tag={DEFAULT_EAGLE_OUTPUT_TAG}.\n"
            "CHIEF and MADELEINE slide encoders are intentionally omitted. "
            "Illegal matrix cells are disabled. The preview does not check for existing WSIs/cache/features.\n"
            "MPP estimation/scanning is diagnostic only and does not change default_slide_mpp in generated YAML."
        )

        ttk.Label(notes, text=txt, justify="left").pack(anchor="w", padx=8, pady=6)

    # ------------------------
    # Browse callbacks
    # ------------------------

    def browse_experiments_root(self):
        p = filedialog.askdirectory()
        if p:
            self.experiments_root.set(p)
            self.pending_root.set(str(Path(p) / DEFAULT_PENDING_DIRNAME))
            self.refresh_preview()

    def browse_pending_root(self):
        p = filedialog.askdirectory()
        if p:
            self.pending_root.set(p)
            self.refresh_preview()

    def browse_data_root(self):
        p = filedialog.askdirectory()
        if p:
            self.data_root.set(p)
            self.refresh_dataset_list()
            self.refresh_preview()

    def browse_cache_root(self):
        p = filedialog.askdirectory()
        if p:
            self.cache_root.set(p)
            self.refresh_preview()

    def browse_openslide_bin(self):
        p = filedialog.askdirectory()
        if p:
            self.openslide_bin.set(p)

    # ------------------------
    # Dataset + matrix
    # ------------------------

    def refresh_dataset_list(self):
        for w in self.ds_inner.winfo_children():
            w.destroy()

        old = {k: v.get() for k, v in self.dataset_vars.items()}
        self.dataset_vars.clear()

        datasets: list[str] = []

        try:
            root = self._path(self.data_root)
            if root.exists():
                datasets = sorted([p.name for p in root.iterdir() if p.is_dir()], key=str.lower)
        except Exception:
            datasets = []

        for ds in datasets:
            var = tk.BooleanVar(value=old.get(ds, False))
            var.trace_add("write", lambda *_: self.refresh_preview())
            self.dataset_vars[ds] = var

            ttk.Checkbutton(
                self.ds_inner,
                text=ds,
                variable=var,
            ).pack(anchor="w", padx=6, pady=1)

    def set_all_datasets(self, val: bool):
        for v in self.dataset_vars.values():
            v.set(val)
        self.refresh_preview()

    def refresh_matrix(self):
        for w in self.matrix_inner.winfo_children():
            w.destroy()

        old_ex = {stamp_extractor_name(k): v.get() for k, v in self.extractor_vars.items()}
        old_enc = {
            (stamp_extractor_name(k[0]), k[1]): v.get()
            for k, v in self.encoder_vars.items()
        }

        self.extractor_vars.clear()
        self.encoder_vars.clear()

        ttk.Label(
            self.matrix_inner,
            text="Extractor",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=5, pady=4)

        ttk.Label(
            self.matrix_inner,
            text="Tile",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=1, sticky="w", padx=5, pady=4)

        for j, enc in enumerate(SUPPORTED_SLIDE_ENCODERS, start=2):
            header = enc
            note = slide_encoder_note(enc)
            if note:
                header = f"{enc}\n({note})"

            ttk.Label(
                self.matrix_inner,
                text=header,
                font=("Segoe UI", 9, "bold"),
                justify="center",
            ).grid(row=0, column=j, sticky="w", padx=5, pady=4)

        for i, ex in enumerate(STAMP_EXTRACTORS, start=1):
            ex = stamp_extractor_name(ex)

            ttk.Label(
                self.matrix_inner,
                text=ex,
            ).grid(row=i, column=0, sticky="w", padx=5, pady=2)

            ex_var = tk.BooleanVar(value=old_ex.get(ex, False))
            ex_var.trace_add("write", lambda *_: self.refresh_preview())

            self.extractor_vars[ex] = ex_var

            ttk.Checkbutton(
                self.matrix_inner,
                variable=ex_var,
            ).grid(row=i, column=1, sticky="w", padx=5, pady=2)

            for j, enc in enumerate(SUPPORTED_SLIDE_ENCODERS, start=2):
                legal = is_slide_encoder_extractor_allowed(encoder=enc, extractor=ex)

                var = tk.BooleanVar(value=old_enc.get((ex, enc), False) if legal else False)
                var.trace_add("write", lambda *_: self.refresh_preview())

                self.encoder_vars[(ex, enc)] = var

                cell = ttk.Frame(self.matrix_inner)
                cell.grid(row=i, column=j, sticky="w", padx=5, pady=2)

                cb = ttk.Checkbutton(cell, variable=var)
                cb.pack(side="left")

                ttk.Label(
                    cell,
                    text="✓" if legal else "—",
                    foreground="#2E7D32" if legal else "#999999",
                ).pack(side="left")

                if not legal:
                    cb.state(["disabled"])

    def clear_matrix(self):
        for v in self.extractor_vars.values():
            v.set(False)
        for v in self.encoder_vars.values():
            v.set(False)
        self.refresh_preview()

    def select_common_defaults(self):
        self.clear_matrix()

        for ex in ["ctranspath", "conch1_5", "h-optimus-0", "virchow2", "gigapath", "uni2"]:
            if ex in self.extractor_vars:
                self.extractor_vars[ex].set(True)

        for key in [
            ("ctranspath", "eagle"),
            ("conch1_5", "titan"),
            ("h-optimus-0", "cobra"),
            ("gigapath", "gigapath"),
        ]:
            if key in self.encoder_vars:
                self.encoder_vars[key].set(True)

        self.refresh_preview()

    # ------------------------
    # Selection helpers
    # ------------------------

    def selected_datasets(self) -> list[str]:
        return sorted(
            [ds for ds, v in self.dataset_vars.items() if v.get()],
            key=str.lower,
        )

    def selected_tile_extractors(self) -> set[str]:
        out = {stamp_extractor_name(ex) for ex, v in self.extractor_vars.items() if v.get()}

        for (ex, enc), v in self.encoder_vars.items():
            if v.get():
                ex = stamp_extractor_name(ex)
                out.add(ex)

                if enc == "eagle" and self.auto_eagle_dependencies.get():
                    out.add(stamp_extractor_name(DEFAULT_EAGLE_AGG_EXTRACTOR))

        return out

    def selected_slide_pairs(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []

        for (ex, enc), v in self.encoder_vars.items():
            ex = stamp_extractor_name(ex)
            if v.get() and is_slide_encoder_extractor_allowed(encoder=enc, extractor=ex):
                pairs.append((ex, enc))

        return sorted(set(pairs), key=lambda x: (x[0].lower(), x[1].lower()))

    # ------------------------
    # MPP diagnostic
    # ------------------------

    def _ensure_openslide(self):
        openslide_bin = self.openslide_bin.get().strip()

        if openslide_bin and os.path.exists(openslide_bin):
            try:
                os.add_dll_directory(openslide_bin)
            except Exception:
                pass

            if openslide_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = openslide_bin + os.pathsep + os.environ.get("PATH", "")

        try:
            import openslide
            return openslide
        except Exception as e:
            raise RuntimeError(
                "Could not import openslide.\n\n"
                "Install with:\n"
                "  pip install openslide-python\n\n"
                "Also check that OpenSlide bin points to the folder containing the OpenSlide DLLs.\n\n"
                f"Current OpenSlide bin:\n{openslide_bin}\n\n"
                f"Original error:\n{e}"
            )

    def _find_slide_files(self, wsi_dir: Path) -> list[Path]:
        slide_files: list[Path] = []
        for ext in SUPPORTED_WSI_EXTENSIONS:
            slide_files.extend(wsi_dir.rglob(ext))
        return sorted(dict.fromkeys(slide_files), key=lambda p: str(p).lower())

    def _check_mrxs_companion(self, slide_path: Path) -> str:
        companion_dir = slide_path.with_suffix("")
        slidedat_ini = companion_dir / "Slidedat.ini"

        if not companion_dir.exists():
            return f"MRXS companion folder missing: {companion_dir}"

        if not slidedat_ini.exists():
            return f"MRXS Slidedat.ini missing: {slidedat_ini}"

        return ""

    def estimate_mpp_for_selected_datasets(self):
        datasets = self.selected_datasets()

        if not datasets:
            messagebox.showerror("No datasets", "Select at least one dataset first.")
            return

        try:
            openslide = self._ensure_openslide()
        except Exception as e:
            messagebox.showerror("OpenSlide error", str(e))
            return

        n_samples = max(1, int(self.mpp_sample_count.get()))
        data_root = self.data_root.get().strip()

        report_lines: list[str] = []
        all_mpp_x: list[float] = []
        all_mpp_y: list[float] = []
        all_objectives: list[float] = []

        for ds in datasets:
            wsi_dir = Path(to_extended_unc(str(Path(data_root) / ds / "WSIs")))

            report_lines.append(f"Dataset: {ds}")
            report_lines.append(f"WSI dir: {wsi_dir}")

            if not wsi_dir.exists():
                report_lines.append("  WARNING: WSI dir does not exist.")
                report_lines.append("")
                continue

            slide_files = self._find_slide_files(wsi_dir)

            if not slide_files:
                report_lines.append("  WARNING: no supported slide files found.")
                report_lines.append("")
                continue

            samples = random.sample(slide_files, min(n_samples, len(slide_files)))

            ds_mpp_x: list[float] = []
            ds_mpp_y: list[float] = []
            ds_objectives: list[float] = []
            ds_bins: Counter[str] = Counter()

            report_lines.append(f"  Found {len(slide_files)} slide files; sampled {len(samples)}.")

            for slide_path in samples:
                slide = None
                try:
                    if slide_path.suffix.lower() == ".mrxs":
                        warning = self._check_mrxs_companion(slide_path)
                        if warning:
                            report_lines.append(f"  {slide_path.name}: WARNING: {warning}")

                    slide = openslide.OpenSlide(str(slide_path))

                    mpp_x = safe_float(slide.properties.get("openslide.mpp-x"))
                    mpp_y = safe_float(slide.properties.get("openslide.mpp-y"))
                    obj = safe_float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER))

                    ds_bins[classify_mpp(mpp_x)] += 1

                    if mpp_x is not None:
                        ds_mpp_x.append(mpp_x)
                        all_mpp_x.append(mpp_x)

                    if mpp_y is not None:
                        ds_mpp_y.append(mpp_y)
                        all_mpp_y.append(mpp_y)

                    if obj is not None:
                        ds_objectives.append(obj)
                        all_objectives.append(obj)

                except Exception as e:
                    report_lines.append(f"  {slide_path.name}: failed to read metadata: {e}")
                finally:
                    if slide is not None:
                        try:
                            slide.close()
                        except Exception:
                            pass

            def summarize(label: str, vals: list[float], fmt: str = ".4f") -> str:
                if not vals:
                    return f"  {label}: not found"

                mean_val = statistics.mean(vals)
                return (
                    f"  {label}: mean={format(mean_val, fmt)}, "
                    f"min={format(min(vals), fmt)}, max={format(max(vals), fmt)}, n={len(vals)}"
                )

            report_lines.append(summarize("mpp-x", ds_mpp_x))
            report_lines.append(summarize("mpp-y", ds_mpp_y))
            report_lines.append(summarize("objective", ds_objectives, fmt=".2f"))
            report_lines.append(f"  MPP bins: {dict(ds_bins)}")
            report_lines.append("")

        if all_mpp_x:
            mean_mpp_x = statistics.mean(all_mpp_x)
            global_bins = Counter(classify_mpp(x) for x in all_mpp_x)
            has_025 = global_bins.get("~0.25 µm/px / 40x-ish", 0) > 0
            has_050 = global_bins.get("~0.50 µm/px / 20x-ish", 0) > 0

            if has_025 and has_050:
                interp = "mixed 0.25/0.50 MPP"
            elif has_025:
                interp = "mostly 0.25 µm/px"
            elif has_050:
                interp = "mostly 0.50 µm/px"
            else:
                interp = "non-standard / unclear"

            self.mpp_summary_var.set(
                f"MPP estimate: mean mpp-x={mean_mpp_x:.4f} µm/px across {len(all_mpp_x)} sampled slides "
                f"({interp}). Config default_slide_mpp remains {float(self.default_slide_mpp.get()):.4f}."
            )
        else:
            self.mpp_summary_var.set("MPP estimate: no readable mpp-x metadata found.")

        report = "\n".join(report_lines)

        win = tk.Toplevel(self)
        win.title("MPP estimate report")
        win.geometry("900x600")
        win.transient(self)

        txt = tk.Text(win, wrap="word")
        txt.pack(fill="both", expand=True)

        txt.insert("1.0", report)
        txt.config(state="disabled")

        btns = ttk.Frame(win)
        btns.pack(fill="x", padx=8, pady=8)

        def copy_report():
            self.clipboard_clear()
            self.clipboard_append(report)
            self.update()
            messagebox.showinfo("Copied", "MPP report copied to clipboard.")

        ttk.Button(btns, text="Copy report", command=copy_report).pack(side="left")
        ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")

    def _read_slide_metadata_row(self, openslide, ds: str, wsi_dir: Path, slide_path: Path) -> dict[str, Any]:
        row: dict[str, Any] = {
            "dataset": ds,
            "relative_path": str(slide_path.relative_to(wsi_dir)) if slide_path.is_relative_to(wsi_dir) else str(slide_path),
            "filename": slide_path.name,
            "suffix": slide_path.suffix.lower(),
            "status": "ok",
            "error": "",
            "mpp_x": "",
            "mpp_y": "",
            "objective": "",
            "mpp_bin": "missing",
            "objective_bin": "missing",
            "width": "",
            "height": "",
            "level_count": "",
            "level_dimensions": "",
            "warning": "",
            "path": str(slide_path),
        }

        warnings: list[str] = []

        if slide_path.suffix.lower() == ".mrxs":
            warning = self._check_mrxs_companion(slide_path)
            if warning:
                warnings.append(warning)

        slide = None
        try:
            slide = openslide.OpenSlide(str(slide_path))

            mpp_x = safe_float(slide.properties.get("openslide.mpp-x"))
            mpp_y = safe_float(slide.properties.get("openslide.mpp-y"))
            obj = safe_float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER))

            row["mpp_x"] = mpp_x if mpp_x is not None else ""
            row["mpp_y"] = mpp_y if mpp_y is not None else ""
            row["objective"] = obj if obj is not None else ""
            row["mpp_bin"] = classify_mpp(mpp_x)
            row["objective_bin"] = classify_objective(obj)

            row["width"] = slide.dimensions[0]
            row["height"] = slide.dimensions[1]
            row["level_count"] = slide.level_count
            row["level_dimensions"] = json.dumps([list(x) for x in slide.level_dimensions])

            if mpp_x is None or mpp_y is None:
                warnings.append("missing mpp metadata")
            elif abs(mpp_x - mpp_y) > 0.005:
                warnings.append(f"mpp-x/y mismatch: {mpp_x} vs {mpp_y}")

            if row["mpp_bin"] not in {"~0.25 µm/px / 40x-ish", "~0.50 µm/px / 20x-ish"}:
                warnings.append(f"nonstandard mpp bin: {row['mpp_bin']}")

        except Exception as e:
            row["status"] = "failed"
            row["error"] = repr(e)
        finally:
            if slide is not None:
                try:
                    slide.close()
                except Exception:
                    pass

        row["warning"] = "; ".join(warnings)
        return row

    def _write_full_mpp_outputs(self, all_rows: list[dict[str, Any]], datasets: list[str], out_dir: Path) -> tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "full_mpp_scan.csv"
        summary_path = out_dir / "full_mpp_summary.txt"

        fieldnames = [
            "dataset",
            "relative_path",
            "filename",
            "suffix",
            "status",
            "error",
            "mpp_x",
            "mpp_y",
            "objective",
            "mpp_bin",
            "objective_bin",
            "width",
            "height",
            "level_count",
            "level_dimensions",
            "warning",
            "path",
        ]

        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

        lines: list[str] = []
        lines.append("FULL MPP SCAN SUMMARY")
        lines.append("=" * 100)
        lines.append(f"Total records: {len(all_rows)}")
        lines.append(f"Successful reads: {sum(1 for r in all_rows if r['status'] == 'ok')}")
        lines.append(f"Failed reads: {sum(1 for r in all_rows if r['status'] != 'ok')}")
        lines.append("")

        for ds in datasets:
            rows = [r for r in all_rows if r["dataset"] == ds]
            ok = [r for r in rows if r["status"] == "ok"]

            lines.append("=" * 100)
            lines.append(f"Dataset: {ds}")
            lines.append(f"Total slides: {len(rows)}")
            lines.append(f"Readable slides: {len(ok)}")
            lines.append(f"Failed reads: {len(rows) - len(ok)}")
            lines.append("")

            mpp_vals = [float(r["mpp_x"]) for r in ok if r["mpp_x"] != ""]
            obj_vals = [float(r["objective"]) for r in ok if r["objective"] != ""]

            mpp_bins = Counter(r["mpp_bin"] for r in ok)
            obj_bins = Counter(r["objective_bin"] for r in ok)

            lines.append(f"MPP bins: {dict(mpp_bins)}")
            lines.append(f"Objective bins: {dict(obj_bins)}")
            lines.append(f"File extensions: {dict(Counter(r['suffix'] for r in rows))}")
            lines.append("")

            lines.append(f"MPP-x stats: {summarize_values(mpp_vals)}")
            lines.append(f"Objective stats: {summarize_values(obj_vals)}")
            lines.append("")

            mixed = (
                mpp_bins.get("~0.25 µm/px / 40x-ish", 0) > 0
                and mpp_bins.get("~0.50 µm/px / 20x-ish", 0) > 0
            )

            if mixed:
                lines.append("INTERPRETATION: MIXED ~0.25 and ~0.50 µm/px slides detected.")
                lines.append("Do not use the mean MPP as a meaningful setting.")
            elif mpp_bins.get("~0.25 µm/px / 40x-ish", 0) > 0:
                lines.append("INTERPRETATION: mostly/entirely ~0.25 µm/px slides.")
            elif mpp_bins.get("~0.50 µm/px / 20x-ish", 0) > 0:
                lines.append("INTERPRETATION: mostly/entirely ~0.50 µm/px slides.")
            else:
                lines.append("INTERPRETATION: no clear 0.25/0.50 pattern.")

            problem_rows = [
                r for r in ok
                if r["warning"]
                or r["mpp_bin"] not in {"~0.25 µm/px / 40x-ish", "~0.50 µm/px / 20x-ish"}
            ]

            lines.append("")
            lines.append(f"Problem/nonstandard readable slides: {len(problem_rows)}")
            for r in problem_rows[:100]:
                lines.append(
                    f"  {r['relative_path']} | mpp_x={r['mpp_x']} | mpp_y={r['mpp_y']} | "
                    f"objective={r['objective']} | mpp_bin={r['mpp_bin']} | warning={r['warning']}"
                )
            if len(problem_rows) > 100:
                lines.append(f"  ... {len(problem_rows) - 100} more omitted")
            lines.append("")

        summary_path.write_text("\n".join(lines), encoding="utf-8")
        return csv_path, summary_path

    def full_mpp_scan_with_progress(self):
        datasets = self.selected_datasets()

        if not datasets:
            messagebox.showerror("No datasets", "Select at least one dataset first.")
            return

        try:
            openslide = self._ensure_openslide()
        except Exception as e:
            messagebox.showerror("OpenSlide error", str(e))
            return

        data_root = self._path(self.data_root)
        out_dir = self._path(self.pending_root) / "mpp_full_scans"
        out_dir.mkdir(parents=True, exist_ok=True)

        win = tk.Toplevel(self)
        win.title("Full MPP scan progress")
        win.geometry("1050x680")
        win.transient(self)

        status_var = tk.StringVar(value="Preparing full MPP scan...")
        ttk.Label(win, textvariable=status_var).pack(anchor="w", padx=8, pady=(8, 4))

        progress_var = tk.DoubleVar(value=0.0)
        progress = ttk.Progressbar(win, variable=progress_var, maximum=100.0)
        progress.pack(fill="x", padx=8, pady=(0, 6))

        txt = tk.Text(win, wrap="none")
        txt.pack(fill="both", expand=True, padx=8, pady=4)

        btns = ttk.Frame(win)
        btns.pack(fill="x", padx=8, pady=8)

        q: queue.Queue[tuple[str, Any]] = queue.Queue()
        stop_event = threading.Event()
        state: dict[str, Any] = {"done": False, "csv_path": None, "summary_path": None, "error": None}

        def append_text(s: str):
            txt.insert("end", s)
            txt.see("end")

        def stop_scan():
            stop_event.set()
            status_var.set("Stopping after current slide...")

        ttk.Button(btns, text="Stop", command=stop_scan).pack(side="left")
        ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")

        append_text(f"Full MPP scan started.\nOutputs will be written under:\n{out_dir}\n\n")

        def worker():
            all_rows: list[dict[str, Any]] = []
            total = 0
            dataset_slides: dict[str, list[Path]] = {}

            try:
                for ds in datasets:
                    wsi_dir = data_root / ds / "WSIs"
                    if not wsi_dir.exists():
                        q.put(("log", f"Dataset: {ds}\n  WARNING: WSI dir does not exist: {wsi_dir}\n\n"))
                        dataset_slides[ds] = []
                        continue

                    slides = self._find_slide_files(wsi_dir)
                    dataset_slides[ds] = slides
                    total += len(slides)
                    q.put(("log", f"Dataset: {ds}\n  WSI dir: {wsi_dir}\n  Found {len(slides)} slide files\n\n"))

                if total == 0:
                    q.put(("log", "No slide files found.\n"))
                    csv_path, summary_path = self._write_full_mpp_outputs(all_rows, datasets, out_dir)
                    state["csv_path"] = csv_path
                    state["summary_path"] = summary_path
                    return

                done = 0
                for ds in datasets:
                    wsi_dir = data_root / ds / "WSIs"
                    slides = dataset_slides.get(ds, [])

                    for slide_path in slides:
                        if stop_event.is_set():
                            q.put(("log", "\nSTOP requested. Writing partial outputs...\n"))
                            csv_path, summary_path = self._write_full_mpp_outputs(all_rows, datasets, out_dir)
                            state["csv_path"] = csv_path
                            state["summary_path"] = summary_path
                            return

                        row = self._read_slide_metadata_row(openslide, ds, wsi_dir, slide_path)
                        all_rows.append(row)

                        done += 1
                        pct = done / total * 100.0
                        q.put(("progress", (pct, done, total, ds, slide_path.name, row["status"])))

                        if row["status"] != "ok":
                            q.put(("log", f"FAILED: {ds} | {slide_path.name} | {row['error']}\n"))
                        elif row["warning"]:
                            q.put(("log", f"WARN:   {ds} | {slide_path.name} | {row['warning']}\n"))

                csv_path, summary_path = self._write_full_mpp_outputs(all_rows, datasets, out_dir)
                state["csv_path"] = csv_path
                state["summary_path"] = summary_path

            except Exception as e:
                state["error"] = e
                q.put(("log", f"\nERROR: {e}\n"))
            finally:
                state["done"] = True
                q.put(("done", None))

        def poll_queue():
            saw_done = False

            while True:
                try:
                    kind, payload = q.get_nowait()
                except queue.Empty:
                    break

                if kind == "log":
                    append_text(str(payload))
                elif kind == "progress":
                    pct, done, total, ds, filename, row_status = payload
                    progress_var.set(float(pct))
                    status_var.set(f"Scanning {done}/{total} ({pct:5.1f}%): {ds} / {filename} [{row_status}]")
                elif kind == "done":
                    saw_done = True

            if saw_done or state["done"]:
                if state.get("error") is not None:
                    status_var.set(f"Full MPP scan failed: {state['error']}")
                elif stop_event.is_set():
                    status_var.set("Full MPP scan stopped. Partial outputs written.")
                else:
                    progress_var.set(100.0)
                    status_var.set("Full MPP scan finished successfully.")

                if state.get("csv_path") or state.get("summary_path"):
                    append_text("\nDone.\n")
                    append_text(f"CSV:     {state.get('csv_path')}\n")
                    append_text(f"Summary: {state.get('summary_path')}\n")

                self.mpp_summary_var.set(f"Full MPP scan done. Outputs: {out_dir}")
                return

            win.after(100, poll_queue)

        threading.Thread(target=worker, daemon=True).start()
        win.after(100, poll_queue)

    # ------------------------
    # Preview + generation
    # ------------------------

    def build_preview_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        datasets = self.selected_datasets()
        pending_root = str(self._path(self.pending_root))

        for ds in datasets:
            for ex in sorted(self.selected_tile_extractors(), key=str.lower):
                ex = stamp_extractor_name(ex)
                cfg_path = pending_tile_config_path(
                    pending_root,
                    ds,
                    ex,
                    self.default_slide_mpp.get(),
                )
                status = "ready"

                if cfg_path.exists() and self.block_overwrite.get():
                    status = "pending exists"

                rows.append(
                    {
                        "kind": "tile",
                        "dataset": ds,
                        "extractor": ex,
                        "encoder": "",
                        "status": status,
                        "config_path": str(cfg_path),
                        "stage": "preprocessing",
                        "base_extractor": ex,
                    }
                )

            for base_ex, enc in self.selected_slide_pairs():
                base_ex = stamp_extractor_name(base_ex)
                allowed = is_slide_encoder_extractor_allowed(encoder=enc, extractor=base_ex)
                cfg_path = pending_slide_config_path(
                    pending_root,
                    ds,
                    base_ex,
                    enc,
                    self.default_slide_mpp.get(),
                )
                status = "ready"

                if not allowed:
                    status = "illegal combo"
                elif cfg_path.exists() and self.block_overwrite.get():
                    status = "pending exists"

                rows.append(
                    {
                        "kind": "slide",
                        "dataset": ds,
                        "extractor": base_ex,
                        "encoder": enc if enc != "eagle" else DEFAULT_EAGLE_OUTPUT_TAG,
                        "raw_encoder": enc,
                        "status": status,
                        "config_path": str(cfg_path),
                        "stage": "slide_encoding",
                        "base_extractor": base_ex,
                    }
                )

        return rows

    def refresh_preview(self):
        try:
            self._preview_rows = self.build_preview_rows()

            for iid in self.preview_tree.get_children():
                self.preview_tree.delete(iid)

            for r in self._preview_rows:
                self.preview_tree.insert(
                    "",
                    "end",
                    values=(
                        r["kind"],
                        r["dataset"],
                        r["extractor"],
                        r.get("encoder", ""),
                        r["status"],
                        r["config_path"],
                    ),
                )

            total = len(self._preview_rows)
            ready = sum(1 for r in self._preview_rows if r["status"] == "ready")
            tile = sum(
                1 for r in self._preview_rows
                if r["kind"] == "tile" and r["status"] == "ready"
            )
            slide = sum(
                1 for r in self._preview_rows
                if r["kind"] == "slide" and r["status"] == "ready"
            )

            self.summary_var.set(
                f"Ready: {ready} configs ({tile} tile, {slide} slide). "
                f"Blocked: {total - ready}. Total preview rows: {total}."
            )

        except Exception as e:
            self.summary_var.set(f"Preview error: {e}")

    def generate_configs(self):
        self.refresh_preview()

        rows = [r for r in self._preview_rows if r["status"] == "ready"]

        if not rows:
            messagebox.showerror("No ready configs", "No pending configs are ready to generate.")
            return

        if not messagebox.askyesno(
            "Generate pending configs",
            f"Generate {len(rows)} pending preprocessing/encoding configs?",
        ):
            return

        exp_root = str(self._path(self.experiments_root))
        data_root = str(self._path(self.data_root))
        cache_root = str(self._path(self.cache_root))
        pending_root = str(self._path(self.pending_root))

        created: list[str] = []
        failed: list[tuple[str, str]] = []

        first_cfg: str | None = None
        first_stage = "preprocess"

        for r in rows:
            try:
                if r["kind"] == "tile":
                    extractor = stamp_extractor_name(r["extractor"])

                    cfg = build_tile_preprocessing_config(
                        experiments_root_unc=exp_root,
                        data_root_unc=data_root,
                        cache_root_unc=cache_root,
                        dataset=r["dataset"],
                        extractor=extractor,
                        wsl_distro=self.wsl_distro.get(),
                        device=self.device.get(),
                        default_slide_mpp=float(self.default_slide_mpp.get()),
                        max_workers=int(self.max_workers.get()),
                        generate_hash=bool(self.preprocessing_generate_hash.get()),
                    )

                    out_path = pending_tile_config_path(
                        pending_root,
                        r["dataset"],
                        extractor,
                        self.default_slide_mpp.get(),
                    )
                    stage = "preprocess"

                else:
                    raw_encoder = r.get("raw_encoder", r.get("encoder", ""))
                    base_extractor = stamp_extractor_name(r["base_extractor"])

                    cfg = build_slide_encoding_config(
                        experiments_root_unc=exp_root,
                        dataset=r["dataset"],
                        base_extractor=base_extractor,
                        slide_encoder=raw_encoder,
                        wsl_distro=self.wsl_distro.get(),
                        device=self.device.get(),
                        generate_hash=bool(self.slide_generate_hash.get()),
                        default_slide_mpp=float(self.default_slide_mpp.get()),
                    )

                    out_path = pending_slide_config_path(
                        pending_root,
                        r["dataset"],
                        base_extractor,
                        raw_encoder,
                        self.default_slide_mpp.get(),
                    )
                    stage = "encode_slides"

                if out_path.exists() and self.block_overwrite.get():
                    continue

                save_yaml(str(out_path), cfg)
                created.append(str(out_path))

                if first_cfg is None:
                    first_cfg = str(out_path)
                    first_stage = stage

            except Exception as e:
                failed.append((str(r.get("config_path", "")), str(e)))

        runner = None

        try:
            runner = write_runner_script(pending_root)
        except Exception as e:
            failed.append(("runner script", str(e)))

        if first_cfg:
            self.cmd_var.set(build_stamp_command(first_cfg, self.wsl_distro.get(), first_stage))
        elif runner:
            self.cmd_var.set(f'bash "{win_wsl_unc_to_linux(str(runner), self.wsl_distro.get())}"')

        self.refresh_preview()

        lines = [f"Created configs: {len(created)}"]

        if len(created) <= 12:
            lines.extend([f"  + {p}" for p in created])

        if runner:
            lines.append(f"Runner script: {runner}")

        if failed:
            lines.append(f"Failed: {len(failed)}")
            for p, err in failed[:10]:
                lines.append(f"  ! {p}: {err}")

        messagebox.showinfo("Generate pending configs", "\n".join(lines))

    # ------------------------
    # Utilities
    # ------------------------

    def write_runner(self):
        try:
            out = write_runner_script(str(self._path(self.pending_root)))
            cmd = win_wsl_unc_to_linux(str(out), self.wsl_distro.get())

            self.cmd_var.set(f'bash "{cmd}"')

            messagebox.showinfo(
                "Runner script written",
                f"Wrote:\n{out}\n\nCommand copied to command box.",
            )

        except Exception as e:
            messagebox.showerror("Runner error", str(e))

    def open_pending_folder(self):
        try:
            p = self._path(self.pending_root)
            p.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["explorer.exe", str(p)])
        except Exception as e:
            messagebox.showerror("Open folder error", str(e))

    def copy_cmd(self):
        s = self.cmd_var.get().strip()

        if not s:
            return

        self.clipboard_clear()
        self.clipboard_append(s)
        self.update()

        messagebox.showinfo("Copied", "Command copied to clipboard.")

    def on_preview_select(self, _event=None):
        sel = self.preview_tree.selection()

        if not sel:
            return

        vals = self.preview_tree.item(sel[0], "values")

        if not vals or len(vals) < 6:
            return

        stage = "preprocess" if vals[0] == "tile" else "encode_slides"
        self.cmd_var.set(build_stamp_command(vals[5], self.wsl_distro.get(), stage))


if __name__ == "__main__":
    # Windows deps:
    #   pip install pyyaml openslide-python
    App().mainloop()
