from __future__ import annotations

import os
import subprocess
import re
import json
import hashlib
import itertools
from typing import Any, Optional
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path, PureWindowsPath

import yaml
import pandas as pd

from datetime import datetime

import shutil

# ------------------------
# EDIT THESE DEFAULTS ONCE
# ------------------------
DEFAULT_EXPERIMENTS_ROOT = r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\STAMP\.experiments"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TEMPLATE_YAML = str(SCRIPT_DIR / "template.yaml")
DEFAULT_N_SPLITS = 5

DEFAULT_WSL_DISTRO = "Ubuntu-22.04"
DEFAULT_BLOCK_OVERWRITE = True

DEFAULT_ENCODING_LEVEL = "tile"   # tile | slide | patient
DEFAULT_SLIDE_ENCODER = "none"    # none | cobra | eagle | gigapath | prism | titan
DEFAULT_PATIENT_ENCODER = "none"
DEFAULT_CV_STRATEGY = "kfold"
DEFAULT_EAGLE_AGG_EXTRACTOR = "virchow2"

SUPPORTED_ENCODERS = ["none", "chief", "titan", "gigapath", "cobra", "eagle", "madeleine", "prism"]

# Slide encoders exposed for slide-level modelling.
# CHIEF and MADELEINE are intentionally not exposed here because no universal
# legal extractor matrix is currently defined for them.
SUPPORTED_SLIDE_ENCODERS = [
    "none",
    "cobra",
    "eagle",
    "gigapath",
    "prism",
    "titan",
]

# Patient encoders are left as the broader list for now.
SUPPORTED_PATIENT_ENCODERS = SUPPORTED_ENCODERS

SUPPORTED_LEVELS = ["tile", "slide", "patient"]

# Data roots (UNC, because this GUI runs on Windows but points into WSL)
DEFAULT_DATA_ROOT_UNC = r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\data"
DEFAULT_CACHE_ROOT_UNC = r"\\wsl.localhost\Ubuntu-22.04\home\nrm307\pathology_pipelines\STAMP\.cache"

METRICS_CACHE_VERSION = 5
METRICS_CACHE_FILENAME = "stamp_experiment_metrics_cache.json"

# Extractor list from STAMP getting-started (plus your commonly used default).
STAMP_EXTRACTORS = sorted([
    "ctranspath",
    "chief_ctranspath",
    "DinoBloom",
    "CONCH",
    "conch1_5",
    "UNI",
    "UNI2",
    "Virchow",
    "virchow2",
    "Gigapath",
    "H-optimus-0",
    "H-optimus-1",
    "mSTAR",
    "MUSK",
    "PLIP",
    "TICON",
], key=str.lower)

# ------------------------
# Universal slide encoder / extractor compatibility
# ------------------------
# These are universal architecture constraints, not dataset-specific rules.
# Dataset-specific availability is still checked separately by feature_dir_has_features().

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

UNIVERSAL_SLIDE_ENCODER_ALLOWED_EXTRACTORS: dict[str, set[str]] = {
    "titan": {"conch1_5"},
    "gigapath": {"gigapath"},
    "cobra": {"conch", "virchow2", "h-optimus-0"},
    "eagle": {"ctranspath", "chief-ctranspath"},
    "prism": {"virchow-full"},
}

SLIDE_ENCODER_NOTES: dict[str, str] = {
    "titan": "requires conch1_5",
    "gigapath": "requires gigapath",
    "cobra": "requires conch, virchow2, or h-optimus-0",
    "eagle": f"requires ctranspath/chief-ctranspath + {DEFAULT_EAGLE_AGG_EXTRACTOR}",
    "prism": "requires virchow-full",
    "chief": "not currently supported as a universal slide encoder rule",
    "madeleine": "not currently supported as a universal slide encoder rule",
}

# ------------------------
# Advanced-config HPO profiles
# ------------------------
# These are intentionally profile-based, small, and architecture-specific.
# ViT profiles only touch max_lr, bag_size, vit.dropout, and vit.n_layers.
# MLP profiles only touch max_lr, mlp.dropout, mlp.num_layers, and mlp.dim_hidden.
DEFAULT_HPARAM_GRID = False

VIT_HPARAM_PROFILES: dict[str, dict[str, Any]] = {
    "default": {
        "max_lr": 1e-4,
        "bag_size": 512,
        "vit": {"dropout": 0.25, "n_layers": 2},
    },
    "lower_lr": {
        "max_lr": 3e-5,
        "bag_size": 512,
        "vit": {"dropout": 0.25, "n_layers": 2},
    },
    "regularized": {
        "max_lr": 1e-4,
        "bag_size": 512,
        "vit": {"dropout": 0.4, "n_layers": 2},
    },
    "small_bag": {
        "max_lr": 1e-4,
        "bag_size": 256,
        "vit": {"dropout": 0.25, "n_layers": 2},
    },
    "shallower": {
        "max_lr": 1e-4,
        "bag_size": 512,
        "vit": {"dropout": 0.25, "n_layers": 1},
    },
}

MLP_HPARAM_PROFILES: dict[str, dict[str, Any]] = {
    "default": {
        "max_lr": 1e-4,
        "mlp": {"dropout": 0.25, "num_layers": 2, "dim_hidden": 512},
    },
    "lower_lr": {
        "max_lr": 3e-5,
        "mlp": {"dropout": 0.25, "num_layers": 2, "dim_hidden": 512},
    },
    "regularized": {
        "max_lr": 1e-4,
        "mlp": {"dropout": 0.4, "num_layers": 2, "dim_hidden": 512},
    },
    "smaller": {
        "max_lr": 1e-4,
        "mlp": {"dropout": 0.25, "num_layers": 2, "dim_hidden": 256},
    },
    "shallow": {
        "max_lr": 1e-4,
        "mlp": {"dropout": 0.25, "num_layers": 1, "dim_hidden": 512},
    },
}

DEFAULT_SELECTED_VIT_HPARAM_PROFILES = {"default", "lower_lr", "regularized"}
DEFAULT_SELECTED_MLP_HPARAM_PROFILES = {"default", "lower_lr", "regularized"}

# ------------------------
# Helpers
# ------------------------

def load_yaml(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Template YAML not found:\n{path}\n\n"
            f"Put a 'template.yaml' next to this script or use the Browse button."
        )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_yaml(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

def get_metrics_cache_path(experiments_root: Path) -> Path:
    return experiments_root / METRICS_CACHE_FILENAME


def make_empty_metrics_cache() -> dict[str, Any]:
    return {
        "version": METRICS_CACHE_VERSION,
        "last_full_scan": "",
        "last_smart_scan": "",
        "completed_rows": [],
        "incomplete_rows": [],
    }


def load_metrics_cache(experiments_root: Path) -> dict[str, Any]:
    cache_path = get_metrics_cache_path(experiments_root)

    if not cache_path.exists():
        return make_empty_metrics_cache()

    try:
        with cache_path.open("r", encoding="utf-8") as f:
            obj = json.load(f)

        if not isinstance(obj, dict):
            return make_empty_metrics_cache()

        if obj.get("version") != METRICS_CACHE_VERSION:
            return make_empty_metrics_cache()

        obj.setdefault("completed_rows", [])
        obj.setdefault("incomplete_rows", [])
        obj.setdefault("last_full_scan", "")
        obj.setdefault("last_smart_scan", "")

        return obj

    except Exception:
        return make_empty_metrics_cache()


def save_metrics_cache(experiments_root: Path, cache: dict[str, Any]) -> None:
    cache_path = get_metrics_cache_path(experiments_root)
    cache["version"] = METRICS_CACHE_VERSION

    tmp_path = cache_path.with_suffix(".tmp")

    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)

    tmp_path.replace(cache_path)


def remove_cached_run(cache: dict[str, Any], run_dir: str) -> None:
    run_dir = str(Path(run_dir))

    cache["completed_rows"] = [
        r for r in cache.get("completed_rows", [])
        if str(r.get("run_dir", "")) != run_dir
    ]

    cache["incomplete_rows"] = [
        r for r in cache.get("incomplete_rows", [])
        if str(r.get("run_dir", "")) != run_dir
    ]


def add_incomplete_to_cache(
    cache: dict[str, Any],
    config_yaml: Path,
) -> None:
    row = build_incomplete_row_from_config(config_yaml)
    run_dir = str(config_yaml.parent)

    remove_cached_run(cache, run_dir)
    cache.setdefault("incomplete_rows", []).append(row)


def apply_completed_row_to_cache(
    cache: dict[str, Any],
    row: dict[str, Any],
) -> None:
    run_dir = str(row.get("run_dir", ""))

    if not run_dir:
        return

    remove_cached_run(cache, run_dir)
    cache.setdefault("completed_rows", []).append(row)

def _cache_path_key(path_str: str) -> str:
    """
    Stable key for cache path comparisons.
    Normalizes extended UNC/non-extended UNC differences.
    """
    try:
        return str(Path(to_extended_unc(str(path_str).strip())))
    except Exception:
        return str(path_str).strip()


def cache_completed_rows_by_csv(cache: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Return cached completed metric rows keyed by normalized csv_path.
    Only keeps rows whose csv_path still exists.
    """
    out: dict[str, dict[str, Any]] = {}

    for row in cache.get("completed_rows", []):
        if not isinstance(row, dict):
            continue

        csv_path = str(row.get("csv_path", "")).strip()
        if not csv_path:
            continue

        try:
            p = Path(to_extended_unc(csv_path))
            if p.exists():
                out[_cache_path_key(csv_path)] = row
        except Exception:
            continue

    return out


def cache_incomplete_rows_by_config(cache: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Return cached incomplete rows keyed by normalized config_path.
    Only keeps rows whose config_path still exists.
    """
    out: dict[str, dict[str, Any]] = {}

    for row in cache.get("incomplete_rows", []):
        if not isinstance(row, dict):
            continue

        cfg_path = str(row.get("config_path", "")).strip()
        if not cfg_path:
            continue

        try:
            p = Path(to_extended_unc(cfg_path))
            if p.exists():
                out[_cache_path_key(cfg_path)] = row
        except Exception:
            continue

    return out

def build_pred_csvs(crossval_out_dir_linux: str, n_splits: int) -> list[str]:
    return [f"{crossval_out_dir_linux}/split-{i}/patient-preds.csv" for i in range(n_splits)]

def win_wsl_unc_to_linux(p: str, distro: str) -> str:
    if not p:
        return p
    p = p.strip()

    if p.startswith("\\\\?\\UNC\\"):
        p = "\\\\" + p[len("\\\\?\\UNC\\"):]

    if p.startswith("/"):
        return p

    prefix = f"\\\\wsl.localhost\\{distro}\\"
    if p.lower().startswith(prefix.lower()):
        tail = p[len(prefix):].lstrip("\\/")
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

def build_stamp_command(config_yaml_unc: str, wsl_distro: str, subcommand: str = "crossval") -> str:
    cfg_linux = win_wsl_unc_to_linux(config_yaml_unc, wsl_distro)
    return f'stamp --config "{cfg_linux}" {subcommand}'

def sanitize_experiment_component(s: str) -> str:
    """
    Only used for *non-dataset* components that we create (target keys, cv labels, etc.).
    Dataset names are used EXACTLY (no sanitization).
    """
    s = (s or "").strip()
    s = s.replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s

def to_extended_unc(p: str) -> str:
    if not p:
        return p
    p = p.strip()
    if p.startswith("\\\\?\\"):
        return p
    if p.startswith("\\\\"):
        return "\\\\?\\UNC\\" + p.lstrip("\\")
    return p

def from_extended_unc(p: str) -> str:
    r"""
    Convert Python extended UNC paths back to Explorer-friendly paths.

    \\?\UNC\server\share\path -> \\server\share\path
    \\?\C:\path               -> C:\path
    """
    if not p:
        return p

    p = str(p).strip()

    if p.startswith("\\\\?\\UNC\\"):
        return "\\\\" + p[len("\\\\?\\UNC\\"):]

    if p.startswith("\\\\?\\"):
        return p[len("\\\\?\\"):]

    return p

def _short_hash(s: str, n: int = 8) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]

def _stable_json(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:
        return str(obj)

def get_model_name(cfg: dict) -> str:
    adv = cfg.get("advanced_config", {}) or {}
    name = str(adv.get("model_name", "model")).strip() or "model"
    return sanitize_experiment_component(name)

def apply_hyperparam_profile(
    cfg: dict,
    *,
    encoding_level: str,
    profile_name: str,
    profile_patch: Optional[dict[str, Any]],
) -> dict:
    """
    Applies only the critical, architecture-specific advanced_config knobs.

    tile:
      - advanced_config.model_name = vit
      - advanced_config.max_lr
      - advanced_config.bag_size
      - advanced_config.model_params.vit.dropout
      - advanced_config.model_params.vit.n_layers

    slide/patient:
      - advanced_config.model_name = mlp
      - advanced_config.max_lr
      - advanced_config.model_params.mlp.dropout
      - advanced_config.model_params.mlp.num_layers
      - advanced_config.model_params.mlp.dim_hidden

    No ViT-only parameter is applied to MLP, and no MLP-only parameter is applied to ViT.
    """
    if not profile_patch:
        return cfg

    level = encoding_level if encoding_level in SUPPORTED_LEVELS else "tile"
    hp_name = sanitize_experiment_component(profile_name or "default") or "default"

    adv = cfg.setdefault("advanced_config", {})
    mp = adv.setdefault("model_params", {})

    if level == "tile":
        adv["model_name"] = "vit"
        adv["hyperparam_profile"] = hp_name

        if "max_lr" in profile_patch:
            adv["max_lr"] = profile_patch["max_lr"]
        if "bag_size" in profile_patch:
            adv["bag_size"] = profile_patch["bag_size"]

        vit = mp.setdefault("vit", {})
        vit_patch = profile_patch.get("vit", {}) or {}
        for key in ["dropout", "n_layers"]:
            if key in vit_patch:
                vit[key] = vit_patch[key]

    elif level in ("slide", "patient"):
        adv["model_name"] = "mlp"
        adv["hyperparam_profile"] = hp_name

        if "max_lr" in profile_patch:
            adv["max_lr"] = profile_patch["max_lr"]

        mlp = mp.setdefault("mlp", {})
        mlp_patch = profile_patch.get("mlp", {}) or {}
        for key in ["dropout", "num_layers", "dim_hidden"]:
            if key in mlp_patch:
                mlp[key] = mlp_patch[key]

    return cfg

def build_run_id(
    cfg: dict,
    *,
    n_splits: int,
    cv_strategy: str,
    encoding_level: str,
    slide_encoder: str,
    patient_encoder: str,
) -> str:
    adv = cfg.get("advanced_config", {}) or {}
    model_name = str(adv.get("model_name", "model")).strip()

    seed = adv.get("seed", None)
    bs = adv.get("batch_size", None)
    bag = adv.get("bag_size", None)
    lr = adv.get("max_lr", None)
    patience = adv.get("patience", None)
    max_epochs = adv.get("max_epochs", None)
    hp_profile = adv.get("hyperparam_profile", None)

    do = None
    mp = adv.get("model_params", {}) or {}
    if isinstance(mp, dict) and model_name in mp and isinstance(mp[model_name], dict):
        do = mp[model_name].get("dropout", None)

    parts: list[str] = [
        sanitize_experiment_component(cv_strategy) or "cv",
        f"cv{int(n_splits)}",
        f"lvl{sanitize_experiment_component(encoding_level) or 'tile'}",
    ]

    if encoding_level == "slide" and slide_encoder and slide_encoder != "none":
        parts.append(f"se{sanitize_experiment_component(slide_encoder)}")
    if encoding_level == "patient" and patient_encoder and patient_encoder != "none":
        parts.append(f"pe{sanitize_experiment_component(patient_encoder)}")

    if seed is not None: parts.append(f"seed{seed}")
    if bs is not None: parts.append(f"bs{bs}")
    if bag is not None: parts.append(f"bag{bag}")

    if lr is not None:
        try:
            lr_f = float(lr)
            parts.append(f"lr{lr_f:.0e}".replace("+", ""))
        except Exception:
            parts.append(f"lr{lr}")

    if patience is not None: parts.append(f"pat{patience}")
    if max_epochs is not None: parts.append(f"ep{max_epochs}")

    if do is not None:
        try:
            do_f = float(do)
            parts.append(f"do{do_f:.2f}".rstrip("0").rstrip("."))
        except Exception:
            parts.append(f"do{do}")

    if hp_profile:
        parts.append(f"hp{sanitize_experiment_component(str(hp_profile)) or 'default'}")

    mp_hash = _short_hash(_stable_json(mp), 6) if mp else "nomp00"
    base = "_".join(str(p) for p in parts)
    return f"{base}_mp{mp_hash}_{_short_hash(base + mp_hash, 6)}"

def derive_slide_encoding_hashed_dir_unc(
    experiments_root_unc: str,
    dataset: str,
    base_extractor: str,
    encoder_output_tag: str,
    encoder_name: str,
) -> str:
    """
    Returns the hashed child dir that STAMP writes for slide encoders, e.g.
    .../.slide_encodings/eagle_plus_virchow2/eagle-slide-1d3e16d2
    """
    base = Path(derive_feature_dir_unc(experiments_root_unc, dataset, base_extractor))
    return str(base / ".slide_encodings" / encoder_output_tag / f"{encoder_name}-slide-1d3e16d2")

def derive_feature_dir_unc(experiments_root_unc: str, dataset: str, extractor: str) -> str:
    """
    STAMP doubled extractor layout:
        .../.preprocessing/<dataset>/<extractor>/<extractor>

    Use canonical folder names because WSL/Linux paths are case-sensitive.
    For example:
        CONCH     -> conch/conch
        Gigapath  -> gigapath/gigapath
        H-optimus-0 -> h-optimus-0/h-optimus-0
    """
    extractor = canonical_extractor_name((extractor or "").strip())
    return str(Path(experiments_root_unc) / ".preprocessing" / dataset / extractor / extractor)

def feature_dir_has_features(feature_dir: Path) -> bool:
    try:
        if not feature_dir.exists() or not feature_dir.is_dir():
            return False
        for _p in feature_dir.rglob("*.h5"):
            return True
        return False
    except Exception:
        return False
    
# ------------------------
# One-vs-all derived datasets
# ------------------------

DERIVED_DATASET_META_FILENAME = "derived_dataset.json"


def safe_dataset_component(s: str) -> str:
    """
    Safe component for derived dataset folder names and generated target labels.
    Dataset source names themselves are still otherwise used exactly.
    """
    s = str(s or "").strip()
    s = s.replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "value"


def get_derived_dataset_meta(data_root_unc: str, dataset: str) -> dict[str, Any] | None:
    """
    Returns metadata if this dataset was generated by this GUI as a derived dataset.
    """
    try:
        p = Path(to_extended_unc(data_root_unc)) / dataset / DERIVED_DATASET_META_FILENAME
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def get_feature_source_dataset(data_root_unc: str, dataset: str) -> str:
    """
    Derived one-vs-all datasets reuse the original dataset's preprocessed features.
    Clinical labels come from the derived data folder, but .h5 features come from derived_from.
    """
    meta = get_derived_dataset_meta(data_root_unc, dataset)
    if meta:
        src = str(meta.get("derived_from", "")).strip()
        if src:
            return src
    return dataset


def summarize_one_vs_all_column(df: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")

    raw = df[column]
    cleaned = raw.dropna().astype(str).map(str.strip)
    cleaned = cleaned[cleaned != ""]

    counts = cleaned.value_counts()
    n_unique = int(counts.shape[0])
    n_missing = int(len(raw) - len(cleaned))
    is_numeric = pd.api.types.is_numeric_dtype(raw)

    warnings: list[str] = []

    if n_unique < 2:
        warnings.append("BLOCK: column has fewer than two non-empty values.")
    if n_unique > 20:
        warnings.append("WARN: column has many unique values; it may not be categorical.")
    if is_numeric and n_unique > 10:
        warnings.append("WARN: numeric column with many unique values; consider binning first.")

    small_classes = {str(k): int(v) for k, v in counts.items() if int(v) < 5}
    if small_classes:
        warnings.append(f"WARN: small class counts detected: {small_classes}")

    return {
        "n_rows": int(len(raw)),
        "n_non_missing": int(len(cleaned)),
        "n_missing": n_missing,
        "n_unique": n_unique,
        "is_numeric": bool(is_numeric),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "warnings": warnings,
    }


def build_one_vs_all_dataset_name(source_dataset: str, column: str, positive_value: str) -> str:
    return (
        f"{source_dataset}__All_vs__"
        f"{safe_dataset_component(column)}__"
        f"{safe_dataset_component(positive_value)}"
    )


def create_one_vs_all_dataset(
    *,
    data_root_unc: str,
    source_dataset: str,
    column: str,
    positive_value: str,
    negative_label: str = "__OTHER__",
) -> Path:
    """
    Creates a derived data/<dataset> folder:
      - clinical_for_stamp.csv is copied and gets a new binary label column
      - slides_for_stamp.csv is copied unchanged
      - targets.json is regenerated for the new binary target
      - encoder_compatibility.json is NOT copied; universal encoder rules are used
      - derived_dataset.json records source metadata
      - WSIs are NOT copied
      - existing output folders are NEVER overwritten
    """
    data_root = Path(to_extended_unc(data_root_unc))
    source_dir = data_root / source_dataset

    if not source_dir.exists():
        raise FileNotFoundError(f"Source dataset folder not found: {source_dir}")

    clinical_path = source_dir / "clinical_for_stamp.csv"
    slides_path = source_dir / "slides_for_stamp.csv"

    if not clinical_path.exists():
        raise FileNotFoundError(f"Missing clinical_for_stamp.csv: {clinical_path}")
    if not slides_path.exists():
        raise FileNotFoundError(f"Missing slides_for_stamp.csv: {slides_path}")

    df = pd.read_csv(clinical_path)

    if column not in df.columns:
        raise KeyError(f"Column not found in clinical_for_stamp.csv: {column}")

    positive_value = str(positive_value).strip()
    if not positive_value:
        raise ValueError("Positive value is empty.")

    out_dataset = build_one_vs_all_dataset_name(source_dataset, column, positive_value)
    out_dir = data_root / out_dataset

    if out_dir.exists():
        raise FileExistsError(f"Output dataset already exists, refusing overwrite: {out_dir}")

    s = df[column]
    valid_mask = s.notna() & (s.astype(str).map(str.strip) != "")
    df = df.loc[valid_mask].copy()

    s_clean = df[column].astype(str).map(str.strip)

    if negative_label in set(s_clean.unique()) and positive_value != negative_label:
        raise ValueError(
            f"The negative label '{negative_label}' already exists as a real value in column '{column}'. "
            f"Use a different negative label."
        )

    positive_count = int((s_clean == positive_value).sum())
    negative_count = int((s_clean != positive_value).sum())

    if positive_count < 1:
        raise ValueError(f"No rows found for positive value '{positive_value}' in column '{column}'.")
    if negative_count < 1:
        raise ValueError(f"No negative rows found for one-vs-all value '{positive_value}'.")

    new_label = (
        f"{safe_dataset_component(column)}_"
        f"{safe_dataset_component(positive_value)}_vs_OTHER"
    )

    df[new_label] = s_clean.where(s_clean == positive_value, negative_label)

    out_dir.mkdir(parents=True, exist_ok=False)

    df.to_csv(out_dir / "clinical_for_stamp.csv", index=False)
    shutil.copy2(slides_path, out_dir / "slides_for_stamp.csv")

    targets = {
        new_label: {
            "task": "classification",
            "label": new_label,
            "categories": [negative_label, positive_value],
            "true_class": positive_value,
        }
    }

    with (out_dir / "targets.json").open("w", encoding="utf-8") as f:
        json.dump(targets, f, indent=2)

    meta = {
        "derived": True,
        "derivation": "one_vs_all",
        "derived_from": source_dataset,
        "source_column": column,
        "positive_value": positive_value,
        "negative_label": negative_label,
        "target_label": new_label,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    with (out_dir / DERIVED_DATASET_META_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_dir


# ------------------------
# Dataset discovery (NO HEURISTICS: exact folder mapping)
# ------------------------

class DatasetAssets:
    def __init__(
        self,
        *,
        data_dir_unc: Optional[str] = None,
        preprocessing_dir_unc: Optional[str] = None,
        clini_table_unc: Optional[str] = None,
        slide_table_unc: Optional[str] = None,
        wsi_dir_unc: Optional[str] = None,
        cache_dir_unc: Optional[str] = None,
        targets_path_unc: Optional[str] = None,
        encoder_compatibility_path_unc: Optional[str] = None,
        note: str = "",
    ):
        self.data_dir_unc = data_dir_unc
        self.preprocessing_dir_unc = preprocessing_dir_unc
        self.clini_table_unc = clini_table_unc
        self.slide_table_unc = slide_table_unc
        self.wsi_dir_unc = wsi_dir_unc
        self.cache_dir_unc = cache_dir_unc
        self.targets_path_unc = targets_path_unc
        self.encoder_compatibility_path_unc = encoder_compatibility_path_unc
        self.note = note   

def discover_dataset_assets(
    *,
    dataset: str,
    experiments_root_unc: str,
    data_root_unc: str,
    cache_root_unc: str,
) -> DatasetAssets:
    """
    Deterministic mapping (no searching):

      data_dir    = <data_root>/<dataset>
      clini_table = <data_dir>/clinical_for_stamp.csv
      slide_table = <data_dir>/slides_for_stamp.csv
      wsi_dir     = <data_dir>/WSIs
      cache_dir   = <cache_root>/<dataset>
      preprocess  = <experiments_root>/.preprocessing/<dataset>
      targets     = <data_dir>/targets.json
      compat      = <data_dir>/encoder_compatibility.json   (optional)
    """
    dataset = (dataset or "").strip()
    if not dataset:
        return DatasetAssets(note="No dataset selected.")

    data_root = Path(to_extended_unc(data_root_unc))
    cache_root = Path(to_extended_unc(cache_root_unc))
    exp_root = Path(to_extended_unc(experiments_root_unc))

    data_dir = data_root / dataset

    feature_source_dataset = get_feature_source_dataset(data_root_unc, dataset)

    cache_dir = cache_root / feature_source_dataset
    preproc_dir = exp_root / ".preprocessing" / feature_source_dataset

    clini = data_dir / "clinical_for_stamp.csv"
    slides = data_dir / "slides_for_stamp.csv"
    wsi_dir = data_dir / "WSIs"

    # Derived one-vs-all datasets do not copy WSIs; fall back to source dataset WSIs.
    if not wsi_dir.exists() and feature_source_dataset != dataset:
        source_wsi_dir = data_root / feature_source_dataset / "WSIs"
        if source_wsi_dir.exists():
            wsi_dir = source_wsi_dir

    targets_json = data_dir / "targets.json"
    compat_json = data_dir / "encoder_compatibility.json"

    note_bits = []
    if not data_dir.exists(): note_bits.append(f"data dir missing: {data_dir}")
    if not cache_dir.exists(): note_bits.append(f"cache dir missing: {cache_dir}")
    if not preproc_dir.exists(): note_bits.append(f"preprocessing dir missing: {preproc_dir}")
    if feature_source_dataset != dataset:
        note_bits.append(f"derived dataset: using features from {feature_source_dataset}")
    if not clini.exists(): note_bits.append("clinical_for_stamp.csv missing")
    if not slides.exists(): note_bits.append("slides_for_stamp.csv missing")
    if not wsi_dir.exists(): note_bits.append("WSIs dir missing (preprocessing may fail)")
    if not targets_json.exists(): note_bits.append("targets.json missing (REQUIRED)")
    if not compat_json.exists():
        note_bits.append("encoder_compatibility.json missing (optional: universal encoder rules still enforced)")

    return DatasetAssets(
        data_dir_unc=str(data_dir),
        preprocessing_dir_unc=str(preproc_dir),
        clini_table_unc=str(clini) if clini.exists() else None,
        slide_table_unc=str(slides) if slides.exists() else None,
        wsi_dir_unc=str(wsi_dir) if wsi_dir.exists() else None,
        cache_dir_unc=str(cache_dir) if cache_dir.exists() else None,
        targets_path_unc=str(targets_json) if targets_json.exists() else None,
        encoder_compatibility_path_unc=str(compat_json) if compat_json.exists() else None,
        note="; ".join(note_bits),
    )

def load_targets_json_required(path_unc: str) -> dict:
    """
    HARD REQUIREMENT.

    targets.json must contain a dict shaped like:
      {
        "target_key": {
          "task": "classification"|"regression",
          "label": "<column name>",
          "categories": [...],        # required if classification
          "true_class": "<name>"      # required if classification
        },
        ...
      }
    """
    p = Path(to_extended_unc(path_unc))
    if not p.exists():
        raise FileNotFoundError(f"targets.json not found: {p}")

    if p.suffix.lower() != ".json":
        raise ValueError(f"Targets file must be JSON: {p.name}")

    with open(p, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if not isinstance(obj, dict) or not obj:
        raise ValueError("targets.json must be a non-empty JSON object (dict).")

    # minimal schema validation
    for k, spec in obj.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("targets.json contains an invalid target key (must be non-empty string).")
        if not isinstance(spec, dict):
            raise ValueError(f"Target '{k}' must map to an object/dict.")
        task = spec.get("task")
        label = spec.get("label")
        if task not in ("classification", "regression"):
            raise ValueError(f"Target '{k}': task must be 'classification' or 'regression'.")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Target '{k}': label must be a non-empty string.")
        if task == "classification":
            cats = spec.get("categories")
            tc = spec.get("true_class")
            if not isinstance(cats, list) or len(cats) < 2 or not all(isinstance(x, (str, int, float)) for x in cats):
                raise ValueError(f"Target '{k}': categories must be a list with >=2 items.")
            if not isinstance(tc, (str, int, float)):
                raise ValueError(f"Target '{k}': true_class is required for classification.")

    return obj

def load_encoder_compatibility_json(path_unc: str) -> dict:
    """
    Optional dataset-level compatibility file.

    Expected shape:
    {
      "slide_encoder_allowed_extractors": {
        "cobra": ["conch", "h-optimus-0", "virchow2"],
        "eagle": ["ctranspath"]
      },
      "patient_encoder_allowed_extractors": {
        ...
      }
    }
    """
    p = Path(to_extended_unc(path_unc))
    if not p.exists():
        raise FileNotFoundError(f"encoder_compatibility.json not found: {p}")

    if p.suffix.lower() != ".json":
        raise ValueError(f"Compatibility file must be JSON: {p.name}")

    with open(p, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if not isinstance(obj, dict):
        raise ValueError("encoder_compatibility.json must be a JSON object.")

    for top_key in ["slide_encoder_allowed_extractors", "patient_encoder_allowed_extractors"]:
        section = obj.get(top_key, {})
        if section is None:
            section = {}
            obj[top_key] = section
        if not isinstance(section, dict):
            raise ValueError(f"'{top_key}' must be an object mapping encoder -> list of extractors.")

        for enc, extractors in section.items():
            if not isinstance(enc, str) or not enc.strip():
                raise ValueError(f"'{top_key}' contains an invalid encoder key.")
            if not isinstance(extractors, list) or not all(isinstance(x, str) and x.strip() for x in extractors):
                raise ValueError(
                    f"'{top_key}.{enc}' must be a list of non-empty extractor names."
                )

    return obj


def _norm_name(s: str) -> str:
    return (s or "").strip().lower()

def canonical_extractor_name(extractor: str) -> str:
    raw = (extractor or "").strip()

    if raw in STAMP_EXTRACTOR_NAME_MAP:
        return STAMP_EXTRACTOR_NAME_MAP[raw]

    low = raw.lower()
    if low in STAMP_EXTRACTOR_NAME_MAP:
        return STAMP_EXTRACTOR_NAME_MAP[low]

    low_dash = low.replace("_", "-")
    if low_dash in STAMP_EXTRACTOR_NAME_MAP:
        return STAMP_EXTRACTOR_NAME_MAP[low_dash]

    return low_dash


def slide_encoder_note(encoder: str) -> str:
    return SLIDE_ENCODER_NOTES.get(_norm_name(encoder), "")

def is_encoder_extractor_allowed(
    compatibility: Optional[dict],
    *,
    level: str,
    encoder: str,
    extractor: str,
) -> bool:
    """
    Rules:
    - tile level is always allowed
    - slide/patient with encoder='none' is not a valid encoded experiment
    - slide encoder compatibility is universal and hardcoded
    - optional dataset compatibility JSON can only further restrict, not loosen, universal slide rules
    - patient encoder compatibility remains JSON-driven if provided
    """
    level_n = _norm_name(level)
    encoder_n = _norm_name(encoder)
    extractor_c = canonical_extractor_name(extractor)

    if level_n == "tile":
        return True

    if encoder_n == "none":
        return False

    if level_n == "slide":
        universal_allowed = UNIVERSAL_SLIDE_ENCODER_ALLOWED_EXTRACTORS.get(encoder_n, set())

        if extractor_c not in universal_allowed:
            return False

        # Optional dataset JSON can further restrict legal universal pairs.
        if compatibility is not None:
            allowed_map = compatibility.get("slide_encoder_allowed_extractors", {}) or {}
            dataset_allowed = allowed_map.get(encoder_n)

            if dataset_allowed is not None:
                dataset_allowed_norm = {canonical_extractor_name(x) for x in dataset_allowed}
                return extractor_c in dataset_allowed_norm

        return True

    if level_n == "patient":
        # Keep patient encoders permissive unless you later define a real universal patient matrix.
        if compatibility is None:
            return True

        allowed_map = compatibility.get("patient_encoder_allowed_extractors", {}) or {}
        allowed_extractors = allowed_map.get(encoder_n)

        if allowed_extractors is None:
            return False

        allowed_norm = {canonical_extractor_name(x) for x in allowed_extractors}
        return extractor_c in allowed_norm

    return False

# ------------------------
# YAML update
# ------------------------

def update_config(
    cfg: dict,
    *,
    experiments_root_unc: str,
    dataset: str,
    feature_dataset: Optional[str] = None,
    extractor: str,
    target_key: str,
    targets: dict,
    n_splits: int,
    wsl_distro: str,
    encoding_level: str,
    slide_encoder: str,
    patient_encoder: str,
    cv_strategy: str,
    assets: DatasetAssets,
    hyperparam_profile_name: str = "",
    hyperparam_profile_patch: Optional[dict[str, Any]] = None,
) -> dict:
    if target_key not in targets:
        raise KeyError(f"Target '{target_key}' not found in targets.json for this dataset.")
    spec = targets[target_key]

    encoding_level = encoding_level if encoding_level in SUPPORTED_LEVELS else "tile"
    slide_encoder = slide_encoder if slide_encoder in SUPPORTED_SLIDE_ENCODERS else "none"
    patient_encoder = patient_encoder if patient_encoder in SUPPORTED_PATIENT_ENCODERS else "none"
    cv_strategy = sanitize_experiment_component(cv_strategy) or "kfold"

    dataset = (dataset or "").strip() or "dataset"   # EXACT output/clinical dataset folder name
    feature_dataset = (feature_dataset or dataset).strip() or dataset
    extractor = canonical_extractor_name((extractor or "").strip() or "extractor")

    if not assets.clini_table_unc or not assets.slide_table_unc:
        raise FileNotFoundError("Dataset is missing clinical_for_stamp.csv and/or slides_for_stamp.csv.")

    # ------------------------
    # force downstream model for encoded features
    # ------------------------
    cfg.setdefault("advanced_config", {})
    cfg["advanced_config"].setdefault("model_params", {})

    if encoding_level in ("slide", "patient"):
        cfg["advanced_config"]["model_name"] = "mlp"

    cfg = apply_hyperparam_profile(
        cfg,
        encoding_level=encoding_level,
        profile_name=hyperparam_profile_name,
        profile_patch=hyperparam_profile_patch,
    )

    # ------------------------
    # base dirs
    # ------------------------
    preproc_root_win = str(Path(experiments_root_unc) / ".preprocessing" / feature_dataset)
    tile_feat_win = derive_feature_dir_unc(experiments_root_unc, feature_dataset, extractor)

    # Requested slide encoding output dir (parent dir STAMP writes into)
    slide_encoder_tag = sanitize_experiment_component(slide_encoder or "none")
    eagle_agg_extractor = DEFAULT_EAGLE_AGG_EXTRACTOR

    if slide_encoder == "eagle":
        # Eagle is dual-input in your setup:
        #   feat_dir     = selected extractor (e.g. ctranspath)
        #   agg_feat_dir = separate extractor (e.g. virchow2)
        slide_encoder_tag = sanitize_experiment_component(
            f"eagle_plus_{eagle_agg_extractor}"
        )

    slide_feat_base_win = (
        Path(tile_feat_win)
        / ".slide_encodings"
        / slide_encoder_tag
    )
    slide_feat_win = str(slide_feat_base_win)

    # STAMP writes slide encodings into a hashed child directory.
    # Keep slide_encoding.output_dir as the requested parent dir,
    # but point crossval.feature_dir at the actual hashed child.
    crossval_slide_feat_win = slide_feat_win
    if slide_encoder in {"titan", "cobra", "eagle", "gigapath", "madeleine", "prism", "chief"}:
        crossval_slide_feat_win = str(
            slide_feat_base_win / f"{slide_encoder}-slide-1d3e16d2"
        )

    # Extra Eagle aggregate feature source
    eagle_agg_feat_win = derive_feature_dir_unc(
        experiments_root_unc,
        feature_dataset,
        eagle_agg_extractor,
    )

    patient_feat_win = str(
        Path(tile_feat_win)
        / ".patient_encodings"
        / sanitize_experiment_component(patient_encoder or "none")
    )

    preproc_root_lin = win_wsl_unc_to_linux(preproc_root_win, wsl_distro)
    tile_feat_lin = win_wsl_unc_to_linux(tile_feat_win, wsl_distro)
    slide_feat_lin = win_wsl_unc_to_linux(slide_feat_win, wsl_distro)
    crossval_slide_feat_lin = win_wsl_unc_to_linux(crossval_slide_feat_win, wsl_distro)
    patient_feat_lin = win_wsl_unc_to_linux(patient_feat_win, wsl_distro)
    eagle_agg_feat_lin = win_wsl_unc_to_linux(eagle_agg_feat_win, wsl_distro)

    clini_table_lin = win_wsl_unc_to_linux(assets.clini_table_unc, wsl_distro)
    slide_table_lin = win_wsl_unc_to_linux(assets.slide_table_unc, wsl_distro)

    # ------------------------
    # preprocessing
    # ------------------------
    cfg.setdefault("preprocessing", {})
    cfg["preprocessing"]["extractor"] = extractor
    cfg["preprocessing"]["output_dir"] = preproc_root_lin
    if assets.wsi_dir_unc:
        cfg["preprocessing"]["wsi_dir"] = win_wsl_unc_to_linux(assets.wsi_dir_unc, wsl_distro)
    if assets.cache_dir_unc:
        cfg["preprocessing"]["cache_dir"] = win_wsl_unc_to_linux(assets.cache_dir_unc, wsl_distro)

    # ------------------------
    # run naming / output tree
    # ------------------------
    model_name = get_model_name(cfg)
    run_id = build_run_id(
        cfg,
        n_splits=int(n_splits),
        cv_strategy=cv_strategy,
        encoding_level=encoding_level,
        slide_encoder=slide_encoder,
        patient_encoder=patient_encoder,
    )

    lvl = sanitize_experiment_component(encoding_level)
    enc = "none"
    if encoding_level == "slide":
        if slide_encoder == "eagle":
            enc = sanitize_experiment_component(f"eagle_plus_{DEFAULT_EAGLE_AGG_EXTRACTOR}")
        else:
            enc = sanitize_experiment_component(slide_encoder or "none")
    elif encoding_level == "patient":
        enc = sanitize_experiment_component(patient_encoder or "none")

    run_root_win = (
        Path(experiments_root_unc)
        / dataset
        / sanitize_experiment_component(target_key)
        / extractor
        / lvl
        / enc
        / model_name
        / run_id
    )
    crossval_out_win = str(run_root_win / "cross_val_output")
    stats_out_win = str(run_root_win / "cross_val_output" / "statistics")

    crossval_out_lin = win_wsl_unc_to_linux(crossval_out_win, wsl_distro)
    stats_out_lin = win_wsl_unc_to_linux(stats_out_win, wsl_distro)

    # ------------------------
    # crossval
    # ------------------------
    cfg.setdefault("crossval", {})
    cfg["crossval"]["output_dir"] = crossval_out_lin
    cfg["crossval"]["clini_table"] = clini_table_lin
    cfg["crossval"]["slide_table"] = slide_table_lin
    cfg["crossval"]["task"] = spec["task"]
    cfg["crossval"]["ground_truth_label"] = spec["label"]
    cfg["crossval"]["n_splits"] = int(n_splits)

    # Crossval consumes whichever feature level is being modeled
    if encoding_level == "tile":
        cfg["crossval"]["feature_dir"] = tile_feat_lin
    elif encoding_level == "slide":
        cfg["crossval"]["feature_dir"] = crossval_slide_feat_lin
    elif encoding_level == "patient":
        cfg["crossval"]["feature_dir"] = patient_feat_lin
    else:
        cfg["crossval"]["feature_dir"] = tile_feat_lin

    if spec["task"] == "classification":
        cfg["crossval"]["categories"] = spec["categories"]
    else:
        cfg["crossval"].pop("categories", None)

    # ------------------------
    # statistics
    # ------------------------
    cfg.setdefault("statistics", {})
    cfg["statistics"]["output_dir"] = stats_out_lin
    cfg["statistics"]["task"] = spec["task"]
    cfg["statistics"]["ground_truth_label"] = spec["label"]
    cfg["statistics"]["pred_csvs"] = build_pred_csvs(crossval_out_lin, int(n_splits))

    if spec["task"] == "classification":
        cfg["statistics"]["true_class"] = spec["true_class"]
    else:
        cfg["statistics"].pop("true_class", None)

    # ------------------------
    # slide encoding
    # ------------------------
    if encoding_level == "slide":
        cfg.setdefault("slide_encoding", {})
        cfg["slide_encoding"]["encoder"] = slide_encoder
        cfg["slide_encoding"]["output_dir"] = slide_feat_lin
        cfg["slide_encoding"]["feat_dir"] = tile_feat_lin
        cfg["slide_encoding"]["device"] = "cuda"
        cfg["slide_encoding"]["generate_hash"] = True

        if slide_encoder == "eagle":
            cfg["slide_encoding"]["agg_feat_dir"] = eagle_agg_feat_lin
        else:
            cfg["slide_encoding"].pop("agg_feat_dir", None)
    else:
        cfg.pop("slide_encoding", None)

    # ------------------------
    # patient encoding
    # ------------------------
    if encoding_level == "patient":
        cfg.setdefault("patient_encoding", {})
        cfg["patient_encoding"]["encoder"] = patient_encoder
        cfg["patient_encoding"]["output_dir"] = patient_feat_lin
        cfg["patient_encoding"]["feat_dir"] = tile_feat_lin
        cfg["patient_encoding"]["slide_table"] = slide_table_lin
        cfg["patient_encoding"]["device"] = "cuda"
        cfg["patient_encoding"]["patient_label"] = cfg["crossval"].get("patient_label", "PATIENT")
        cfg["patient_encoding"]["filename_label"] = cfg["crossval"].get("filename_label", "FILENAME")
        cfg["patient_encoding"]["generate_hash"] = True
    else:
        cfg.pop("patient_encoding", None)

    return cfg


# ------------------------
# Metrics scanning (with filter metadata)
# ------------------------

def find_metrics_files(experiments_root: Path) -> list[Path]:
    pattern = re.compile(r".*_(categorical|regression)-stats_aggregated\.csv$", re.IGNORECASE)
    out: list[Path] = []

    root_str = str(experiments_root)
    if not os.path.exists(root_str):
        return out

    prune_dirs = {
        "lightning_logs",
        ".git",
        "__pycache__",
        ".preprocessing",
        ".cache",
        ".pending_preprocessing_configs",
    }

    for dirpath, dirnames, filenames in os.walk(root_str, topdown=True, onerror=lambda e: None):
        dirnames[:] = [d for d in dirnames if d not in prune_dirs]

        for fn in filenames:
            if pattern.match(fn):
                out.append(Path(dirpath) / fn)

    return sorted(out)

def infer_experiment_name(p: Path) -> str:
    try:
        parts = p.parts
        i = parts.index(".experiments")
        run_dir = Path(*parts[: i + 8])  # dataset..run_id = 7 after .experiments
        return str(Path(*run_dir.parts[i + 1 :]))
    except Exception:
        try:
            return p.parents[2].name
        except Exception:
            return p.parent.name

def parse_experiment_parts_from_metrics_path(metrics_csv: Path) -> dict:
    """
    Expected layout:
      .experiments/<dataset>/<target>/<extractor>/<level>/<encoder>/<model>/<run_id>/cross_val_output/statistics/<file>
    """
    out = {
        "dataset": "",
        "target_name": "",
        "extractor_name": "",
        "encoding_level_name": "",
        "encoder_name": "",
    }

    try:
        parts = metrics_csv.parts
        i = parts.index(".experiments")
        rel = parts[i + 1:]  # start after .experiments

        if len(rel) >= 5:
            out["dataset"] = rel[0]
            out["target_name"] = rel[1]
            out["extractor_name"] = rel[2]
            out["encoding_level_name"] = rel[3]
            out["encoder_name"] = rel[4]
    except Exception:
        pass

    return out

def load_metrics_summary(metrics_csv: Path) -> dict:
    name_lower = metrics_csv.name.lower()
    path_parts = parse_experiment_parts_from_metrics_path(metrics_csv)
    run_dir = str(metrics_csv.parents[2])

    true_class_for_target = None
    cfg_path = Path(run_dir) / "config.yaml"

    try:
        if cfg_path.exists():
            cfg_for_target = load_yaml(str(cfg_path))
            true_class_for_target = cfg_for_target.get("statistics", {}).get("true_class")
    except Exception:
        true_class_for_target = None

    pred_metrics = compute_crossval_prediction_metrics(
        Path(run_dir),
        positive_class=true_class_for_target,
    )

    def safe_float(x):
        try:
            if pd.isna(x):
                return None
            return float(x)
        except Exception:
            return None

    def col(df_: pd.DataFrame, metric: str, stat: str) -> str | None:
        c1 = f"{metric}__{stat}"
        if c1 in df_.columns:
            return c1
        c2 = f"{metric} {stat}"
        if c2 in df_.columns:
            return c2
        c3 = f"{metric}.{stat}"
        if c3 in df_.columns:
            return c3
        m = metric.lower()
        s = stat.lower()
        for c in df_.columns:
            cl = str(c).lower()
            if m in cl and s in cl:
                return c
        return None

    def summarize_series(vals: pd.Series) -> tuple[float | None, float | None, float | None]:
        vals = pd.to_numeric(vals, errors="coerce").dropna()
        if vals.empty:
            return None, None, None
        return float(vals.mean()), float(vals.min()), float(vals.max())

    def compute_f1_rank_fields(
        task: str,
        f1_avg_value: float | None,
        f1_min_value: float | None,
        f1_max_value: float | None,
    ) -> dict[str, Any]:
        """Return transparent model-selection fields for classification rows only."""
        if task != "classification":
            return {
                "rank_score": None,
                "f1_range": None,
                "f1_stability": "",
            }

        if not all(isinstance(v, (int, float)) for v in [f1_avg_value, f1_min_value, f1_max_value]):
            return {
                "rank_score": None,
                "f1_range": None,
                "f1_stability": "",
            }

        f1_range = float(f1_max_value - f1_min_value)
        rank_score = float(f1_avg_value - 0.5 * f1_range)

        if f1_range <= 0.10:
            stability = "stable"
        elif f1_range <= 0.20:
            stability = "moderate"
        else:
            stability = "unstable"

        return {
            "rank_score": rank_score,
            "f1_range": f1_range,
            "f1_stability": stability,
        }

    def infer_count_from_splits_json(metrics_csv: Path) -> float | None:
        try:
            crossval_dir = metrics_csv.parents[1]      # .../cross_val_output
            splits_json = crossval_dir / "splits.json"
            if not splits_json.exists():
                return None

            with open(splits_json, "r", encoding="utf-8") as f:
                obj = json.load(f)

            seen = set()
            for split in obj.get("splits", []):
                for pid in split.get("test_patients", []):
                    seen.add(str(pid))

            return float(len(seen)) if seen else None
        except Exception:
            return None

    if name_lower.endswith("_regression-stats_aggregated.csv"):
        df = pd.read_csv(metrics_csv, index_col=0)
        df.columns = [str(c).strip() for c in df.columns]

        def get_row_mean(row_name: str) -> float | None:
            if row_name not in df.index:
                return None
            if "mean" in df.columns:
                return safe_float(df.loc[row_name, "mean"])
            return safe_float(df.loc[row_name, df.columns[0]])

        r2 = get_row_mean("r2_score")
        rmse = get_row_mean("rmse")
        mae = get_row_mean("mae")
        cnt = infer_count_from_splits_json(metrics_csv)
        if cnt is None:
            cnt = get_row_mean("count")

        target = metrics_csv.name.split("_regression-stats_aggregated.csv")[0]
        experiment = infer_experiment_name(metrics_csv)

        return {
            "experiment": experiment,
            "target": target,
            "task": "regression",
            "class_info": "reg [r2 / rmse / mae]",
            "n_classes": 0,
            **compute_f1_rank_fields("regression", mae, mae, mae),
            "roc_avg": r2,   "roc_min": r2,   "roc_max": r2,
            "ap_avg": rmse,  "ap_min": rmse,  "ap_max": rmse,
            "f1_avg": mae,   "f1_min": mae,   "f1_max": mae,
            "count_total": cnt,
            "csv_path": str(metrics_csv),

            "run_dir": run_dir,
            "best_split": "",
            "best_checkpoint_path": "",
            "best_split_reason": "",

            # filter metadata
            "dataset": path_parts["dataset"],
            "target_name": path_parts["target_name"],
            "extractor_name": path_parts["extractor_name"],
            "encoding_level_name": path_parts["encoding_level_name"],
            "encoder_name": path_parts["encoder_name"],

            # prediction metrics from cross_val_output/split-*/patient-preds.csv
            "sensitivity_macro": pred_metrics.get("sensitivity_macro"),
            "specificity_macro": pred_metrics.get("specificity_macro"),
            "balanced_accuracy_macro": pred_metrics.get("balanced_accuracy_macro"),
            "precision_macro": pred_metrics.get("precision_macro"),
            "npv_macro": pred_metrics.get("npv_macro"),
            "accuracy": pred_metrics.get("accuracy"),
            "pred_count": pred_metrics.get("pred_count"),
            "pred_splits": pred_metrics.get("pred_splits"),
            "per_class_sens_spec": pred_metrics.get("per_class", {}),
            "per_class_sens_spec_display": compact_per_class_sens_spec(pred_metrics.get("per_class", {})),
            "pred_metrics_note": pred_metrics.get("pred_metrics_note", ""),

            "positive_class": pred_metrics.get("positive_class", ""),
            "positive_sensitivity": pred_metrics.get("positive_sensitivity"),
            "positive_specificity": pred_metrics.get("positive_specificity"),
            "positive_balanced_accuracy": pred_metrics.get("positive_balanced_accuracy"),
            "positive_precision": pred_metrics.get("positive_precision"),
            "positive_npv": pred_metrics.get("positive_npv"),
            "positive_f1": pred_metrics.get("positive_f1"),
            "positive_support": pred_metrics.get("positive_support"),
            "positive_tp": pred_metrics.get("positive_tp"),
            "positive_fn": pred_metrics.get("positive_fn"),
            "positive_fp": pred_metrics.get("positive_fp"),
            "positive_tn": pred_metrics.get("positive_tn"),
        }
    
    try:
        df = pd.read_csv(metrics_csv, header=[0, 1], index_col=0)
        df.columns = [f"{a}__{b}" for a, b in df.columns]
    except Exception:
        df = pd.read_csv(metrics_csv, index_col=0)
        df.columns = [str(c) for c in df.columns]

    roc_mean_col = col(df, "roc_auc_score", "mean")
    ap_mean_col = col(df, "average_precision_score", "mean")
    f1_mean_col = col(df, "f1_score", "mean")
    count_col = col(df, "count", "sum")

    target = metrics_csv.name.split("_categorical-stats_aggregated.csv")[0]
    experiment = infer_experiment_name(metrics_csv)

    roc_avg, roc_min, roc_max = summarize_series(df[roc_mean_col]) if roc_mean_col else (None, None, None)
    ap_avg, ap_min, ap_max = summarize_series(df[ap_mean_col]) if ap_mean_col else (None, None, None)
    f1_avg, f1_min, f1_max = summarize_series(df[f1_mean_col]) if f1_mean_col else (None, None, None)

    if count_col and count_col in df.columns:
        cnts = pd.to_numeric(df[count_col], errors="coerce").dropna()
        count_total = float(cnts.sum()) if not cnts.empty else None
        n_classes = int(cnts.shape[0]) if not cnts.empty else int(len(df.index))
    else:
        count_total = None
        n_classes = int(len(df.index))

    return {
        "experiment": experiment,
        "target": target,
        "task": "classification",
        "class_info": f"K={n_classes}",
        "n_classes": n_classes,
        **compute_f1_rank_fields("classification", f1_avg, f1_min, f1_max),
        "roc_avg": roc_avg, "roc_min": roc_min, "roc_max": roc_max,
        "ap_avg": ap_avg,   "ap_min": ap_min,   "ap_max": ap_max,
        "f1_avg": f1_avg,   "f1_min": f1_min,   "f1_max": f1_max,
        "count_total": count_total,
        "csv_path": str(metrics_csv),

        "run_dir": run_dir,
        "best_split": "",
        "best_checkpoint_path": "",
        "best_split_reason": "",

        # filter metadata
        "dataset": path_parts["dataset"],
        "target_name": path_parts["target_name"],
        "extractor_name": path_parts["extractor_name"],
        "encoding_level_name": path_parts["encoding_level_name"],
        "encoder_name": path_parts["encoder_name"],

        # prediction metrics from cross_val_output/split-*/patient-preds.csv
        "sensitivity_macro": pred_metrics.get("sensitivity_macro"),
        "specificity_macro": pred_metrics.get("specificity_macro"),
        "balanced_accuracy_macro": pred_metrics.get("balanced_accuracy_macro"),
        "precision_macro": pred_metrics.get("precision_macro"),
        "npv_macro": pred_metrics.get("npv_macro"),
        "accuracy": pred_metrics.get("accuracy"),
        "pred_count": pred_metrics.get("pred_count"),
        "pred_splits": pred_metrics.get("pred_splits"),
        "per_class_sens_spec": pred_metrics.get("per_class", {}),
        "per_class_sens_spec_display": compact_per_class_sens_spec(pred_metrics.get("per_class", {})),
        "pred_metrics_note": pred_metrics.get("pred_metrics_note", ""),

        "positive_class": pred_metrics.get("positive_class", ""),
        "positive_sensitivity": pred_metrics.get("positive_sensitivity"),
        "positive_specificity": pred_metrics.get("positive_specificity"),
        "positive_balanced_accuracy": pred_metrics.get("positive_balanced_accuracy"),
        "positive_precision": pred_metrics.get("positive_precision"),
        "positive_npv": pred_metrics.get("positive_npv"),
        "positive_f1": pred_metrics.get("positive_f1"),
        "positive_support": pred_metrics.get("positive_support"),
        "positive_tp": pred_metrics.get("positive_tp"),
        "positive_fn": pred_metrics.get("positive_fn"),
        "positive_fp": pred_metrics.get("positive_fp"),
        "positive_tn": pred_metrics.get("positive_tn"),
    }

def _safe_div(num: int | float, den: int | float) -> float | None:
    try:
        den = float(den)
        if den == 0:
            return None
        return float(num) / den
    except Exception:
        return None


def _fmt_metric(x: Any) -> str:
    return f"{x:.3f}" if isinstance(x, (int, float)) else ""


def _mean_valid(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    return float(sum(xs) / len(xs)) if xs else None


def _balanced_accuracy(sensitivity: Any, specificity: Any) -> float | None:
    if isinstance(sensitivity, (int, float)) and isinstance(specificity, (int, float)):
        return float((sensitivity + specificity) / 2)
    return None


def _f1_from_precision_recall(precision: Any, recall: Any) -> float | None:
    if not isinstance(precision, (int, float)) or not isinstance(recall, (int, float)):
        return None
    den = precision + recall
    if den == 0:
        return None
    return float(2 * precision * recall / den)


def compact_per_class_sens_spec(per_class: dict[str, dict[str, Any]], max_items: int = 4) -> str:
    """
    Compact display string for GUI/export, e.g.
      DLBCL:Sens=0.91 Spec=0.95; FL:Sens=0.82 Spec=0.98
    """
    if not isinstance(per_class, dict) or not per_class:
        return ""

    bits: list[str] = []
    for cls in sorted(per_class.keys(), key=str.lower)[:max_items]:
        m = per_class.get(cls, {}) or {}
        sens = _fmt_metric(m.get("sensitivity"))
        spec = _fmt_metric(m.get("specificity"))
        bits.append(f"{cls}:Sens={sens} Spec={spec}")

    if len(per_class) > max_items:
        bits.append(f"+{len(per_class) - max_items} more")

    return "; ".join(bits)


def find_patient_pred_files(run_dir: Path) -> list[Path]:
    """
    Dynamically finds available prediction files:
      <run_dir>/cross_val_output/split-*/patient-preds.csv

    This avoids assuming exactly 5 folds.
    """
    crossval_dir = run_dir / "cross_val_output"
    if not crossval_dir.exists():
        return []

    out: list[Path] = []
    for split_dir in sorted(crossval_dir.glob("split-*")):
        p = split_dir / "patient-preds.csv"
        if p.exists():
            out.append(p)

    return out


def compute_crossval_prediction_metrics(
    run_dir: Path,
    positive_class: str | None = None,
) -> dict[str, Any]:
    """
    Computes patient-level prediction metrics from all split-*/patient-preds.csv files.

    Expected columns:
    - prediction: 'pred'
    - ground truth: either 'Class' or the column between 'PATIENT' and 'pred'

    For multiclass:
      - sensitivity is one-vs-rest recall per class: TP / (TP + FN)
      - specificity is one-vs-rest specificity per class: TN / (TN + FP)
      - macro values are the unweighted mean across classes with valid denominators
    """
    pred_files = find_patient_pred_files(run_dir)

    if not pred_files:
        return {
            "sensitivity_macro": None,
            "specificity_macro": None,
            "balanced_accuracy_macro": None,
            "precision_macro": None,
            "npv_macro": None,
            "accuracy": None,
            "pred_count": 0,
            "pred_splits": 0,
            "per_class": {},
            "pred_metrics_note": "patient-preds.csv not found",
        }

    frames: list[pd.DataFrame] = []
    skipped: list[str] = []

    for p in pred_files:
        try:
            df = pd.read_csv(p)
            df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]

            if "pred" not in df.columns:
                skipped.append(f"{p.parent.name}: missing pred column")
                continue

            if "Class" in df.columns:
                true_col = "Class"
            elif len(df.columns) >= 3 and str(df.columns[0]) == "PATIENT" and str(df.columns[2]) == "pred":
                true_col = str(df.columns[1])
            else:
                skipped.append(f"{p.parent.name}: could not identify ground-truth column")
                continue

            use = df[[true_col, "pred"]].copy()
            use = use.rename(columns={true_col: "Class"})
            use["Class"] = use["Class"].astype(str).map(str.strip)
            use["pred"] = use["pred"].astype(str).map(str.strip)
            use = use[(use["Class"] != "") & (use["pred"] != "")]
            frames.append(use)

        except Exception as e:
            skipped.append(f"{p.name}: {e}")

    if not frames:
        return {
            "sensitivity_macro": None,
            "specificity_macro": None,
            "balanced_accuracy_macro": None,
            "precision_macro": None,
            "npv_macro": None,
            "accuracy": None,
            "pred_count": 0,
            "pred_splits": len(pred_files),
            "per_class": {},
            "pred_metrics_note": "no readable patient-preds.csv files with identifiable truth/pred columns",
        }

    all_df = pd.concat(frames, ignore_index=True)

    y_true = all_df["Class"].astype(str)
    y_pred = all_df["pred"].astype(str)

    labels = sorted(set(y_true.unique()).union(set(y_pred.unique())), key=str.lower)

    per_class: dict[str, dict[str, Any]] = {}

    for cls in labels:
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        tn = int(((y_true != cls) & (y_pred != cls)).sum())

        sensitivity = _safe_div(tp, tp + fn)
        specificity = _safe_div(tn, tn + fp)
        balanced_acc = _balanced_accuracy(sensitivity, specificity)
        precision = _safe_div(tp, tp + fp)
        npv = _safe_div(tn, tn + fn)
        f1 = _f1_from_precision_recall(precision, sensitivity)

        per_class[str(cls)] = {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "balanced_accuracy": balanced_acc,
            "precision": precision,
            "npv": npv,
            "f1": f1,
            "support": int((y_true == cls).sum()),
        }

    sens_vals = [m.get("sensitivity") for m in per_class.values()]
    spec_vals = [m.get("specificity") for m in per_class.values()]
    bal_acc_vals = [m.get("balanced_accuracy") for m in per_class.values()]
    precision_vals = [m.get("precision") for m in per_class.values()]
    npv_vals = [m.get("npv") for m in per_class.values()]

    accuracy = _safe_div(int((y_true == y_pred).sum()), int(len(y_true)))

    note = ""
    if skipped:
        note = "Skipped: " + "; ".join(skipped[:5])
        if len(skipped) > 5:
            note += f"; +{len(skipped) - 5} more"

    positive_metrics = {}
    positive_class_clean = str(positive_class).strip() if positive_class is not None else ""

    if positive_class_clean and positive_class_clean in per_class:
        positive_metrics = per_class[positive_class_clean]
    else:
        positive_class_clean = ""

    return {
        "sensitivity_macro": _mean_valid(sens_vals),
        "specificity_macro": _mean_valid(spec_vals),
        "balanced_accuracy_macro": _mean_valid(bal_acc_vals),
        "precision_macro": _mean_valid(precision_vals),
        "npv_macro": _mean_valid(npv_vals),
        "accuracy": accuracy,
        "pred_count": int(len(y_true)),
        "pred_splits": int(len(pred_files)),
        "per_class": per_class,
        "pred_metrics_note": note,

        "positive_class": positive_class_clean,
        "positive_sensitivity": positive_metrics.get("sensitivity"),
        "positive_specificity": positive_metrics.get("specificity"),
        "positive_balanced_accuracy": positive_metrics.get("balanced_accuracy"),
        "positive_precision": positive_metrics.get("precision"),
        "positive_npv": positive_metrics.get("npv"),
        "positive_f1": positive_metrics.get("f1"),
        "positive_support": positive_metrics.get("support"),
        "positive_tp": positive_metrics.get("tp"),
        "positive_fn": positive_metrics.get("fn"),
        "positive_fp": positive_metrics.get("fp"),
        "positive_tn": positive_metrics.get("tn"),
    }

def find_all_config_files(experiments_root: Path) -> list[Path]:
    out: list[Path] = []

    root_str = str(experiments_root)
    if not os.path.exists(root_str):
        return out

    prune_dirs = {
        "lightning_logs",
        ".git",
        "__pycache__",
        ".preprocessing",
        ".cache",
        ".pending_preprocessing_configs",
    }

    for dirpath, dirnames, filenames in os.walk(root_str, topdown=True, onerror=lambda e: None):
        dirnames[:] = [d for d in dirnames if d not in prune_dirs]

        if "config.yaml" in filenames:
            out.append(Path(dirpath) / "config.yaml")

    return sorted(out)


def parse_experiment_parts_from_run_dir(run_dir: Path) -> dict:
    out = {
        "dataset": "",
        "target_name": "",
        "extractor_name": "",
        "encoding_level_name": "",
        "encoder_name": "",
        "model_name": "",
        "run_id": "",
    }

    try:
        parts = run_dir.parts
        i = parts.index(".experiments")
        rel = parts[i + 1:]  # dataset/target/extractor/level/encoder/model/run_id
        if len(rel) >= 7:
            out["dataset"] = rel[0]
            out["target_name"] = rel[1]
            out["extractor_name"] = rel[2]
            out["encoding_level_name"] = rel[3]
            out["encoder_name"] = rel[4]
            out["model_name"] = rel[5]
            out["run_id"] = rel[6]
    except Exception:
        pass

    return out


def build_incomplete_row_from_config(config_yaml: Path) -> dict:
    run_dir = config_yaml.parent
    parts = parse_experiment_parts_from_run_dir(run_dir)

    try:
        experiment = infer_experiment_name(run_dir / "cross_val_output" / "statistics" / "dummy.csv")
    except Exception:
        experiment = str(run_dir.name)

    reason = "No parseable aggregated statistics found"

    return {
        "experiment": experiment,
        "target": parts["target_name"],
        "reason": reason,
        "run_dir": str(run_dir),
        "config_path": str(config_yaml),
        "dataset": parts["dataset"],
        "target_name": parts["target_name"],
        "extractor_name": parts["extractor_name"],
        "encoding_level_name": parts["encoding_level_name"],
        "encoder_name": parts["encoder_name"],
    }

def find_individual_stats_csv(metrics_csv: Path) -> Path | None:
    name = metrics_csv.name

    if name.endswith("_categorical-stats_aggregated.csv"):
        candidate = metrics_csv.with_name(
            name.replace("_categorical-stats_aggregated.csv", "_categorical-stats_individual.csv")
        )
        return candidate if candidate.exists() else None

    return None

def find_best_split_from_individual_stats(individual_csv: Path) -> dict:
    """
    Returns:
      {
        "best_split": "split-3" | "",
        "best_score": float | None,
        "reason": "<text>"
      }

    Chooses the split with the highest mean f1_score across classes.
    Falls back to mean roc_auc_score if f1_score is unavailable.
    """
    try:
        df = pd.read_csv(individual_csv, index_col=[0, 1])
    except Exception:
        df = pd.read_csv(individual_csv)

        if df.shape[1] >= 3:
            df = df.set_index([df.columns[0], df.columns[1]])
        else:
            return {
                "best_split": "",
                "best_score": None,
                "reason": "could not parse individual stats csv",
            }

    work = df.reset_index()

    split_col = None
    for c in work.columns:
        if str(c).strip().lower() == "split":
            split_col = c
            break

    if split_col is None:
        candidate_split_cols = [
            c for c in work.columns
            if work[c].astype(str).str.fullmatch(r"split-\d+").any()
        ]
        if not candidate_split_cols:
            return {
                "best_split": "",
                "best_score": None,
                "reason": "could not identify split column",
            }
        split_col = candidate_split_cols[0]

    score_col = "f1_score" if "f1_score" in work.columns else "roc_auc_score"
    if score_col not in work.columns:
        return {
            "best_split": "",
            "best_score": None,
            "reason": "f1_score and roc_auc_score columns missing",
        }

    work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
    work = work.dropna(subset=[score_col])

    if work.empty:
        return {
            "best_split": "",
            "best_score": None,
            "reason": f"no valid {score_col} values",
        }

    split_scores = work.groupby(split_col, dropna=True)[score_col].mean()

    if split_scores.empty:
        return {
            "best_split": "",
            "best_score": None,
            "reason": "no split scores computed",
        }

    split_scores = split_scores.sort_values(ascending=False)
    best_split = str(split_scores.index[0])
    best_score = float(split_scores.iloc[0])

    display_metric = "F1" if score_col == "f1_score" else "ROC"
    return {
        "best_split": best_split,
        "best_score": best_score,
        "reason": f"mean {display_metric} across classes = {best_score:.4f}",
    }

def find_checkpoint_for_split(run_dir: Path, split_name: str) -> dict:
    """
    Returns:
      {
        "best_checkpoint_path": "<path>" | "",
        "reason": "<text>"
      }

    Deterministic checkpoint location:
      <run_dir>/cross_val_output/<split_name>/model.ckpt
    """
    ckpt_path = run_dir / "cross_val_output" / split_name / "model.ckpt"

    if ckpt_path.exists():
        return {
            "best_checkpoint_path": str(ckpt_path),
            "reason": f"{split_name}: using model.ckpt"
        }

    return {
        "best_checkpoint_path": "",
        "reason": f"{split_name}: model.ckpt missing"
    }

# ------------------------
# GUI
# ------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("STAMP Experiment Builder + Metrics (GUI 22: Clean level reports)")
        self.geometry("1320x820")

        self.stamp_cmd = tk.StringVar(value="")
        self.metrics_completion_label = tk.StringVar(value="Completed: 0/0")
        self.metrics_scan_progress = tk.DoubleVar(value=0.0)
        self._all_incomplete_rows: list[dict] = []
        self.incomplete_count_label = tk.StringVar(value="Incomplete: 0")

        # multi-target
        self.multi_targets = tk.BooleanVar(value=False)
        self.selected_targets: set[str] = set()
        self.selected_targets_label = tk.StringVar(value="(none)")

        # grid mode
        self.grid_mode = tk.BooleanVar(value=False)
        self.selected_n_splits: set[int] = {DEFAULT_N_SPLITS}
        self.selected_levels: set[str] = {DEFAULT_ENCODING_LEVEL}
        self.selected_slide_encoders: set[str] = {DEFAULT_SLIDE_ENCODER}
        self.selected_patient_encoders: set[str] = {DEFAULT_PATIENT_ENCODER}
        self.selected_cv_strategies: set[str] = {DEFAULT_CV_STRATEGY}
        self.grid_summary_label = tk.StringVar(value="(grid off)")        

        # advanced-config HPO profiles
        self.hyperparam_grid = tk.BooleanVar(value=DEFAULT_HPARAM_GRID)
        self.selected_vit_hparam_profiles: set[str] = set(DEFAULT_SELECTED_VIT_HPARAM_PROFILES)
        self.selected_mlp_hparam_profiles: set[str] = set(DEFAULT_SELECTED_MLP_HPARAM_PROFILES)
        self.hyperparam_summary_label = tk.StringVar(value="(HPO off)")

        # core config
        self.template_path = tk.StringVar(value=DEFAULT_TEMPLATE_YAML)
        self.experiments_root = tk.StringVar(value=DEFAULT_EXPERIMENTS_ROOT)

        # dataset roots
        self.data_root = tk.StringVar(value=DEFAULT_DATA_ROOT_UNC)
        self.cache_root = tk.StringVar(value=DEFAULT_CACHE_ROOT_UNC)

        # dataset + extractor
        self.dataset = tk.StringVar(value="")
        self.extractor = tk.StringVar(value="ctranspath")

        # grid mode (or wherever you keep it)
        self.selected_extractors: set[str] = {self.extractor.get() or "ctranspath"}

        # targets (loaded from targets.json; required)
        self.targets: dict = {}
        self.encoder_compatibility: Optional[dict] = None

        self.target_key = tk.StringVar(value="")
        self.n_splits = tk.IntVar(value=DEFAULT_N_SPLITS)

        # encoding knobs
        self.encoding_level = tk.StringVar(value=DEFAULT_ENCODING_LEVEL)
        self.slide_encoder = tk.StringVar(value=DEFAULT_SLIDE_ENCODER)
        self.patient_encoder = tk.StringVar(value=DEFAULT_PATIENT_ENCODER)
        self.cv_strategy = tk.StringVar(value=DEFAULT_CV_STRATEGY)

        self.block_overwrite = tk.BooleanVar(value=DEFAULT_BLOCK_OVERWRITE)

        # derived feature dir (read-only)
        self.feature_dir = tk.StringVar(value="")

        # derived dataset assets display (read-only)
        self.ds_clini = tk.StringVar(value="")
        self.ds_slides = tk.StringVar(value="")
        self.ds_wsi = tk.StringVar(value="")
        self.ds_cache = tk.StringVar(value="")
        self.ds_targets_path = tk.StringVar(value="")
        self.ds_note = tk.StringVar(value="")

        self.wsl_distro = tk.StringVar(value=DEFAULT_WSL_DISTRO)

        # metrics filters
        self.metrics_filter_dataset = tk.StringVar(value="All")
        self.metrics_filter_target = tk.StringVar(value="All")
        self.metrics_filter_extractor = tk.StringVar(value="All")
        self.metrics_filter_level = tk.StringVar(value="All")
        self.metrics_filter_encoder = tk.StringVar(value="All")

        self._all_metric_rows: list[dict] = []

        self._left_last_sash = 520
        self._left_collapsed = False
        self._right_collapsed = False

        self._build()

        self.refresh_dataset_list(initial=True)
        self.refresh_extractor_list()
        self.refresh_dataset_assets_and_targets()

        self.load_metrics_from_cache()
        self._update_selected_targets_label()
        self._update_grid_summary_label()
        self._update_hparam_summary_label()
        self.refresh_preview()

        self.after(150, self._init_sash)

        for v in [
            self.template_path, self.experiments_root, self.data_root, self.cache_root,
            self.dataset, self.extractor, self.target_key, self.n_splits,
            self.encoding_level, self.slide_encoder, self.patient_encoder,
            self.cv_strategy, self.wsl_distro
        ]:
            v.trace_add("write", lambda *_: self.refresh_preview())

        for v in [
            self.metrics_filter_dataset,
            self.metrics_filter_target,
            self.metrics_filter_extractor,
            self.metrics_filter_level,
            self.metrics_filter_encoder,
        ]:
            v.trace_add("write", lambda *_: self.apply_metrics_filters())

    # ---------- filesystem discovery ----------

    def load_metrics_from_cache(self):
        try:
            root = self._experiments_root_path()
            cache = load_metrics_cache(root)

            self._all_metric_rows = list(cache.get("completed_rows", []))
            self._all_incomplete_rows = list(cache.get("incomplete_rows", []))

            self.metrics_completion_label.set(
                f"Cached completed: {len(self._all_metric_rows)}"
            )
            self.incomplete_count_label.set(
                f"Incomplete: {len(self._all_incomplete_rows)}"
            )
            self.metrics_scan_progress.set(0.0)

            self._populate_metrics_filter_options(self._all_metric_rows)
            self.apply_metrics_filters()
            self._populate_incomplete_table()

        except Exception as e:
            messagebox.showerror("Cache load error", str(e))

    def _experiments_root_path(self) -> Path:
        return Path(to_extended_unc(self.experiments_root.get()))

    def _preprocessing_root_path(self) -> Path:
        return self._experiments_root_path() / ".preprocessing"
    
    def _feature_source_dataset(self, dataset: Optional[str] = None) -> str:
        ds = (dataset if dataset is not None else self.dataset.get() or "").strip()
        return get_feature_source_dataset(self.data_root.get(), ds)

    def refresh_dataset_list(self, initial: bool = False):
        """
        Dataset list comes from:
          1) .experiments/.preprocessing folders with features
          2) data folders containing clinical_for_stamp.csv + slides_for_stamp.csv

        This lets one-vs-all derived datasets appear even though they reuse source features.
        """
        datasets: set[str] = set()

        # Existing behavior: preprocessing folders
        preproc_root = self._preprocessing_root_path()
        try:
            if preproc_root.exists():
                for p in preproc_root.iterdir():
                    if p.is_dir():
                        datasets.add(p.name)
        except Exception:
            pass

        # New behavior: data folders
        data_root = Path(to_extended_unc(self.data_root.get()))
        try:
            if data_root.exists():
                for p in data_root.iterdir():
                    if not p.is_dir():
                        continue
                    if (p / "clinical_for_stamp.csv").exists() and (p / "slides_for_stamp.csv").exists():
                        datasets.add(p.name)
        except Exception:
            pass

        datasets_sorted = sorted(datasets, key=str.lower)
        self.dataset_cb["values"] = datasets_sorted

        if initial:
            self.dataset.set(datasets_sorted[0] if datasets_sorted else "")
        else:
            if self.dataset.get() not in datasets_sorted and datasets_sorted:
                self.dataset.set(datasets_sorted[0])

        self.refresh_extractor_list()

    def refresh_extractor_list(self):
        ds = (self.dataset.get() or "").strip()  # EXACT
        feature_ds = self._feature_source_dataset(ds)
        root = self._preprocessing_root_path() / feature_ds

        available: list[str] = []
        try:
            if root.exists():
                for ex_dir in root.iterdir():
                    if not ex_dir.is_dir():
                        continue

                    physical_ex_name = ex_dir.name
                    inner = ex_dir / physical_ex_name  # physical doubled extractor folder

                    if feature_dir_has_features(inner):
                        available.append(physical_ex_name)
        except Exception:
            available = []

        available_sorted = sorted(set(available), key=str.lower)
        self.extractor_cb["values"] = available_sorted if available_sorted else STAMP_EXTRACTORS

        cur = self.extractor.get()
        if available_sorted:
            if cur not in available_sorted:
                self.extractor.set("ctranspath" if "ctranspath" in available_sorted else available_sorted[0])
        else:
            if cur not in STAMP_EXTRACTORS:
                self.extractor.set("ctranspath")

        self._update_feature_dir_display()

    def _update_feature_dir_display(self):
        ds = (self.dataset.get() or "").strip()  # EXACT dataset name
        feature_ds = self._feature_source_dataset(ds)
        ex = (self.extractor.get() or "").strip()
        root_unc = str(self._experiments_root_path())

        feat = derive_feature_dir_unc(root_unc, feature_ds, ex)

        display = feat
        if feature_ds != ds:
            display += f"   (derived dataset: features from {feature_ds})"

        try:
            feat_path = Path(to_extended_unc(feat))
            if not feature_dir_has_features(feat_path):
                display += "   (⚠ no .h5 found)"
        except Exception:
            pass

        self.feature_dir.set(display)

    def refresh_dataset_assets_and_targets(self):
        ds = (self.dataset.get() or "").strip()
        if not ds:
            self.ds_note.set("No dataset selected.")
            self.targets = {}
            self.encoder_compatibility = None
            self._refresh_target_combobox()
            return

        assets = discover_dataset_assets(
            dataset=ds,
            experiments_root_unc=str(self._experiments_root_path()),
            data_root_unc=self.data_root.get(),
            cache_root_unc=self.cache_root.get(),
        )

        self.ds_clini.set(assets.clini_table_unc or "")
        self.ds_slides.set(assets.slide_table_unc or "")
        self.ds_wsi.set(assets.wsi_dir_unc or "")
        self.ds_cache.set(assets.cache_dir_unc or "")
        self.ds_targets_path.set(assets.targets_path_unc or "")
        self.ds_note.set(assets.note or "")

        # -------- targets.json (required) --------
        self.targets = {}
        if assets.targets_path_unc:
            try:
                self.targets = load_targets_json_required(assets.targets_path_unc)
            except Exception as e:
                self.ds_note.set((assets.note + "; " if assets.note else "") + f"targets.json invalid: {e}")
                self.targets = {}
        else:
            self.targets = {}

        # -------- encoder_compatibility.json (optional) --------
        self.encoder_compatibility = None
        if assets.encoder_compatibility_path_unc:
            try:
                self.encoder_compatibility = load_encoder_compatibility_json(
                    assets.encoder_compatibility_path_unc
                )
            except Exception as e:
                self.ds_note.set(
                    (self.ds_note.get() + "; " if self.ds_note.get() else "")
                    + f"encoder_compatibility.json invalid: {e}"
                )
                self.encoder_compatibility = None

        self._refresh_target_combobox()

    def _refresh_target_combobox(self):
        keys = sorted(self.targets.keys())
        self.target_cb["values"] = keys
        cur = self.target_key.get()
        if keys and cur not in self.targets:
            self.target_key.set(keys[0])
        if not keys:
            self.target_key.set("")

    # ---------- ui ----------

    def _init_sash(self):
        try:
            w = max(self.winfo_width(), 1320)
            self.paned.sashpos(0, int(w * 0.50))
        except Exception:
            pass

    def copy_stamp_cmd(self):
        cmd = self.stamp_cmd.get().strip()
        if not cmd:
            return
        self.clipboard_clear()
        self.clipboard_append(cmd)
        self.update()
        messagebox.showinfo("Copied", "STAMP command copied to clipboard.")

    def build_heatmap_config_for_run(self, row: dict) -> tuple[dict, Path]:
        run_dir = Path(row["run_dir"])
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config.yaml: {cfg_path}")

        base_cfg = load_yaml(str(cfg_path))

        # Heatmap configs should not carry invalid encoder sections with encoder='none'
        if str(base_cfg.get("slide_encoding", {}).get("encoder", "")).strip().lower() == "none":
            base_cfg.pop("slide_encoding", None)

        if str(base_cfg.get("patient_encoding", {}).get("encoder", "")).strip().lower() == "none":
            base_cfg.pop("patient_encoding", None)

        dataset = row.get("dataset", "")
        extractor = row.get("extractor_name", "")
        level = row.get("encoding_level_name", "")
        best_split = row.get("best_split", "")
        checkpoint_path = row.get("best_checkpoint_path", "")

        if level != "tile":
            raise ValueError("Heatmaps are only supported here for tile-level experiments.")

        if not best_split or not checkpoint_path:
            raise ValueError("No best split / checkpoint found for this run.")

        assets = discover_dataset_assets(
            dataset=dataset,
            experiments_root_unc=str(self._experiments_root_path()),
            data_root_unc=self.data_root.get(),
            cache_root_unc=self.cache_root.get(),
        )

        if not assets.wsi_dir_unc:
            raise FileNotFoundError("Dataset WSI directory is missing.")

        feature_dataset = get_feature_source_dataset(self.data_root.get(), dataset)

        tile_feature_dir_unc = derive_feature_dir_unc(
            str(self._experiments_root_path()),
            feature_dataset,
            extractor,
        )

        split_dir = run_dir / "cross_val_output" / best_split
        heatmap_cfg_path = split_dir / "heatmaps_config.yaml"
        heatmap_output_dir_unc = str(split_dir / "heatmaps")

        base_cfg["heatmaps"] = {
            "output_dir": win_wsl_unc_to_linux(heatmap_output_dir_unc, self.wsl_distro.get()),
            "feature_dir": win_wsl_unc_to_linux(tile_feature_dir_unc, self.wsl_distro.get()),
            "wsi_dir": win_wsl_unc_to_linux(assets.wsi_dir_unc, self.wsl_distro.get()),
            "checkpoint_path": win_wsl_unc_to_linux(checkpoint_path, self.wsl_distro.get()),
            "device": "cuda",
            "topk": 5,
            "bottomk": 5,
            "opacity": 0.6,
        }

        return base_cfg, heatmap_cfg_path

    def generate_heatmap_configs_for_best_splits(self):
        rows = self._get_filtered_metric_rows()

        if not rows:
            messagebox.showerror("No rows", "There are no completed experiment rows in the current filtered view.")
            return

        tile_rows = [r for r in rows if str(r.get("encoding_level_name", "")).strip().lower() == "tile"]
        slide_skipped = sum(
            1 for r in rows
            if str(r.get("encoding_level_name", "")).strip().lower() == "slide"
        )
        patient_skipped = sum(
            1 for r in rows
            if str(r.get("encoding_level_name", "")).strip().lower() == "patient"
        )

        if not tile_rows:
            messagebox.showerror(
                "No eligible rows",
                "No tile-level completed experiments found in the current filtered view."
            )
            return

        created: list[str] = []
        failed: list[tuple[str, str]] = []
        regression_skipped = 0

        self.metrics_scan_progress.set(0.0)
        total = len(tile_rows)

        for i, row in enumerate(tile_rows, start=1):
            try:
                if str(row.get("task", "")).strip().lower() == "regression":
                    regression_skipped += 1
                    continue

                if not row.get("best_split") or not row.get("best_checkpoint_path"):
                    raise ValueError("No best split / checkpoint available")

                cfg, out_path = self.build_heatmap_config_for_run(row)
                save_yaml(str(out_path), cfg)
                created.append(str(out_path))

            except Exception as e:
                failed.append((row.get("experiment", ""), str(e)))

            self.metrics_scan_progress.set((i / max(total, 1)) * 100.0)
            self.update_idletasks()

        if created:
            first = created[0]
            self.stamp_cmd.set(build_stamp_command(first, self.wsl_distro.get(), "heatmaps"))

        lines = [
            f"Filtered completed rows: {len(rows)}",
            f"Created heatmap configs: {len(created)}",
        ]

        if slide_skipped:
            lines.append(
                f"Skipped slide-level runs: {slide_skipped} "
                f"(heatmap config generation currently only supports tile-level runs)."
            )

        if patient_skipped:
            lines.append(
                f"Skipped patient-level runs: {patient_skipped} "
                f"(heatmap config generation currently only supports tile-level runs)."
            )

        if regression_skipped:
            lines.append(
                f"Skipped regression tile runs: {regression_skipped} "
                f"(best-split selection for heatmap config generation is currently only supported for classification runs)."
            )

        if len(created) <= 10:
            lines.extend([f"  + {p}" for p in created])

        if failed:
            lines.append(f"Failed: {len(failed)}")
            for name, err in failed[:10]:
                lines.append(f"  ! {name}: {err}")
            if len(failed) > 10:
                lines.append("  ! (more failures omitted)")

        messagebox.showinfo("Generate heatmap configs", "\n".join(lines))

    def _populate_incomplete_table(self):
        for iid in self.incomplete_tree.get_children():
            self.incomplete_tree.delete(iid)

        rows = sorted(
            self._all_incomplete_rows,
            key=lambda r: (
                str(r.get("dataset", "")),
                str(r.get("target_name", "")),
                str(r.get("extractor_name", "")),
                str(r.get("encoding_level_name", "")),
                str(r.get("encoder_name", "")),
                str(r.get("experiment", "")),
            ),
        )

        for r in rows:
            self.incomplete_tree.insert(
                "",
                "end",
                values=(
                    r.get("experiment", ""),
                    r.get("target", ""),
                    r.get("reason", ""),
                    r.get("run_dir", ""),
                    r.get("config_path", ""),
                ),
            )


    def delete_selected_incomplete_experiments(self):
        sel = self.incomplete_tree.selection()
        if not sel:
            messagebox.showerror("No selection", "Select one or more incomplete experiment rows first.")
            return

        run_dirs: list[Path] = []
        seen: set[str] = set()

        for iid in sel:
            vals = self.incomplete_tree.item(iid, "values")
            if not vals or len(vals) < 4:
                continue
            run_dir_str = vals[3]
            if not isinstance(run_dir_str, str) or not run_dir_str:
                continue

            try:
                p = Path(run_dir_str)
                key = str(p)
                if key not in seen:
                    seen.add(key)
                    run_dirs.append(p)
            except Exception:
                continue

        if not run_dirs:
            messagebox.showerror("No valid paths", "Could not resolve incomplete experiment directories.")
            return

        lines = [
            "The following incomplete experiment directories will be permanently deleted:",
            "",
            *[str(p) for p in run_dirs],
            "",
            "Only incomplete experiments are deletable from this UI.",
            "",
            "Are you sure you want to continue?",
        ]

        if not messagebox.askyesno("Confirm deletion", "\n".join(lines)):
            return

        deleted: list[str] = []
        failed: list[tuple[str, str]] = []

        for p in run_dirs:
            try:
                if p.exists():
                    shutil.rmtree(p)
                    deleted.append(str(p))
                else:
                    failed.append((str(p), "Path does not exist"))
            except Exception as e:
                failed.append((str(p), str(e)))

        try:
            root = self._experiments_root_path()
            cache = load_metrics_cache(root)

            for p in deleted:
                remove_cached_run(cache, str(Path(p)))

            save_metrics_cache(root, cache)
            self.load_metrics_from_cache()

        except Exception as e:
            messagebox.showwarning(
                "Cache update warning",
                f"Deleted experiments, but cache update failed:\n\n{e}"
            )

        msg = []
        if deleted:
            msg.append(f"Deleted: {len(deleted)}")
            if len(deleted) <= 10:
                msg.extend([f"  - {p}" for p in deleted])

        if failed:
            msg.append(f"Failed: {len(failed)}")
            for p, err in failed[:10]:
                msg.append(f"  ! {p}: {err}")
            if len(failed) > 10:
                msg.append("  ! (more failures omitted)")

        messagebox.showinfo("Delete incomplete experiments", "\n".join(msg) if msg else "No changes made.")

    def _build(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        topbar = ttk.Frame(root)
        topbar.pack(fill="x", pady=(0, 8))
        ttk.Button(topbar, text="◀ Collapse Left", command=self.collapse_left).pack(side="left")
        ttk.Button(topbar, text="Reset Split", command=self.reset_split).pack(side="left", padx=8)
        ttk.Button(topbar, text="Collapse Right ▶", command=self.collapse_right).pack(side="left")

        ttk.Separator(root, orient="horizontal").pack(fill="x", pady=(0, 8))

        self.paned = ttk.PanedWindow(root, orient="horizontal")
        self.paned.pack(fill="both", expand=True)

        left = ttk.Frame(self.paned)
        right = ttk.Frame(self.paned)
        self.paned.add(left, weight=1)
        self.paned.add(right, weight=1)

        def row(parent, label, var, browse=None, readonly=False):
            r = ttk.Frame(parent)
            r.pack(fill="x", pady=4)
            ttk.Label(r, text=label, width=18).pack(side="left")
            ent = ttk.Entry(r, textvariable=var)
            ent.pack(side="left", fill="x", expand=True, padx=6)
            if readonly:
                ent.config(state="readonly")
            if browse:
                ttk.Button(r, text="Browse", command=browse).pack(side="left")
            return ent

        ttk.Label(left, text="Experiment builder", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 6))

        row(left, "Template YAML", self.template_path, self.browse_template)
        row(left, "Experiments root", self.experiments_root, self.browse_root)

        row(left, "Data root", self.data_root, self.browse_data_root)
        row(left, "Cache root", self.cache_root, self.browse_cache_root)

        r_ds = ttk.Frame(left)
        r_ds.pack(fill="x", pady=4)
        ttk.Label(r_ds, text="Dataset", width=18).pack(side="left")
        self.dataset_cb = ttk.Combobox(r_ds, textvariable=self.dataset, values=[], state="readonly")
        self.dataset_cb.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(r_ds, text="Rescan", command=lambda: self.refresh_dataset_list(initial=False)).pack(side="left")
        ttk.Button(r_ds, text="One-vs-all…", command=self.open_one_vs_all_creator).pack(side="left", padx=(6, 0))

        r_ex = ttk.Frame(left)
        r_ex.pack(fill="x", pady=4)
        ttk.Label(r_ex, text="Extractor", width=18).pack(side="left")
        self.extractor_cb = ttk.Combobox(r_ex, textvariable=self.extractor, values=[], state="readonly", width=18)
        self.extractor_cb.pack(side="left", padx=6)
        ttk.Button(r_ex, text="Rescan", command=self.refresh_extractor_list).pack(side="left")

        row(left, "Feature dir", self.feature_dir, readonly=True)

        ttk.Label(left, text="Dataset assets (deterministic)", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 0))
        row(left, "clini_table", self.ds_clini, readonly=True)
        row(left, "slide_table", self.ds_slides, readonly=True)
        row(left, "wsi_dir", self.ds_wsi, readonly=True)
        row(left, "cache_dir", self.ds_cache, readonly=True)
        row(left, "targets.json", self.ds_targets_path, readonly=True)
        row(left, "note", self.ds_note, readonly=True)

        r_d = ttk.Frame(left)
        r_d.pack(fill="x", pady=4)
        ttk.Label(r_d, text="WSL distro", width=18).pack(side="left")
        ttk.Entry(r_d, textvariable=self.wsl_distro, width=28).pack(side="left", padx=6)
        ttk.Label(r_d, text="(UNC → /home/ conversion)").pack(side="left")

        r2 = ttk.Frame(left)
        r2.pack(fill="x", pady=4)
        ttk.Label(r2, text="n_splits", width=18).pack(side="left")
        ttk.Spinbox(r2, from_=2, to=10, textvariable=self.n_splits, width=6).pack(side="left", padx=6)
        ttk.Label(r2, text="CV label").pack(side="left", padx=(10, 0))
        ttk.Entry(r2, textvariable=self.cv_strategy, width=12).pack(side="left", padx=6)

        r_enc = ttk.Frame(left)
        r_enc.pack(fill="x", pady=4)
        ttk.Label(r_enc, text="Encoding level", width=18).pack(side="left")
        ttk.Combobox(r_enc, textvariable=self.encoding_level, values=SUPPORTED_LEVELS, state="readonly", width=10)\
            .pack(side="left", padx=6)

        r_enc2 = ttk.Frame(left)
        r_enc2.pack(fill="x", pady=4)
        ttk.Label(r_enc2, text="Slide encoder", width=18).pack(side="left")
        ttk.Combobox(r_enc2, textvariable=self.slide_encoder, values=SUPPORTED_SLIDE_ENCODERS, state="readonly", width=14)\
            .pack(side="left", padx=6)
        ttk.Label(r_enc2, text="Patient encoder").pack(side="left")
        ttk.Combobox(r_enc2, textvariable=self.patient_encoder, values=SUPPORTED_PATIENT_ENCODERS, state="readonly", width=14)\
            .pack(side="left", padx=6)

        r_grid = ttk.Frame(left)
        r_grid.pack(fill="x", pady=4)
        ttk.Checkbutton(
            r_grid,
            text="Grid mode (multi-select knobs)",
            variable=self.grid_mode,
            command=lambda: (self._update_grid_summary_label(), self.refresh_preview()),
        ).pack(side="left")
        ttk.Button(r_grid, text="Select grid…", command=self.open_grid_selector).pack(side="left", padx=8)
        ttk.Label(r_grid, textvariable=self.grid_summary_label).pack(side="left")

        r_hp = ttk.Frame(left)
        r_hp.pack(fill="x", pady=4)
        ttk.Checkbutton(
            r_hp,
            text="Advanced-config HPO profiles",
            variable=self.hyperparam_grid,
            command=lambda: (self._update_hparam_summary_label(), self._update_grid_summary_label(), self.refresh_preview()),
        ).pack(side="left")
        ttk.Button(r_hp, text="Select HPO…", command=self.open_hparam_selector).pack(side="left", padx=8)
        ttk.Label(r_hp, textvariable=self.hyperparam_summary_label).pack(side="left")

        r_ow = ttk.Frame(left)
        r_ow.pack(fill="x", pady=4)
        ttk.Checkbutton(r_ow, text="Block overwrite if config exists", variable=self.block_overwrite).pack(side="left")

        r3 = ttk.Frame(left)
        r3.pack(fill="x", pady=4)
        ttk.Label(r3, text="Target", width=18).pack(side="left")
        self.target_cb = ttk.Combobox(r3, textvariable=self.target_key, values=[], state="readonly")
        self.target_cb.pack(side="left", fill="x", expand=True, padx=6)

        r_multi = ttk.Frame(left)
        r_multi.pack(fill="x", pady=4)
        ttk.Checkbutton(r_multi, text="Create multiple targets (same settings)", variable=self.multi_targets).pack(side="left")
        ttk.Button(r_multi, text="Select targets…", command=self.open_target_checklist).pack(side="left", padx=8)
        ttk.Label(r_multi, textvariable=self.selected_targets_label).pack(side="left")

        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="Preview YAML", command=self.refresh_preview).pack(side="left")
        ttk.Button(btns, text="Create experiment", command=self.create_experiment).pack(side="left", padx=8)

        ttk.Label(left, text="YAML preview (Linux paths)", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 0))
        self.preview = tk.Text(left, height=14)
        self.preview.pack(fill="both", expand=True)

        ttk.Label(left, text="STAMP command (copy/paste)", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 0))
        cmd_row = ttk.Frame(left)
        cmd_row.pack(fill="x", pady=4)
        ttk.Entry(cmd_row, textvariable=self.stamp_cmd).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(cmd_row, text="Copy", command=self.copy_stamp_cmd).pack(side="left")

        # ---------------- completed table ----------------
        ttk.Label(right, text="Completed experiment metrics", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 6))

        header = ttk.Frame(right)
        header.pack(fill="x")
        ttk.Button(header, text="Load cache", command=self.load_metrics_from_cache).pack(side="left")

        ttk.Button(
            header,
            text="Smart scan",
            command=lambda: self.rescan_metrics_and_update_cache(full_rescan=False),
        ).pack(side="left", padx=8)

        ttk.Button(
            header,
            text="Full rescan",
            command=lambda: self.rescan_metrics_and_update_cache(full_rescan=True),
        ).pack(side="left", padx=8)

        ttk.Button(header, text="Open cross-val folder", command=self.open_selected_crossval_folder).pack(side="left", padx=8)
        ttk.Button(
            header,
            text="Copy cross-val path",
            command=self.copy_selected_crossval_path,
        ).pack(side="left", padx=8)
        ttk.Button(header, text="Export filtered CSV", command=self.export_filtered_metrics_csv).pack(side="left", padx=8)
        ttk.Button(header, text="Generate heatmap configs", command=self.generate_heatmap_configs_for_best_splits).pack(side="left", padx=8)
        ttk.Button(
            header,
            text="Save selected experiment list...",
            command=self.save_selected_experiment_list,
        ).pack(side="left", padx=8)
        ttk.Label(header, textvariable=self.metrics_completion_label).pack(side="right")

        self.metrics_progress = ttk.Progressbar(
            right,
            variable=self.metrics_scan_progress,
            maximum=100,
            mode="determinate"
        )
        self.metrics_progress.pack(fill="x", pady=(4, 6))

        filters = ttk.LabelFrame(right, text="Filters")
        filters.pack(fill="x", pady=(6, 6))

        def filter_box(parent, label, var, width=18):
            c = ttk.Frame(parent)
            c.pack(side="left", padx=(0, 8), pady=4)
            ttk.Label(c, text=label).pack(anchor="w")
            cb = ttk.Combobox(c, textvariable=var, values=["All"], state="readonly", width=width)
            cb.pack()
            return cb

        self.metrics_dataset_cb = filter_box(filters, "Dataset", self.metrics_filter_dataset, width=18)
        self.metrics_target_cb = filter_box(filters, "Target", self.metrics_filter_target, width=18)
        self.metrics_extractor_cb = filter_box(filters, "Extractor", self.metrics_filter_extractor, width=16)
        self.metrics_level_cb = filter_box(filters, "Level", self.metrics_filter_level, width=10)
        self.metrics_encoder_cb = filter_box(filters, "Encoder", self.metrics_filter_encoder, width=14)

        ttk.Button(filters, text="Clear", command=self.clear_metrics_filters).pack(side="left", padx=8, pady=18)

        cols = (
            "experiment", "target", "class_info", "n_classes",
            "rank_order", "rank_score", "f1_range", "f1_stability",
            "roc_avg", "roc_min", "roc_max",
            "ap_avg", "ap_min", "ap_max",
            "f1_avg", "f1_min", "f1_max",
            "sensitivity_macro", "specificity_macro", "balanced_accuracy",
            "precision", "npv", "accuracy",
            "count_total", "pred_count", "pred_splits",
            "best_split",
            "csv_path",
        )

        tree_frame = ttk.Frame(right)
        tree_frame.pack(fill="both", expand=True)

        self.tree = ttk.Treeview(
            tree_frame,
            columns=cols,
            show="headings",
            height=14,
            selectmode="extended",
        )

        tree_y = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        tree_x = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=tree_y.set, xscrollcommand=tree_x.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_y.grid(row=0, column=1, sticky="ns")
        tree_x.grid(row=1, column=0, sticky="ew")

        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        for c, title in [
            ("experiment", "Experiment"),
            ("target", "Target"),
            ("class_info", "Classes / Notes"),
            ("n_classes", "K"),
            ("rank_order", "Rank"),
            ("rank_score", "Rank score"),
            ("f1_range", "F1 range"),
            ("f1_stability", "F1 stability"),
            ("roc_avg", "ROC avg"), ("roc_min", "ROC min"), ("roc_max", "ROC max"),
            ("ap_avg", "AP avg"), ("ap_min", "AP min"), ("ap_max", "AP max"),
            ("f1_avg", "F1 avg"), ("f1_min", "F1 min"), ("f1_max", "F1 max"),
            ("sensitivity_macro", "Sens"),
            ("specificity_macro", "Spec"),
            ("balanced_accuracy", "Bal Acc"),
            ("precision", "Prec"),
            ("npv", "NPV"),
            ("accuracy", "Acc"),
            ("count_total", "Count"),
            ("pred_count", "Pred N"),
            ("pred_splits", "Pred splits"),
            ("best_split", "Best split"),
            ("csv_path", "CSV path"),
        ]:
            self.tree.heading(c, text=title)

        self.tree.column("experiment", width=280)
        self.tree.column("target", width=150)
        self.tree.column("class_info", width=140)
        self.tree.column("n_classes", width=40, anchor="e")
        self.tree.column("rank_order", width=55, anchor="e")
        self.tree.column("rank_score", width=85, anchor="e")
        self.tree.column("f1_range", width=75, anchor="e")
        self.tree.column("f1_stability", width=85, anchor="center")

        for c in [
            "roc_avg", "roc_min", "roc_max",
            "ap_avg", "ap_min", "ap_max",
            "f1_avg", "f1_min", "f1_max",
            "sensitivity_macro", "specificity_macro", "balanced_accuracy",
            "precision", "npv", "accuracy",
        ]:
            self.tree.column(c, width=70, anchor="e")

        self.tree.column("count_total", width=70, anchor="e")
        self.tree.column("pred_count", width=70, anchor="e")
        self.tree.column("pred_splits", width=80, anchor="e")
        self.tree.column("best_split", width=90, anchor="center")
        self.tree.column("csv_path", width=640)

        self.tree.bind("<<TreeviewSelect>>", self.on_metrics_select)

        # ---------------- incomplete table ----------------
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=(10, 10))

        inc_title = ttk.Frame(right)
        inc_title.pack(fill="x")
        ttk.Label(inc_title, text="Incomplete experiments", font=("Segoe UI", 12, "bold")).pack(side="left")
        ttk.Label(inc_title, textvariable=self.incomplete_count_label).pack(side="right")

        inc_header = ttk.Frame(right)
        inc_header.pack(fill="x", pady=(6, 4))
        ttk.Button(
            inc_header,
            text="Delete selected incomplete experiments",
            command=self.delete_selected_incomplete_experiments,
        ).pack(side="left")

        inc_cols = (
            "experiment",
            "target",
            "reason",
            "run_dir",
            "config_path",
        )
        self.incomplete_tree = ttk.Treeview(
            right,
            columns=inc_cols,
            show="headings",
            height=8,
            selectmode="extended",
        )

        for c, title in [
            ("experiment", "Experiment"),
            ("target", "Target"),
            ("reason", "Reason"),
            ("run_dir", "Run dir"),
            ("config_path", "Config path"),
        ]:
            self.incomplete_tree.heading(c, text=title)

        self.incomplete_tree.column("experiment", width=280)
        self.incomplete_tree.column("target", width=150)
        self.incomplete_tree.column("reason", width=240)
        self.incomplete_tree.column("run_dir", width=520)
        self.incomplete_tree.column("config_path", width=520)

        self.incomplete_tree.pack(fill="both", expand=True)

        self.paned.bind("<ButtonRelease-1>", lambda e: self._remember_sash())

        self.dataset_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_dataset_changed())
        self.extractor_cb.bind("<<ComboboxSelected>>", lambda _e: self._update_feature_dir_display())

    def _on_dataset_changed(self):
        self.refresh_extractor_list()
        self.refresh_dataset_assets_and_targets()

    def _remember_sash(self):
        try:
            self._left_last_sash = self.paned.sashpos(0)
        except Exception:
            pass

    def collapse_left(self):
        if self._left_collapsed:
            self._left_collapsed = False
            self._right_collapsed = False
            self.reset_split()
            return
        self._remember_sash()
        self.paned.sashpos(0, 5)
        self._left_collapsed = True
        self._right_collapsed = False

    def collapse_right(self):
        if self._right_collapsed:
            self._left_collapsed = False
            self._right_collapsed = False
            self.reset_split()
            return
        self._remember_sash()
        w = max(self.winfo_width(), 1320)
        self.paned.sashpos(0, w - 5)
        self._right_collapsed = True
        self._left_collapsed = False

    def reset_split(self):
        self._left_collapsed = False
        self._right_collapsed = False
        try:
            w = max(self.winfo_width(), 1320)
            pos = int(self._left_last_sash) if self._left_last_sash else int(w * 0.50)
            pos = max(280, min(w - 280, pos))
            self.paned.sashpos(0, pos)
        except Exception:
            pass

    def browse_template(self):
        p = filedialog.askopenfilename(filetypes=[("YAML", "*.yaml *.yml"), ("All", "*.*")])
        if p:
            self.template_path.set(p)

    def browse_root(self):
        p = filedialog.askdirectory()
        if p:
            self.experiments_root.set(p)
            self.refresh_dataset_list(initial=True)
            self.refresh_dataset_assets_and_targets()
            self.load_metrics_from_cache()

    def browse_data_root(self):
        p = filedialog.askdirectory()
        if p:
            self.data_root.set(p)
            self.refresh_dataset_list(initial=False)
            self.refresh_dataset_assets_and_targets()

    def browse_cache_root(self):
        p = filedialog.askdirectory()
        if p:
            self.cache_root.set(p)
            self.refresh_dataset_assets_and_targets()

    # ---------- one-vs-all dataset creator ----------

    def open_one_vs_all_creator(self):
        ds = (self.dataset.get() or "").strip()
        if not ds:
            messagebox.showerror("No dataset", "Select a source dataset first.")
            return
        if get_derived_dataset_meta(self.data_root.get(), ds):
            messagebox.showerror(
                "Derived dataset selected",
                "This dataset is already derived. Select the original source dataset before creating one-vs-all datasets."
            )
            return

        assets = discover_dataset_assets(
            dataset=ds,
            experiments_root_unc=str(self._experiments_root_path()),
            data_root_unc=self.data_root.get(),
            cache_root_unc=self.cache_root.get(),
        )

        if not assets.clini_table_unc:
            messagebox.showerror("Missing clinical table", "clinical_for_stamp.csv was not found for this dataset.")
            return

        try:
            df = pd.read_csv(Path(to_extended_unc(assets.clini_table_unc)))
        except Exception as e:
            messagebox.showerror("Read error", f"Could not read clinical_for_stamp.csv:\n\n{e}")
            return

        if df.empty:
            messagebox.showerror("Empty table", "clinical_for_stamp.csv is empty.")
            return

        win = tk.Toplevel(self)
        win.title("Create one-vs-all derived dataset")
        win.geometry("820x680")
        win.minsize(720, 580)
        win.transient(self)
        win.grab_set()

        outer = ttk.Frame(win, padding=10)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="Create one-vs-all derived dataset",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(
            outer,
            text=(
                f"Source dataset: {ds}\n"
                "This creates new data folders only. It never overwrites existing folders and does not copy WSIs."
            ),
        ).pack(anchor="w", pady=(0, 10))

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(0, 8))

        column_var = tk.StringVar(value="")
        positive_var = tk.StringVar(value="")
        all_values_var = tk.BooleanVar(value=False)

        ttk.Label(controls, text="Column").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        column_cb = ttk.Combobox(
            controls,
            textvariable=column_var,
            values=list(df.columns),
            state="readonly",
            width=36,
        )
        column_cb.grid(row=0, column=1, sticky="we", pady=4)

        ttk.Label(controls, text="Positive value").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        positive_cb = ttk.Combobox(
            controls,
            textvariable=positive_var,
            values=[],
            state="readonly",
            width=36,
        )
        positive_cb.grid(row=1, column=1, sticky="we", pady=4)

        ttk.Checkbutton(
            controls,
            text="Create all one-vs-all datasets for this column",
            variable=all_values_var,
        ).grid(row=2, column=1, sticky="w", pady=4)

        controls.columnconfigure(1, weight=1)

        summary = tk.Text(outer, height=22, wrap="word")
        summary.pack(fill="both", expand=True, pady=(8, 8))

        def get_values_for_column(col: str) -> list[str]:
            if not col or col not in df.columns:
                return []
            s = df[col].dropna().astype(str).map(str.strip)
            s = s[s != ""]
            return sorted(s.unique().tolist(), key=str.lower)

        def refresh_summary(*_):
            col = column_var.get()
            summary.delete("1.0", "end")

            if not col:
                summary.insert("1.0", "Select a column.")
                return

            try:
                info = summarize_one_vs_all_column(df, col)
                values = get_values_for_column(col)

                if positive_var.get() not in values:
                    positive_var.set(values[0] if values else "")

                positive_cb["values"] = values

                lines: list[str] = []
                lines.append(f"Column: {col}")
                lines.append(f"Rows: {info['n_rows']}")
                lines.append(f"Non-missing rows: {info['n_non_missing']}")
                lines.append(f"Missing/blank rows excluded: {info['n_missing']}")
                lines.append(f"Unique non-empty values: {info['n_unique']}")
                lines.append(f"Numeric column: {'yes' if info['is_numeric'] else 'no'}")
                lines.append("")

                if info["warnings"]:
                    lines.append("Warnings:")
                    for w in info["warnings"]:
                        lines.append(f"  - {w}")
                    lines.append("")

                lines.append("Class counts:")
                for k, v in info["counts"].items():
                    lines.append(f"  {k}: {v}")

                lines.append("")
                lines.append("Output dataset(s):")

                if all_values_var.get():
                    for val in values:
                        lines.append(f"  {build_one_vs_all_dataset_name(ds, col, val)}")
                else:
                    val = positive_var.get()
                    if val:
                        lines.append(f"  {build_one_vs_all_dataset_name(ds, col, val)}")
                    else:
                        lines.append("  (select positive value)")

                summary.insert("1.0", "\n".join(lines))

            except Exception as e:
                summary.insert("1.0", f"ERROR: {e}")

        def on_column_changed(*_):
            values = get_values_for_column(column_var.get())
            positive_cb["values"] = values
            positive_var.set(values[0] if values else "")
            refresh_summary()

        column_var.trace_add("write", on_column_changed)
        positive_var.trace_add("write", refresh_summary)
        all_values_var.trace_add("write", refresh_summary)

        if len(df.columns) > 0:
            column_var.set(str(df.columns[0]))

        btns = ttk.Frame(outer)
        btns.pack(fill="x")

        def create_now():
            col = column_var.get()
            if not col:
                messagebox.showerror("No column", "Select a column.")
                return

            values = get_values_for_column(col)
            if not values:
                messagebox.showerror("No values", "Selected column has no non-empty values.")
                return

            if all_values_var.get():
                selected_values = values
            else:
                val = positive_var.get()
                if not val:
                    messagebox.showerror("No positive value", "Select a positive value.")
                    return
                selected_values = [val]

            try:
                info = summarize_one_vs_all_column(df, col)
                blocking = [w for w in info["warnings"] if w.startswith("BLOCK")]
                if blocking:
                    messagebox.showerror("Invalid column", "\n".join(blocking))
                    return

                if info["warnings"]:
                    if not messagebox.askyesno(
                        "Column warnings",
                        "Warnings were detected:\n\n"
                        + "\n".join(info["warnings"])
                        + "\n\nContinue anyway?"
                    ):
                        return

                if not messagebox.askyesno(
                    "Confirm one-vs-all creation",
                    f"Source dataset: {ds}\n"
                    f"Column: {col}\n"
                    f"Datasets to create: {len(selected_values)}\n\n"
                    "Existing output folders will not be overwritten.\n\nProceed?"
                ):
                    return

                created: list[str] = []
                failed: list[tuple[str, str]] = []

                for val in selected_values:
                    try:
                        out_dir = create_one_vs_all_dataset(
                            data_root_unc=self.data_root.get(),
                            source_dataset=ds,
                            column=col,
                            positive_value=val,
                        )
                        created.append(str(out_dir))
                    except Exception as e:
                        failed.append((str(val), str(e)))

                self.refresh_dataset_list(initial=False)

                msg: list[str] = []
                msg.append(f"Created: {len(created)}")
                for p in created[:12]:
                    msg.append(f"  + {p}")
                if len(created) > 12:
                    msg.append("  + (more omitted)")

                if failed:
                    msg.append("")
                    msg.append(f"Failed: {len(failed)}")
                    for val, err in failed[:12]:
                        msg.append(f"  ! {val}: {err}")
                    if len(failed) > 12:
                        msg.append("  ! (more omitted)")

                messagebox.showinfo(
                    "One-vs-all complete" if not failed else "Completed with errors",
                    "\n".join(msg),
                )

                if created and not failed:
                    win.destroy()

            except Exception as e:
                messagebox.showerror("Create error", str(e))

        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Create", command=create_now).pack(side="right", padx=6)

        refresh_summary()

    # ---------- multi-target checklist ----------

    def _update_selected_targets_label(self):
        if not self.selected_targets:
            self.selected_targets_label.set("(none)")
            return
        items = sorted(self.selected_targets)
        self.selected_targets_label.set(", ".join(items) if len(items) <= 4 else f"{len(items)} targets selected")

    def open_target_checklist(self):
        if not self.targets:
            messagebox.showerror("No targets available", "targets.json is missing or invalid for this dataset.")
            return

        win = tk.Toplevel(self)
        win.title("Select targets")
        win.geometry("420x520")
        win.transient(self)
        win.grab_set()

        header = ttk.Frame(win, padding=10)
        header.pack(fill="x")
        ttk.Label(header, text="Select one or more targets:", font=("Segoe UI", 10, "bold")).pack(anchor="w")

        search_var = tk.StringVar(value="")
        search_row = ttk.Frame(win, padding=(10, 0, 10, 10))
        search_row.pack(fill="x")
        ttk.Label(search_row, text="Filter").pack(side="left")
        search_entry = ttk.Entry(search_row, textvariable=search_var)
        search_entry.pack(side="left", fill="x", expand=True, padx=8)

        outer = ttk.Frame(win, padding=(10, 0, 10, 0))
        outer.pack(fill="both", expand=True)

        canvas = tk.Canvas(outer, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = ttk.Frame(canvas)
        inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def on_inner_configure(_evt=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_canvas_configure(evt):
            canvas.itemconfig(inner_id, width=evt.width)

        inner.bind("<Configure>", on_inner_configure)
        canvas.bind("<Configure>", on_canvas_configure)

        all_targets = sorted(self.targets.keys())
        var_by_target: dict[str, tk.BooleanVar] = {}
        row_widgets: dict[str, ttk.Checkbutton] = {}

        def rebuild_list(*_):
            filt = search_var.get().strip().lower()
            for t in all_targets:
                show = (filt in t.lower()) if filt else True
                w = row_widgets[t]
                if show:
                    w.pack(fill="x", anchor="w", padx=6, pady=2)
                else:
                    w.pack_forget()

        for t in all_targets:
            v = tk.BooleanVar(value=(t in self.selected_targets))
            var_by_target[t] = v
            cb = ttk.Checkbutton(inner, text=t, variable=v)
            row_widgets[t] = cb
            cb.pack(fill="x", anchor="w", padx=6, pady=2)

        search_var.trace_add("write", rebuild_list)

        btns = ttk.Frame(win, padding=10)
        btns.pack(fill="x")

        def select_all():
            for v in var_by_target.values():
                v.set(True)

        def select_none():
            for v in var_by_target.values():
                v.set(False)

        def apply_and_close():
            self.selected_targets = {t for t, v in var_by_target.items() if v.get()}
            self._update_selected_targets_label()
            win.destroy()

        ttk.Button(btns, text="All", command=select_all).pack(side="left")
        ttk.Button(btns, text="None", command=select_none).pack(side="left", padx=6)
        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Apply", command=apply_and_close).pack(side="right", padx=6)

        rebuild_list()
        search_entry.focus_set()

    # ---------- advanced-config HPO profiles ----------

    def _hparam_profiles_for_level(self, level: str) -> list[tuple[str, dict[str, Any]]]:
        if not self.hyperparam_grid.get():
            return [("", {})]

        lvl = level if level in SUPPORTED_LEVELS else "tile"

        if lvl == "tile":
            names = [n for n in sorted(self.selected_vit_hparam_profiles) if n in VIT_HPARAM_PROFILES]
            if not names:
                names = ["default"]
            return [(n, VIT_HPARAM_PROFILES[n]) for n in names]

        if lvl in ("slide", "patient"):
            names = [n for n in sorted(self.selected_mlp_hparam_profiles) if n in MLP_HPARAM_PROFILES]
            if not names:
                names = ["default"]
            return [(n, MLP_HPARAM_PROFILES[n]) for n in names]

        return [("", {})]

    def _preview_hparam_names_for_level(self, level: str) -> list[str]:
        return [name or "fixed" for name, _patch in self._hparam_profiles_for_level(level)]

    def _update_hparam_summary_label(self):
        if not self.hyperparam_grid.get():
            self.hyperparam_summary_label.set("(HPO off)")
            return

        v = sorted(self.selected_vit_hparam_profiles)
        m = sorted(self.selected_mlp_hparam_profiles)

        def short(items, maxn=3):
            if not items:
                return "none"
            if len(items) <= maxn:
                return ", ".join(items)
            return f"{len(items)} profiles"

        self.hyperparam_summary_label.set(f"ViT={short(v)} | MLP={short(m)}")

    def open_hparam_selector(self):
        win = tk.Toplevel(self)
        win.title("Select advanced-config HPO profiles")
        win.geometry("820x600")
        win.minsize(760, 520)
        win.transient(self)
        win.grab_set()

        outer = ttk.Frame(win, padding=10)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="Advanced-config HPO profiles",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(
            outer,
            text=(
                "Only critical architecture-specific knobs are modulated.\n"
                "Tile uses ViT profiles: max_lr, bag_size, vit.dropout, vit.n_layers.\n"
                "Slide/patient uses MLP profiles: max_lr, mlp.dropout, mlp.num_layers, mlp.dim_hidden."
            ),
        ).pack(anchor="w", pady=(0, 10))

        enabled_var = tk.BooleanVar(value=self.hyperparam_grid.get())

        enable_row = ttk.Frame(outer)
        enable_row.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(enable_row, text="Enable advanced-config HPO profiles", variable=enabled_var).pack(side="left")

        main = ttk.PanedWindow(outer, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=1)
        main.add(right, weight=1)

        vit_box = ttk.LabelFrame(left, text="Tile / ViT profiles")
        vit_box.pack(fill="both", expand=True, pady=(0, 8))

        mlp_box = ttk.LabelFrame(left, text="Slide/patient / MLP profiles")
        mlp_box.pack(fill="both", expand=True)

        vit_vars: dict[str, tk.BooleanVar] = {}
        mlp_vars: dict[str, tk.BooleanVar] = {}

        def add_profile_rows(parent, profiles, selected, var_map, architecture):
            for name, patch in profiles.items():
                row = ttk.Frame(parent)
                row.pack(fill="x", padx=8, pady=3)
                v = tk.BooleanVar(value=(name in selected))
                var_map[name] = v
                ttk.Checkbutton(row, text=name, variable=v).pack(side="left")

                if architecture == "vit":
                    desc = (
                        f"lr={patch.get('max_lr')}, "
                        f"bag={patch.get('bag_size')}, "
                        f"dropout={patch.get('vit', {}).get('dropout')}, "
                        f"layers={patch.get('vit', {}).get('n_layers')}"
                    )
                else:
                    desc = (
                        f"lr={patch.get('max_lr')}, "
                        f"dropout={patch.get('mlp', {}).get('dropout')}, "
                        f"layers={patch.get('mlp', {}).get('num_layers')}, "
                        f"hidden={patch.get('mlp', {}).get('dim_hidden')}"
                    )
                ttk.Label(row, text=desc).pack(side="left", padx=12)

        add_profile_rows(vit_box, VIT_HPARAM_PROFILES, self.selected_vit_hparam_profiles, vit_vars, "vit")
        add_profile_rows(mlp_box, MLP_HPARAM_PROFILES, self.selected_mlp_hparam_profiles, mlp_vars, "mlp")

        preview_box = ttk.LabelFrame(right, text="Current profile counts")
        preview_box.pack(fill="both", expand=True)

        preview_text = tk.Text(preview_box, height=20, wrap="word")
        preview_text.pack(fill="both", expand=True, padx=8, pady=8)

        def refresh_preview_text(*_):
            vit_sel = sorted(k for k, v in vit_vars.items() if v.get())
            mlp_sel = sorted(k for k, v in mlp_vars.items() if v.get())

            lines = []
            lines.append(f"HPO enabled: {'yes' if enabled_var.get() else 'no'}")
            lines.append("")
            lines.append(f"ViT profiles selected: {len(vit_sel)}")
            for n in vit_sel:
                lines.append(f"  - {n}")
            lines.append("")
            lines.append(f"MLP profiles selected: {len(mlp_sel)}")
            for n in mlp_sel:
                lines.append(f"  - {n}")
            lines.append("")
            lines.append("Experiment multiplier:")
            lines.append("  tile rows multiply by selected ViT profiles")
            lines.append("  slide/patient rows multiply by selected MLP profiles")
            lines.append("")
            lines.append("No full numeric Cartesian grid is exposed here; these are curated profiles only.")

            preview_text.delete("1.0", "end")
            preview_text.insert("1.0", "\n".join(lines))

        enabled_var.trace_add("write", refresh_preview_text)
        for v in list(vit_vars.values()) + list(mlp_vars.values()):
            v.trace_add("write", refresh_preview_text)
        refresh_preview_text()

        btns = ttk.Frame(outer)
        btns.pack(fill="x", pady=(10, 0))

        def select_default_three():
            for name, v in vit_vars.items():
                v.set(name in DEFAULT_SELECTED_VIT_HPARAM_PROFILES)
            for name, v in mlp_vars.items():
                v.set(name in DEFAULT_SELECTED_MLP_HPARAM_PROFILES)

        def select_default_only():
            for name, v in vit_vars.items():
                v.set(name == "default")
            for name, v in mlp_vars.items():
                v.set(name == "default")

        def apply_and_close():
            vit_sel = {k for k, v in vit_vars.items() if v.get()}
            mlp_sel = {k for k, v in mlp_vars.items() if v.get()}

            if enabled_var.get() and not vit_sel:
                messagebox.showerror("Invalid HPO", "Select at least one ViT profile, or disable HPO.")
                return
            if enabled_var.get() and not mlp_sel:
                messagebox.showerror("Invalid HPO", "Select at least one MLP profile, or disable HPO.")
                return

            self.hyperparam_grid.set(enabled_var.get())
            self.selected_vit_hparam_profiles = vit_sel or {"default"}
            self.selected_mlp_hparam_profiles = mlp_sel or {"default"}
            self._update_hparam_summary_label()
            self._update_grid_summary_label()
            self.refresh_preview()
            win.destroy()

        ttk.Button(btns, text="Default 3", command=select_default_three).pack(side="left")
        ttk.Button(btns, text="Default only", command=select_default_only).pack(side="left", padx=6)
        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Apply", command=apply_and_close).pack(side="right", padx=6)

    # ---------- grid selector ----------

    def _update_grid_summary_label(self):
        if not self.grid_mode.get():
            self.grid_summary_label.set("(grid off)")
            return

        ns = sorted(self.selected_n_splits)
        lv = sorted(self.selected_levels)
        se = sorted(self.selected_slide_encoders)
        pe = sorted(self.selected_patient_encoders)
        cs = sorted(self.selected_cv_strategies)
        exs = sorted(self.selected_extractors)

        def short(items, maxn=3):
            if len(items) <= maxn:
                return ", ".join(str(x) for x in items)
            return f"{len(items)}"

        hp = ""
        if self.hyperparam_grid.get():
            hp = f" | hp=ViT{len(self.selected_vit_hparam_profiles)}/MLP{len(self.selected_mlp_hparam_profiles)}"

        self.grid_summary_label.set(
            f"ex={short(exs)} | n={short(ns)} | lvl={short(lv)} | se={short(se)} | pe={short(pe)} | cv={short(cs)}{hp}"
        )

    def open_grid_selector(self):
        win = tk.Toplevel(self)
        win.title("Select grid knobs")
        win.geometry("1180x760")
        win.minsize(1000, 650)
        win.transient(self)
        win.grab_set()

        outer = ttk.Frame(win, padding=10)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="Grid mode knobs (multi-select)",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        compat_note = (
            "Universal slide encoder/extractor rules are enforced; encoder_compatibility.json can further restrict them"
            if self.encoder_compatibility is not None
            else "Universal slide encoder/extractor rules are enforced"
        )

        hp_note = (
            f"Advanced-config HPO is ON: tile uses {len(self.selected_vit_hparam_profiles)} ViT profile(s), "
            f"slide/patient uses {len(self.selected_mlp_hparam_profiles)} MLP profile(s)."
            if self.hyperparam_grid.get()
            else "Advanced-config HPO is OFF."
        )

        ttk.Label(
            outer,
            text=(
                "Validity rules:\n"
                "- tile → encoder forced to none\n"
                "- slide → uses slide encoders\n"
                "- patient → uses patient encoders\n"
                f"- {compat_note}\n"
                f"- {hp_note}"
            ),
        ).pack(anchor="w", pady=(0, 10))

        main = ttk.PanedWindow(outer, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=1)
        main.add(right, weight=1)

        # ---------------- LEFT SIDE: controls ----------------
        controls_canvas = tk.Canvas(left, highlightthickness=0)
        controls_scroll = ttk.Scrollbar(left, orient="vertical", command=controls_canvas.yview)
        controls_canvas.configure(yscrollcommand=controls_scroll.set)

        controls_scroll.pack(side="right", fill="y")
        controls_canvas.pack(side="left", fill="both", expand=True)

        controls_inner = ttk.Frame(controls_canvas)
        controls_window = controls_canvas.create_window((0, 0), window=controls_inner, anchor="nw")

        def _controls_on_inner_configure(_evt=None):
            controls_canvas.configure(scrollregion=controls_canvas.bbox("all"))

        def _controls_on_canvas_configure(evt):
            controls_canvas.itemconfig(controls_window, width=evt.width)

        controls_inner.bind("<Configure>", _controls_on_inner_configure)
        controls_canvas.bind("<Configure>", _controls_on_canvas_configure)

        # ---------------- n_splits ----------------
        box_ns = ttk.LabelFrame(controls_inner, text="n_splits")
        box_ns.pack(fill="x", pady=6)
        ns_vars: dict[int, tk.BooleanVar] = {}
        row = ttk.Frame(box_ns)
        row.pack(fill="x", padx=8, pady=6)
        for i, n in enumerate(range(2, 11)):
            v = tk.BooleanVar(value=(n in self.selected_n_splits))
            ns_vars[n] = v
            ttk.Checkbutton(row, text=str(n), variable=v).grid(
                row=i // 9, column=i % 9, sticky="w", padx=4
            )

        # ---------------- levels ----------------
        box_lv = ttk.LabelFrame(controls_inner, text="encoding_level")
        box_lv.pack(fill="x", pady=6)
        lv_vars: dict[str, tk.BooleanVar] = {}
        row2 = ttk.Frame(box_lv)
        row2.pack(fill="x", padx=8, pady=6)
        for i, lvl in enumerate(SUPPORTED_LEVELS):
            v = tk.BooleanVar(value=(lvl in self.selected_levels))
            lv_vars[lvl] = v
            ttk.Checkbutton(row2, text=lvl, variable=v).grid(
                row=0, column=i, sticky="w", padx=10
            )

        # ---------------- slide encoders ----------------
        box_se = ttk.LabelFrame(controls_inner, text="slide_encoder options")
        box_se.pack(fill="x", pady=6)
        se_vars: dict[str, tk.BooleanVar] = {}
        row3 = ttk.Frame(box_se)
        row3.pack(fill="x", padx=8, pady=6)
        grid_slide_encoders = [
            "none",
            *sorted(UNIVERSAL_SLIDE_ENCODER_ALLOWED_EXTRACTORS.keys()),
        ]

        for i, enc in enumerate(grid_slide_encoders):
            v = tk.BooleanVar(value=(enc in self.selected_slide_encoders))
            se_vars[enc] = v
            label = enc
            note = slide_encoder_note(enc)
            if note:
                label = f"{enc} ({note})"

            ttk.Checkbutton(row3, text=label, variable=v).grid(
                row=i // 2, column=i % 2, sticky="w", padx=8, pady=2
            )

        # ---------------- patient encoders ----------------
        box_pe = ttk.LabelFrame(controls_inner, text="patient_encoder options")
        box_pe.pack(fill="x", pady=6)
        pe_vars: dict[str, tk.BooleanVar] = {}
        row4 = ttk.Frame(box_pe)
        row4.pack(fill="x", padx=8, pady=6)
        for i, enc in enumerate(SUPPORTED_PATIENT_ENCODERS):
            v = tk.BooleanVar(value=(enc in self.selected_patient_encoders))
            pe_vars[enc] = v
            ttk.Checkbutton(row4, text=enc, variable=v).grid(
                row=i // 4, column=i % 4, sticky="w", padx=8, pady=2
            )

        # ---------------- extractors ----------------
        box_ex = ttk.LabelFrame(controls_inner, text="extractor options")
        box_ex.pack(fill="x", pady=6)

        available_extractors = list(self.extractor_cb["values"]) or STAMP_EXTRACTORS
        available_extractors = sorted(set(available_extractors), key=str.lower)

        ex_vars: dict[str, tk.BooleanVar] = {}
        row_ex = ttk.Frame(box_ex)
        row_ex.pack(fill="x", padx=8, pady=6)

        for i, ex in enumerate(available_extractors):
            v = tk.BooleanVar(value=(ex in self.selected_extractors))
            ex_vars[ex] = v
            ttk.Checkbutton(row_ex, text=ex, variable=v).grid(
                row=i // 4, column=i % 4, sticky="w", padx=8, pady=2
            )

        # ---------------- cv strategies ----------------
        box_cv = ttk.LabelFrame(controls_inner, text="cv_strategy labels")
        box_cv.pack(fill="both", expand=True, pady=6)

        local_cv_strategies = set(self.selected_cv_strategies)

        cv_list = tk.Listbox(box_cv, height=6)
        cv_list.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        cv_add_row = ttk.Frame(box_cv)
        cv_add_row.pack(fill="x", padx=8, pady=(0, 8))

        cv_add_var = tk.StringVar(value="")
        ttk.Entry(cv_add_row, textvariable=cv_add_var).pack(
            side="left", fill="x", expand=True
        )

        def add_cv():
            s = sanitize_experiment_component(cv_add_var.get())
            if not s:
                return
            local_cv_strategies.add(s)
            cv_add_var.set("")
            repop_cv()

        def remove_cv():
            sel = list(cv_list.curselection())
            if not sel:
                return
            for idx in reversed(sel):
                val = cv_list.get(idx)
                if val in local_cv_strategies and len(local_cv_strategies) > 1:
                    local_cv_strategies.remove(val)
            repop_cv()

        ttk.Button(cv_add_row, text="Add", command=add_cv).pack(side="left", padx=6)
        ttk.Button(cv_add_row, text="Remove", command=remove_cv).pack(side="left")

        # ---------------- RIGHT SIDE: preview ----------------
        preview_box = ttk.LabelFrame(right, text="Preview of experiments to be created")
        preview_box.pack(fill="both", expand=True)

        preview_summary_var = tk.StringVar(value="0 combinations")
        preview_header = ttk.Frame(preview_box)
        preview_header.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Label(preview_header, textvariable=preview_summary_var).pack(side="left")

        preview_cols = ("extractor", "n_splits", "cv", "level", "encoder", "hparam")
        preview_tree = ttk.Treeview(
            preview_box,
            columns=preview_cols,
            show="headings",
            height=24,
        )

        for c, title, w in [
            ("extractor", "Extractor", 140),
            ("n_splits", "n_splits", 75),
            ("cv", "CV", 100),
            ("level", "Level", 80),
            ("encoder", "Encoder", 130),
            ("hparam", "HParam", 120),
        ]:
            preview_tree.heading(c, text=title)
            preview_tree.column(c, width=w, anchor="w")

        preview_scroll = ttk.Scrollbar(
            preview_box, orient="vertical", command=preview_tree.yview
        )
        preview_tree.configure(yscrollcommand=preview_scroll.set)

        preview_tree.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=(0, 8))
        preview_scroll.pack(side="right", fill="y", padx=(0, 8), pady=(0, 8))

        def current_preview_rows() -> list[tuple[str, int, str, str, str, str]]:
            ns = {n for n, v in ns_vars.items() if v.get()}
            lv = {l for l, v in lv_vars.items() if v.get()}
            se = {e for e, v in se_vars.items() if v.get()}
            pe = {e for e, v in pe_vars.items() if v.get()}
            exs = {e for e, v in ex_vars.items() if v.get()}
            cvs = set(local_cv_strategies)

            return self._grid_preview_rows_from_selection(
                extractors=exs,
                n_splits_set=ns,
                levels=lv,
                slide_encoders=se,
                patient_encoders=pe,
                cv_strategies=cvs,
            )

        def refresh_grid_preview(*_):
            rows = current_preview_rows()

            for iid in preview_tree.get_children():
                preview_tree.delete(iid)

            for ex, n, cv, lvl, enc, hp in rows[:1000]:
                preview_tree.insert("", "end", values=(ex, n, cv, lvl, enc, hp))

            extra = ""
            if len(rows) > 1000:
                extra = f" (showing first 1000 of {len(rows)})"

            preview_summary_var.set(f"{len(rows)} combinations{extra}")

        def repop_cv():
            cv_list.delete(0, "end")
            for s in sorted(local_cv_strategies):
                cv_list.insert("end", s)
            refresh_grid_preview()

        # live update preview
        for v in ns_vars.values():
            v.trace_add("write", refresh_grid_preview)
        for v in lv_vars.values():
            v.trace_add("write", refresh_grid_preview)
        for v in se_vars.values():
            v.trace_add("write", refresh_grid_preview)
        for v in pe_vars.values():
            v.trace_add("write", refresh_grid_preview)
        for v in ex_vars.values():
            v.trace_add("write", refresh_grid_preview)

        repop_cv()

        # ---------------- buttons ----------------
        btns = ttk.Frame(outer)
        btns.pack(fill="x", pady=(10, 0))

        def apply_and_close():
            ns = {n for n, v in ns_vars.items() if v.get()}
            lv = {l for l, v in lv_vars.items() if v.get()}
            se = {e for e, v in se_vars.items() if v.get()}
            pe = {e for e, v in pe_vars.items() if v.get()}

            if not ns:
                messagebox.showerror("Invalid grid", "Select at least one n_splits.")
                return
            if not lv:
                messagebox.showerror("Invalid grid", "Select at least one encoding_level.")
                return
            if "slide" in lv and not {e for e in se if e != "none"}:
                messagebox.showerror("Invalid grid", "Select at least one real slide_encoder (not 'none').")
                return
            if "patient" in lv and not {e for e in pe if e != "none"}:
                messagebox.showerror("Invalid grid", "Select at least one real patient_encoder (not 'none').")
                return
            if not local_cv_strategies:
                messagebox.showerror("Invalid grid", "Add at least one cv_strategy.")
                return

            exs = {e for e, v in ex_vars.items() if v.get()}
            if not exs:
                messagebox.showerror("Invalid grid", "Select at least one extractor option.")
                return

            rows = current_preview_rows()
            if not rows:
                messagebox.showerror(
                    "Invalid grid",
                    "The current selections produce zero legal experiment combinations.\n\n"
                    "This is usually caused by encoder/extractor compatibility constraints."
                )
                return

            self.selected_extractors = exs
            self.selected_n_splits = ns
            self.selected_levels = lv
            self.selected_slide_encoders = se
            self.selected_patient_encoders = pe
            self.selected_cv_strategies = set(local_cv_strategies)
            self._update_grid_summary_label()
            win.destroy()

        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Apply", command=apply_and_close).pack(side="right", padx=6)

    # ---------- preview/create ----------

    def refresh_preview(self):
        try:
            ds = (self.dataset.get() or "").strip()
            ex = (self.extractor.get() or "").strip()
            if not ds:
                raise ValueError("No dataset selected.")
            if not ex:
                raise ValueError("No extractor selected.")

            self._update_feature_dir_display()
            self.refresh_dataset_assets_and_targets()

            # HARD FAIL if targets missing/invalid
            if not self.targets:
                raise FileNotFoundError("targets.json is missing or invalid for this dataset (REQUIRED).")
            
            selected_encoder = (
                self.slide_encoder.get() if self.encoding_level.get() == "slide"
                else self.patient_encoder.get() if self.encoding_level.get() == "patient"
                else "none"
            )

            if not is_encoder_extractor_allowed(
                self.encoder_compatibility,
                level=self.encoding_level.get(),
                encoder=selected_encoder,
                extractor=ex,
            ):
                raise ValueError(
                    f"Illegal extractor/encoder combination for this dataset: "
                    f"level={self.encoding_level.get()}, extractor={ex}, encoder={selected_encoder}"
                )

            assets = DatasetAssets(
                clini_table_unc=self.ds_clini.get() or None,
                slide_table_unc=self.ds_slides.get() or None,
                wsi_dir_unc=self.ds_wsi.get() or None,
                cache_dir_unc=self.ds_cache.get() or None,
                targets_path_unc=self.ds_targets_path.get() or None,
                note=self.ds_note.get() or "",
            )

            hp_name, hp_patch = self._hparam_profiles_for_level(self.encoding_level.get())[0]

            cfg = load_yaml(self.template_path.get())
            cfg2 = update_config(
                cfg,
                experiments_root_unc=str(self._experiments_root_path()),
                dataset=ds,
                feature_dataset=self._feature_source_dataset(ds),
                extractor=ex,
                target_key=self.target_key.get(),
                targets=self.targets,
                n_splits=self.n_splits.get(),
                wsl_distro=self.wsl_distro.get(),
                encoding_level=self.encoding_level.get(),
                slide_encoder=self.slide_encoder.get(),
                patient_encoder=self.patient_encoder.get(),
                cv_strategy=self.cv_strategy.get(),
                assets=assets,
                hyperparam_profile_name=hp_name,
                hyperparam_profile_patch=hp_patch,
            )

            y = yaml.safe_dump(cfg2, sort_keys=False)
            self.preview.delete("1.0", "end")
            if self.grid_mode.get():
                self.preview.insert("1.0", "# NOTE: Grid mode is ON; preview shows the current single-selection combination.\n\n")
            if self.hyperparam_grid.get():
                self.preview.insert("1.0", f"# NOTE: Advanced-config HPO is ON; preview shows profile: {hp_name or 'fixed'}\n")
            self.preview.insert("end", y)
        except Exception as e:
            self.preview.delete("1.0", "end")
            self.preview.insert("1.0", f"ERROR: {e}")

    def _grid_preview_rows_from_selection(
        self,
        *,
        extractors: set[str],
        n_splits_set: set[int],
        levels: set[str],
        slide_encoders: set[str],
        patient_encoders: set[str],
        cv_strategies: set[str],
    ) -> list[tuple[str, int, str, str, str, str]]:
        rows: list[tuple[str, int, str, str, str, str]] = []

        ex_list = sorted((x or "").strip() for x in extractors if (x or "").strip())
        ns_list = sorted(int(x) for x in n_splits_set)
        cv_list = sorted(sanitize_experiment_component(x) or "kfold" for x in cv_strategies)
        lvl_list = sorted(x for x in levels if x in SUPPORTED_LEVELS)

        se_list = sorted(
            e for e in slide_encoders
            if e in SUPPORTED_SLIDE_ENCODERS and e != "none"
        )
        pe_list = sorted(
            e for e in patient_encoders
            if e in SUPPORTED_PATIENT_ENCODERS and e != "none"
        )

        compatibility = self.encoder_compatibility

        for ex, n, cv, lvl in itertools.product(ex_list, ns_list, cv_list, lvl_list):
            ex = ex or "ctranspath"
            lvl = lvl if lvl in SUPPORTED_LEVELS else "tile"
            cv = sanitize_experiment_component(cv) or "kfold"

            hp_names = self._preview_hparam_names_for_level(lvl)

            if lvl == "tile":
                for hp in hp_names:
                    rows.append((ex, int(n), cv, lvl, "none", hp))

            elif lvl == "slide":
                for se in se_list:
                    if is_encoder_extractor_allowed(
                        compatibility,
                        level="slide",
                        encoder=se,
                        extractor=ex,
                    ):
                        for hp in hp_names:
                            rows.append((ex, int(n), cv, lvl, se, hp))

            elif lvl == "patient":
                for pe in pe_list:
                    if is_encoder_extractor_allowed(
                        compatibility,
                        level="patient",
                        encoder=pe,
                        extractor=ex,
                    ):
                        for hp in hp_names:
                            rows.append((ex, int(n), cv, lvl, pe, hp))

        return rows

    def _iter_grid_combos(self):
        ex_list = sorted(self.selected_extractors) if self.grid_mode.get() else [self.extractor.get()]
        ns_list = sorted(self.selected_n_splits) if self.grid_mode.get() else [int(self.n_splits.get())]
        cv_list = sorted(self.selected_cv_strategies) if self.grid_mode.get() else [self.cv_strategy.get()]
        lvl_list = sorted(self.selected_levels) if self.grid_mode.get() else [self.encoding_level.get()]

        if self.grid_mode.get():
            slide_list = sorted(
                e for e in self.selected_slide_encoders
                if e in SUPPORTED_SLIDE_ENCODERS and e != "none"
            )
            patient_list = sorted(
                e for e in self.selected_patient_encoders
                if e in SUPPORTED_PATIENT_ENCODERS and e != "none"
            )
        else:
            slide_list = [self.slide_encoder.get()]
            patient_list = [self.patient_encoder.get()]

        compatibility = self.encoder_compatibility

        for ex, n, cv, lvl in itertools.product(ex_list, ns_list, cv_list, lvl_list):
            ex = (ex or "").strip() or "ctranspath"
            lvl = lvl if lvl in SUPPORTED_LEVELS else "tile"
            cv = sanitize_experiment_component(cv) or "kfold"

            if lvl == "tile":
                for hp_name, hp_patch in self._hparam_profiles_for_level(lvl):
                    yield ex, n, cv, lvl, "none", "none", hp_name, hp_patch

            elif lvl == "slide":
                for se in slide_list:
                    se = se if se in SUPPORTED_SLIDE_ENCODERS else "none"
                    if is_encoder_extractor_allowed(
                        compatibility,
                        level="slide",
                        encoder=se,
                        extractor=ex,
                    ):
                        for hp_name, hp_patch in self._hparam_profiles_for_level(lvl):
                            yield ex, n, cv, lvl, se, "none", hp_name, hp_patch

            elif lvl == "patient":
                for pe in patient_list:
                    pe = pe if pe in SUPPORTED_PATIENT_ENCODERS else "none"
                    if is_encoder_extractor_allowed(
                        compatibility,
                        level="patient",
                        encoder=pe,
                        extractor=ex,
                    ):
                        for hp_name, hp_patch in self._hparam_profiles_for_level(lvl):
                            yield ex, n, cv, lvl, "none", pe, hp_name, hp_patch

    def create_experiment(self):
        try:
            # always refresh to avoid stale ds_* fields
            self.refresh_dataset_assets_and_targets()

            ds = (self.dataset.get() or "").strip()
            ex = (self.extractor.get() or "").strip()
            if not ds:
                messagebox.showerror("Dataset missing", "No dataset selected.")
                return
            if not ex:
                messagebox.showerror("Extractor missing", "No extractor selected.")
                return

            # HARD FAIL requirements
            if not self.targets:
                messagebox.showerror(
                    "Missing targets.json",
                    "targets.json is missing or invalid for this dataset (REQUIRED)."
                )
                return
            if not self.ds_clini.get() or not self.ds_slides.get():
                messagebox.showerror(
                    "Missing tables",
                    "clinical_for_stamp.csv and/or slides_for_stamp.csv missing."
                )
                return
            if not self.ds_cache.get():
                proceed = messagebox.askyesno(
                    "Cache dir missing",
                    "No cache_dir was found for this dataset.\n\n"
                    "This is normally required for preprocessing, but it is okay if you are "
                    "only creating crossval/statistics experiment configs from existing .h5 features.\n\n"
                    "Continue without cache_dir?"
                )
                if not proceed:
                    return
            if not self.ds_wsi.get():
                proceed = messagebox.askyesno(
                    "WSIs dir missing",
                    "No WSIs directory was found for this dataset.\n\n"
                    "This is normally required for preprocessing and heatmaps, but it is okay "
                    "if you are only creating crossval/statistics configs from existing .h5 features.\n\n"
                    "Continue without WSIs?"
                )
                if not proceed:
                    return

            # targets selection
            if self.multi_targets.get():
                targets = sorted(self.selected_targets)
                if not targets:
                    messagebox.showerror(
                        "No targets selected",
                        "Multi-target mode is enabled but no targets were selected."
                    )
                    return
            else:
                if not self.target_key.get():
                    messagebox.showerror(
                        "No target",
                        "No target selected (targets.json may be empty/invalid)."
                    )
                    return
                targets = [self.target_key.get()]

            assets = DatasetAssets(
                clini_table_unc=self.ds_clini.get() or None,
                slide_table_unc=self.ds_slides.get() or None,
                wsi_dir_unc=self.ds_wsi.get() or None,
                cache_dir_unc=self.ds_cache.get() or None,
                targets_path_unc=self.ds_targets_path.get() or None,
                note=self.ds_note.get() or "",
            )

            root_ext = self._experiments_root_path()

            created: list[Path] = []
            overwritten: list[Path] = []
            skipped_exists: list[Path] = []
            failed: list[tuple[str, str]] = []

            first_cfg_path_for_cmd: Path | None = None

            combos = list(self._iter_grid_combos())
            total_jobs = len(targets) * len(combos)

            if self.grid_mode.get() or self.hyperparam_grid.get():
                if not messagebox.askyesno(
                    "Confirm grid run",
                    f"Grid mode: {'ON' if self.grid_mode.get() else 'OFF'}\n"
                    f"Advanced-config HPO: {'ON' if self.hyperparam_grid.get() else 'OFF'}\n\n"
                    f"Targets: {len(targets)}\n"
                    f"Combinations: {len(combos)}\n"
                    f"Total YAMLs: {total_jobs}\n\nProceed?"
                ):
                    return

            for tgt in targets:
                for ex, n, cv, lvl, se, pe, hp_name, hp_patch in combos:
                    hp_label = hp_name or "fixed"
                    key = f"{tgt} | ex={ex} | n={n} cv={cv} lvl={lvl} se={se} pe={pe} hp={hp_label}"

                    selected_encoder = se if lvl == "slide" else pe if lvl == "patient" else "none"
                    if not is_encoder_extractor_allowed(
                        self.encoder_compatibility,
                        level=lvl,
                        encoder=selected_encoder,
                        extractor=ex,
                    ):
                        failed.append(
                            (key, "Illegal extractor/encoder combination per universal slide encoder rules")
                        )
                        continue

                    # feature preflight per extractor
                    feature_ds = self._feature_source_dataset(ds)
                    feat_dir = Path(to_extended_unc(derive_feature_dir_unc(str(root_ext), feature_ds, ex)))
                    if not feature_dir_has_features(feat_dir):
                        failed.append((key, f"No .h5 features found under: {feat_dir}"))
                        continue

                    # Eagle requires a second aggregate feature directory
                    if lvl == "slide" and se == "eagle":
                        eagle_agg_dir = Path(
                            to_extended_unc(
                                derive_feature_dir_unc(
                                    str(root_ext),
                                    feature_ds,
                                    DEFAULT_EAGLE_AGG_EXTRACTOR,
                                )
                            )
                        )
                        if not feature_dir_has_features(eagle_agg_dir):
                            failed.append(
                                (
                                    key,
                                    f"Eagle requires agg features, but no .h5 found under: {eagle_agg_dir}",
                                )
                            )
                            continue

                    try:
                        cfg = load_yaml(self.template_path.get())
                        cfg2 = update_config(
                            cfg,
                            experiments_root_unc=str(root_ext),
                            dataset=ds,
                            feature_dataset=self._feature_source_dataset(ds),
                            extractor=ex,
                            target_key=tgt,
                            targets=self.targets,
                            n_splits=int(n),
                            wsl_distro=self.wsl_distro.get(),
                            encoding_level=lvl,
                            slide_encoder=se,
                            patient_encoder=pe,
                            cv_strategy=cv,
                            assets=assets,
                            hyperparam_profile_name=hp_name,
                            hyperparam_profile_patch=hp_patch,
                        )

                        model_name = get_model_name(cfg2)
                        run_id = build_run_id(
                            cfg2,
                            n_splits=int(n),
                            cv_strategy=cv,
                            encoding_level=lvl,
                            slide_encoder=se,
                            patient_encoder=pe,
                        )

                        enc_folder = "none"
                        if lvl == "slide":
                            if se == "eagle":
                                enc_folder = sanitize_experiment_component(
                                    f"eagle_plus_{DEFAULT_EAGLE_AGG_EXTRACTOR}"
                                )
                            else:
                                enc_folder = sanitize_experiment_component(se or "none")
                        elif lvl == "patient":
                            enc_folder = sanitize_experiment_component(pe or "none")

                        exp_dir = (
                            Path(str(root_ext))
                            / ds
                            / sanitize_experiment_component(tgt)
                            / ex
                            / sanitize_experiment_component(lvl)
                            / enc_folder
                            / model_name
                            / run_id
                        )

                        exp_dir.mkdir(parents=True, exist_ok=True)
                        out_yaml = exp_dir / "config.yaml"

                        if out_yaml.exists() and self.block_overwrite.get():
                            skipped_exists.append(out_yaml)
                            continue

                        if out_yaml.exists() and not self.block_overwrite.get():
                            overwritten.append(out_yaml)
                        else:
                            created.append(out_yaml)

                        save_yaml(str(out_yaml), cfg2)

                        if first_cfg_path_for_cmd is None:
                            first_cfg_path_for_cmd = out_yaml

                    except Exception as e:
                        failed.append((key, str(e)))
                        continue

            if first_cfg_path_for_cmd is not None:
                self.stamp_cmd.set(
                    build_stamp_command(str(first_cfg_path_for_cmd), self.wsl_distro.get(), "crossval")
                )

            try:
                cache = load_metrics_cache(root_ext)

                for p in created:
                    add_incomplete_to_cache(cache, p)

                for p in overwritten:
                    add_incomplete_to_cache(cache, p)

                save_metrics_cache(root_ext, cache)
                self.load_metrics_from_cache()

            except Exception as e:
                messagebox.showwarning(
                    "Cache update warning",
                    f"Experiment YAMLs were created, but the metrics cache could not be updated:\n\n{e}"
                )

            lines: list[str] = []
            lines.append(f"Total intended YAMLs: {total_jobs}")
            if created:
                lines.append(f"Created: {len(created)}")
                if len(created) <= 8:
                    lines.extend([f"  + {p}" for p in created])
            if overwritten:
                lines.append(f"Overwritten: {len(overwritten)}")
                if len(overwritten) <= 8:
                    lines.extend([f"  ~ {p}" for p in overwritten])
            if skipped_exists:
                lines.append(f"Skipped (exists, overwrite blocked): {len(skipped_exists)}")
                if len(skipped_exists) <= 12:
                    lines.extend([f"  = {p}" for p in skipped_exists])
            if failed:
                lines.append(f"Failed: {len(failed)}")
                for k, err in failed[:10]:
                    lines.append(f"  ! {k}: {err}")
                if len(failed) > 10:
                    lines.append("  ! (more failures omitted)")

            messagebox.showinfo(
                "Done" if not failed else "Completed with errors",
                "\n".join(lines)
            )

        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ---------- metrics ----------

    def _get_selected_metric_rows(self) -> list[dict]:
        sel = self.tree.selection()
        if not sel:
            return []

        selected_csvs: list[str] = []
        for iid in sel:
            vals = self.tree.item(iid, "values")
            if vals:
                csv_path = vals[-1]
                if isinstance(csv_path, str) and csv_path:
                    selected_csvs.append(csv_path)

        selected_set = set(selected_csvs)
        return [r for r in self._all_metric_rows if str(r.get("csv_path", "")) in selected_set]
    
    def save_selected_experiment_list(self):
        rows = self._get_selected_metric_rows()

        if not rows:
            messagebox.showerror(
                "No selection",
                "Select one or more completed experiment rows first."
            )
            return

        default_name = "selected_experiments.txt"

        save_path = filedialog.asksaveasfilename(
            title="Save selected experiment list",
            initialdir=str(SCRIPT_DIR),
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[
                ("Text files", "*.txt"),
                ("List files", "*.list"),
                ("All files", "*.*"),
            ],
        )

        if not save_path:
            return

        filtered_rows = self._get_filtered_metric_rows()
        selected_csvs = {str(r.get("csv_path", "")) for r in rows}
        ordered_rows = [r for r in filtered_rows if str(r.get("csv_path", "")) in selected_csvs]

        try:
            with open(save_path, "w", encoding="utf-8") as f:
                for r in ordered_rows:
                    run_dir = str(r.get("run_dir", "")).strip()
                    if run_dir:
                        run_dir_linux = win_wsl_unc_to_linux(run_dir, self.wsl_distro.get())
                        f.write(run_dir_linux + "\n")

            messagebox.showinfo(
                "Saved",
                f"Saved {len(ordered_rows)} selected experiments to:\n{save_path}"
            )
        except Exception as e:
            messagebox.showerror("Save error", str(e))

    def clear_metrics_filters(self):
        self.metrics_filter_dataset.set("All")
        self.metrics_filter_target.set("All")
        self.metrics_filter_extractor.set("All")
        self.metrics_filter_level.set("All")
        self.metrics_filter_encoder.set("All")

    def _populate_metrics_filter_options(self, rows: list[dict]):
        def vals(key: str) -> list[str]:
            xs = sorted({str(r.get(key, "")).strip() for r in rows if str(r.get(key, "")).strip()}, key=str.lower)
            return ["All"] + xs

        current = {
            "dataset": self.metrics_filter_dataset.get() or "All",
            "target": self.metrics_filter_target.get() or "All",
            "extractor": self.metrics_filter_extractor.get() or "All",
            "level": self.metrics_filter_level.get() or "All",
            "encoder": self.metrics_filter_encoder.get() or "All",
        }

        self.metrics_dataset_cb["values"] = vals("dataset")
        self.metrics_target_cb["values"] = vals("target_name")
        self.metrics_extractor_cb["values"] = vals("extractor_name")
        self.metrics_level_cb["values"] = vals("encoding_level_name")
        self.metrics_encoder_cb["values"] = vals("encoder_name")

        if current["dataset"] not in self.metrics_dataset_cb["values"]:
            current["dataset"] = "All"
        if current["target"] not in self.metrics_target_cb["values"]:
            current["target"] = "All"
        if current["extractor"] not in self.metrics_extractor_cb["values"]:
            current["extractor"] = "All"
        if current["level"] not in self.metrics_level_cb["values"]:
            current["level"] = "All"
        if current["encoder"] not in self.metrics_encoder_cb["values"]:
            current["encoder"] = "All"

        self.metrics_filter_dataset.set(current["dataset"])
        self.metrics_filter_target.set(current["target"])
        self.metrics_filter_extractor.set(current["extractor"])
        self.metrics_filter_level.set(current["level"])
        self.metrics_filter_encoder.set(current["encoder"])

    def _get_filtered_metric_rows(self) -> list[dict]:
        # Regression outputs are deliberately excluded from the metrics leaderboard/export.
        # STAMP regression metrics are not used for model selection in this project.
        rows = [
            r for r in self._all_metric_rows
            if str(r.get("task", "")).strip().lower() != "regression"
        ]

        def match(row: dict, key: str, selected: str) -> bool:
            if not selected or selected == "All":
                return True
            return str(row.get(key, "")) == selected

        rows = [
            r for r in rows
            if match(r, "dataset", self.metrics_filter_dataset.get())
            and match(r, "target_name", self.metrics_filter_target.get())
            and match(r, "extractor_name", self.metrics_filter_extractor.get())
            and match(r, "encoding_level_name", self.metrics_filter_level.get())
            and match(r, "encoder_name", self.metrics_filter_encoder.get())
        ]

        def sort_key(r):
            # Primary model selection: stability-penalized macro-F1.
            # Tie-breakers: raw F1, balanced accuracy, AP, ROC.
            def neg_float(key: str, default: float = -1e9) -> float:
                try:
                    v = r.get(key)
                    if v is None or v == "":
                        return -default
                    return -float(v)
                except Exception:
                    return -default

            bal_acc = (
                r.get("positive_balanced_accuracy")
                if r.get("positive_balanced_accuracy") is not None
                else r.get("balanced_accuracy_macro")
            )
            try:
                bal_acc_sort = -float(bal_acc)
            except Exception:
                bal_acc_sort = 1e9

            return (
                neg_float("rank_score"),
                neg_float("f1_avg"),
                bal_acc_sort,
                neg_float("ap_avg"),
                neg_float("roc_avg"),
                str(r.get("experiment", "")),
            )

        rows.sort(key=sort_key)
        return rows

    def apply_metrics_filters(self):
        for iid in self.tree.get_children():
            self.tree.delete(iid)

        rows = self._get_filtered_metric_rows()

        def fmt(x):
            return f"{x:.3f}" if isinstance(x, (int, float)) else ""

        def fmt_int(x):
            return f"{int(x)}" if isinstance(x, (int, float)) else ""

        for rank_order, r in enumerate(rows, start=1):
            self.tree.insert(
                "",
                "end",
                values=(
                    r.get("experiment", ""),
                    r.get("target", ""),
                    r.get("class_info", ""),
                    r.get("n_classes", ""),
                    rank_order,
                    fmt(r.get("rank_score")),
                    fmt(r.get("f1_range")),
                    r.get("f1_stability", ""),
                    fmt(r.get("roc_avg")), fmt(r.get("roc_min")), fmt(r.get("roc_max")),
                    fmt(r.get("ap_avg")),  fmt(r.get("ap_min")),  fmt(r.get("ap_max")),
                    fmt(r.get("f1_avg")),  fmt(r.get("f1_min")),  fmt(r.get("f1_max")),
                    fmt(
                        r.get("positive_sensitivity")
                        if r.get("positive_sensitivity") is not None
                        else r.get("sensitivity_macro")
                    ),
                    fmt(
                        r.get("positive_specificity")
                        if r.get("positive_specificity") is not None
                        else r.get("specificity_macro")
                    ),
                    fmt(
                        r.get("positive_balanced_accuracy")
                        if r.get("positive_balanced_accuracy") is not None
                        else r.get("balanced_accuracy_macro")
                    ),
                    fmt(
                        r.get("positive_precision")
                        if r.get("positive_precision") is not None
                        else r.get("precision_macro")
                    ),
                    fmt(
                        r.get("positive_npv")
                        if r.get("positive_npv") is not None
                        else r.get("npv_macro")
                    ),
                    fmt(r.get("accuracy")),
                    fmt_int(r.get("count_total")),
                    fmt_int(r.get("pred_count")),
                    fmt_int(r.get("pred_splits")),
                    r.get("best_split", ""),
                    r.get("csv_path", ""),
                ),
            )


    def rescan_metrics_and_update_cache(self, full_rescan: bool = False):
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for iid in self.incomplete_tree.get_children():
            self.incomplete_tree.delete(iid)

        try:
            root = self._experiments_root_path()

            old_cache = load_metrics_cache(root)
            cached_completed_by_csv = {} if full_rescan else cache_completed_rows_by_csv(old_cache)
            cached_incomplete_by_config = {} if full_rescan else cache_incomplete_rows_by_config(old_cache)

            # completed = experiments with parseable aggregated stats
            metric_files = find_metrics_files(root)
            config_files = find_all_config_files(root)

            rows: list[dict] = []
            completed_experiments: set[str] = set()

            total_work = max(len(metric_files) + len(config_files), 1)
            progress_count = 0
            reused_completed = 0
            parsed_completed = 0
            failed_completed = 0
            reused_incomplete = 0
            rebuilt_incomplete = 0

            self.metrics_scan_progress.set(0.0)

            for f in metric_files:
                f_str = _cache_path_key(str(f))

                try:
                    if not full_rescan and f_str in cached_completed_by_csv:
                        row = dict(cached_completed_by_csv[f_str])
                        reused_completed += 1
                    else:
                        row = load_metrics_summary(f)

                        row["best_split"] = ""
                        row["best_checkpoint_path"] = ""
                        row["best_split_reason"] = ""

                        if str(f.name).endswith("_categorical-stats_aggregated.csv"):
                            individual_csv = find_individual_stats_csv(f)

                            if individual_csv is not None:
                                split_info = find_best_split_from_individual_stats(individual_csv)
                                row["best_split"] = split_info["best_split"] or ""
                                row["best_split_reason"] = split_info["reason"] or ""

                                if row["best_split"]:
                                    ckpt_info = find_checkpoint_for_split(Path(row["run_dir"]), row["best_split"])
                                    row["best_checkpoint_path"] = ckpt_info["best_checkpoint_path"] or ""

                                    if ckpt_info["reason"]:
                                        if row["best_split_reason"]:
                                            row["best_split_reason"] += f" | {ckpt_info['reason']}"
                                        else:
                                            row["best_split_reason"] = ckpt_info["reason"]
                            else:
                                row["best_split_reason"] = "individual categorical stats csv not found"

                        elif str(f.name).endswith("_regression-stats_aggregated.csv"):
                            row["best_split_reason"] = "regression best-split selection not supported yet"

                        parsed_completed += 1

                    rows.append(row)
                    if row.get("run_dir"):
                        completed_experiments.add(_cache_path_key(str(row["run_dir"])))
                    else:
                        completed_experiments.add(_cache_path_key(str(Path(f).parent.parent.parent)))

                except Exception as e:
                    failed_completed += 1
                    print(f"[metrics] failed to parse {f}: {e}")

                progress_count += 1
                self.metrics_scan_progress.set((progress_count / total_work) * 100.0)
                self.update_idletasks()

            # total = all config.yaml experiment dirs
            all_experiment_dirs = {_cache_path_key(str(p.parent)) for p in config_files}

            # incomplete = has config.yaml but no parseable aggregated stats
            incomplete_rows: list[dict] = []

            for cfg in config_files:
                run_dir = _cache_path_key(str(cfg.parent))

                if run_dir not in completed_experiments:
                    cfg_str = _cache_path_key(str(cfg))

                    if not full_rescan and cfg_str in cached_incomplete_by_config:
                        incomplete_rows.append(dict(cached_incomplete_by_config[cfg_str]))
                        reused_incomplete += 1
                    else:
                        incomplete_rows.append(build_incomplete_row_from_config(cfg))
                        rebuilt_incomplete += 1

                progress_count += 1
                self.metrics_scan_progress.set((progress_count / total_work) * 100.0)
                self.update_idletasks()

            self.metrics_completion_label.set(
                f"Completed: {len(completed_experiments)}/{len(all_experiment_dirs)}"
            )
            self.incomplete_count_label.set(f"Incomplete: {len(incomplete_rows)}")

            self.metrics_scan_progress.set(100.0)

            self._all_metric_rows = rows
            self._all_incomplete_rows = incomplete_rows

            cache = {
                "version": METRICS_CACHE_VERSION,
                "last_full_scan": datetime.now().isoformat(timespec="seconds") if full_rescan else old_cache.get("last_full_scan", ""),
                "last_smart_scan": datetime.now().isoformat(timespec="seconds"),
                "completed_rows": rows,
                "incomplete_rows": incomplete_rows,
            }
            save_metrics_cache(root, cache)

            self._populate_metrics_filter_options(rows)
            self.apply_metrics_filters()
            self._populate_incomplete_table()

            scan_label = "Full rescan" if full_rescan else "Smart scan"
            messagebox.showinfo(
                scan_label,
                "\n".join([
                    f"{scan_label} complete.",
                    "",
                    f"Completed experiments: {len(completed_experiments)}/{len(all_experiment_dirs)}",
                    f"Incomplete experiments: {len(incomplete_rows)}",
                    "",
                    f"Completed rows reused from cache: {reused_completed}",
                    f"Completed rows newly parsed: {parsed_completed}",
                    f"Completed rows failed to parse: {failed_completed}",
                    "",
                    f"Incomplete rows reused from cache: {reused_incomplete}",
                    f"Incomplete rows rebuilt: {rebuilt_incomplete}",
                ])
            )

        except Exception as e:
            messagebox.showerror("Metrics error", str(e))


    def write_metrics_report_tables(self, save_path: str, export_rows: list[dict[str, Any]]) -> list[Path]:
        """
        Build compact, publication-oriented companion tables from the ranked export.

        Outputs are intentionally narrow:
        - regression rows are removed immediately;
        - one best tile-level model per target;
        - one best slide-level model per target;
        - one compact paired tile-vs-slide comparison;
        - compact figures for manuscript inspection.
        """
        if not export_rows:
            return []

        base_path = Path(save_path)
        report_dir = base_path.with_name(f"{base_path.stem}_paper_report")
        report_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(export_rows).copy()
        if df.empty:
            return []

        # Hard drop regression. STAMP regression outputs are not part of this report.
        if "task" in df.columns:
            df = df[df["task"].astype(str).str.strip().str.lower() != "regression"].copy()

        if df.empty:
            readme = report_dir / "report_README.md"
            readme.write_text(
                "# STAMP compact report tables\n\n"
                "No classification rows were available after excluding regression outputs.\n",
                encoding="utf-8",
            )
            return [readme]

        # Defensive guard for duplicate labels from old exports/manual edits.
        df = df.loc[:, ~df.columns.duplicated()].copy()

        numeric_cols = [
            "rank_order", "rank_score", "f1_range", "roc_avg", "ap_avg", "f1_avg",
            "sensitivity_macro", "specificity_macro", "balanced_accuracy_macro",
            "positive_sensitivity", "positive_specificity", "positive_precision",
            "positive_npv", "positive_f1", "positive_support", "pred_count",
            "pred_splits", "count_total", "n_classes", "accuracy",
        ]
        for c in numeric_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        if "rank_order" not in df.columns:
            df.insert(0, "rank_order", range(1, len(df) + 1))
        df = df.sort_values("rank_order", kind="stable").reset_index(drop=True)

        # Normalise expected metadata columns.
        if "target_name" not in df.columns:
            df["target_name"] = df["target"] if "target" in df.columns else ""
        if "target" not in df.columns:
            df["target"] = df["target_name"]
        if "dataset" not in df.columns:
            df["dataset"] = ""
        if "encoding_level_name" not in df.columns:
            df["encoding_level_name"] = ""
        if "extractor_name" not in df.columns:
            df["extractor_name"] = ""
        if "encoder_name" not in df.columns:
            df["encoder_name"] = ""
        if "positive_class" not in df.columns:
            df["positive_class"] = ""
        if "f1_stability" not in df.columns:
            df["f1_stability"] = ""

        def infer_model_family(experiment: Any) -> str:
            parts = str(experiment or "").replace("\\", "/").split("/")
            # Expected: dataset/target/extractor/level/encoder/model/run_id
            if len(parts) >= 7:
                return parts[-2]
            return ""

        if "model_family" not in df.columns:
            df["model_family"] = df.get("experiment", "").map(infer_model_family)

        def compact_model(row: pd.Series) -> str:
            """A short model label suitable for a manuscript table."""
            level = str(row.get("encoding_level_name", "")).strip().lower()
            extractor = str(row.get("extractor_name", "")).strip()
            encoder = str(row.get("encoder_name", "")).strip()
            model = str(row.get("model_family", "")).strip()
            if level == "tile":
                return " + ".join(x for x in [extractor, model] if x)
            if level == "slide":
                enc = encoder if encoder and encoder.lower() != "none" else "slide"
                return " + ".join(x for x in [extractor, enc, model] if x)
            return " + ".join(x for x in [extractor, level, encoder, model] if x)

        df["model"] = df.apply(compact_model, axis=1)

        def fallback_metric(row: pd.Series, primary: str, fallback: str) -> Any:
            val = row.get(primary, None)
            if pd.isna(val) and fallback in row.index:
                return row.get(fallback, None)
            return val

        def best_per_target(level: str) -> pd.DataFrame:
            gdf = df[df["encoding_level_name"].astype(str).str.strip().str.lower() == level].copy()
            if gdf.empty:
                return pd.DataFrame()

            # Best model per dataset + target by the exported rank order.
            best = (
                gdf.sort_values("rank_order", kind="stable")
                   .groupby(["dataset", "target_name"], dropna=False, sort=False, as_index=False)
                   .head(1)
                   .copy()
            )

            # Order the publication table by model-selection score, then target.
            best = best.sort_values(
                ["rank_score", "target_name"],
                ascending=[False, True],
                kind="stable",
            ).reset_index(drop=True)
            best.insert(0, "report_rank", range(1, len(best) + 1))
            return best

        tile_best = best_per_target("tile")
        slide_best = best_per_target("slide")

        def make_compact_level_table(best: pd.DataFrame) -> pd.DataFrame:
            if best.empty:
                return pd.DataFrame(columns=[
                    "target", "positive_class", "n", "model", "rank_score",
                    "macro_f1", "roc_auc", "pr_auc", "sens", "spec", "stability",
                ])

            out = pd.DataFrame()
            out["target"] = best["target_name"].astype(str)
            out["positive_class"] = best.get("positive_class", "")
            # Prefer pred_count because it reflects actual evaluable prediction rows.
            if "pred_count" in best.columns:
                out["n"] = best["pred_count"]
            elif "count_total" in best.columns:
                out["n"] = best["count_total"]
            else:
                out["n"] = ""
            out["model"] = best["model"]
            out["rank_score"] = best.get("rank_score", "")
            out["macro_f1"] = best.get("f1_avg", "")
            out["roc_auc"] = best.get("roc_avg", "")
            out["pr_auc"] = best.get("ap_avg", "")

            # For binary clinical targets, positive-class sens/spec is generally more interpretable.
            # If positive-class fields are absent, fall back to macro sens/spec.
            sens = []
            spec = []
            for _, r in best.iterrows():
                sens.append(fallback_metric(r, "positive_sensitivity", "sensitivity_macro"))
                spec.append(fallback_metric(r, "positive_specificity", "specificity_macro"))
            out["sens"] = sens
            out["spec"] = spec
            out["stability"] = best.get("f1_stability", "")

            # Round metrics for compact manuscript-ready CSVs.
            metric_cols = ["rank_score", "macro_f1", "roc_auc", "pr_auc", "sens", "spec"]
            for c in metric_cols:
                out[c] = pd.to_numeric(out[c], errors="coerce").round(3)
            out["n"] = pd.to_numeric(out["n"], errors="coerce").astype("Int64")
            return out

        table_tile = make_compact_level_table(tile_best)
        table_slide = make_compact_level_table(slide_best)

        # Compact paired comparison: one row per target with the best tile and best slide model.
        def cmp_source(best: pd.DataFrame, prefix: str) -> pd.DataFrame:
            if best.empty:
                return pd.DataFrame(columns=["dataset", "target_name"])
            keep = [
                "dataset", "target_name", "positive_class", "pred_count", "count_total",
                "model", "rank_score", "f1_avg", "roc_avg", "ap_avg", "balanced_accuracy_macro",
            ]
            keep = [c for c in keep if c in best.columns]
            out = best[keep].copy()
            rename = {c: f"{prefix}_{c}" for c in keep if c not in {"dataset", "target_name"}}
            return out.rename(columns=rename)

        tile_cmp = cmp_source(tile_best, "tile")
        slide_cmp = cmp_source(slide_best, "slide")
        compare = pd.merge(tile_cmp, slide_cmp, on=["dataset", "target_name"], how="outer")

        if "tile_positive_class" in compare.columns and "slide_positive_class" in compare.columns:
            compare["positive_class"] = compare["tile_positive_class"].combine_first(compare["slide_positive_class"])
        elif "tile_positive_class" in compare.columns:
            compare["positive_class"] = compare["tile_positive_class"]
        elif "slide_positive_class" in compare.columns:
            compare["positive_class"] = compare["slide_positive_class"]
        else:
            compare["positive_class"] = ""

        if "tile_pred_count" in compare.columns and "slide_pred_count" in compare.columns:
            compare["n"] = compare["tile_pred_count"].combine_first(compare["slide_pred_count"])
        elif "tile_pred_count" in compare.columns:
            compare["n"] = compare["tile_pred_count"]
        elif "slide_pred_count" in compare.columns:
            compare["n"] = compare["slide_pred_count"]
        else:
            compare["n"] = ""

        for metric in ["rank_score", "f1_avg", "roc_avg", "ap_avg", "balanced_accuracy_macro"]:
            tile_col = f"tile_{metric}"
            slide_col = f"slide_{metric}"
            if tile_col in compare.columns and slide_col in compare.columns:
                compare[f"delta_{metric}"] = compare[slide_col] - compare[tile_col]

        def winner_from_delta(x: Any) -> str:
            if pd.isna(x):
                return "missing_pair"
            if x > 0:
                return "slide"
            if x < 0:
                return "tile"
            return "tie"

        if "delta_rank_score" in compare.columns:
            compare["winner"] = compare["delta_rank_score"].map(winner_from_delta)
            compare = compare.sort_values(
                ["delta_rank_score", "target_name"],
                ascending=[False, True],
                kind="stable",
            ).reset_index(drop=True)
        else:
            compare["winner"] = "missing_pair"
            compare = compare.sort_values("target_name", kind="stable").reset_index(drop=True)

        table_compare = pd.DataFrame()
        table_compare["target"] = compare["target_name"].astype(str)
        table_compare["positive_class"] = compare.get("positive_class", "")
        table_compare["n"] = pd.to_numeric(compare.get("n", ""), errors="coerce").astype("Int64")
        table_compare["tile_model"] = compare.get("tile_model", "")
        table_compare["tile_score"] = compare.get("tile_rank_score", "")
        table_compare["slide_model"] = compare.get("slide_model", "")
        table_compare["slide_score"] = compare.get("slide_rank_score", "")
        table_compare["delta_score"] = compare.get("delta_rank_score", "")
        table_compare["tile_f1"] = compare.get("tile_f1_avg", "")
        table_compare["slide_f1"] = compare.get("slide_f1_avg", "")
        table_compare["winner"] = compare.get("winner", "")

        for c in ["tile_score", "slide_score", "delta_score", "tile_f1", "slide_f1"]:
            table_compare[c] = pd.to_numeric(table_compare[c], errors="coerce").round(3)

        summary_records: list[dict[str, Any]] = []
        if not table_compare.empty:
            paired = table_compare["delta_score"].notna()
            summary_records.append({
                "targets_with_tile_or_slide": int(len(table_compare)),
                "paired_tile_and_slide_targets": int(paired.sum()),
                "slide_wins": int((table_compare["winner"] == "slide").sum()),
                "tile_wins": int((table_compare["winner"] == "tile").sum()),
                "ties": int((table_compare["winner"] == "tie").sum()),
                "missing_pairs": int((table_compare["winner"] == "missing_pair").sum()),
                "mean_delta_rank_score": round(float(table_compare.loc[paired, "delta_score"].mean()), 3) if paired.any() else None,
                "median_delta_rank_score": round(float(table_compare.loc[paired, "delta_score"].median()), 3) if paired.any() else None,
            })
        table_level_summary = pd.DataFrame(summary_records)

        outputs: list[Path] = []
        tables = [
            ("table_1_tile_best_per_target_compact.csv", table_tile),
            ("table_2_slide_best_per_target_compact.csv", table_slide),
            ("table_3_tile_vs_slide_comparison_compact.csv", table_compare),
            ("table_4_level_comparison_summary_compact.csv", table_level_summary),
        ]

        for filename, table in tables:
            out_path = report_dir / filename
            table.to_csv(out_path, index=False)
            outputs.append(out_path)

        # Figures: compact manuscript delta bar chart and optional square scatter.
        try:
            plot_df = table_compare.dropna(subset=["delta_score"]).copy() if "delta_score" in table_compare.columns else pd.DataFrame()
            if not plot_df.empty:
                import matplotlib.pyplot as plt
                plot_df = plot_df.sort_values("delta_score", ascending=False, kind="stable").reset_index(drop=True)
                full_labels = plot_df["target"].astype(str).tolist()
                xvals = plot_df["delta_score"].astype(float).tolist()

                import textwrap

                def target_axis_label(raw: str) -> str:
                    """
                    Keep the real target name visible, but make it readable in a figure.
                    This intentionally does NOT replace labels with T01/T02 IDs.
                    """
                    s = str(raw or "").strip()

                    # Remove only boilerplate suffixes that do not change target identity.
                    for suffix in ["_duration_class", "_class", "_label"]:
                        if s.endswith(suffix):
                            s = s[: -len(suffix)]

                    s = s.replace("_", " ")

                    # Restore common clinical abbreviations.
                    replacements = {
                        "pfs": "PFS",
                        "os": "OS",
                        "ihc": "IHC",
                        "fish": "FISH",
                        "ipi": "IPI",
                        "ldh": "LDH",
                        "ecog": "ECOG",
                        "myc": "MYC",
                        "bcl2": "BCL2",
                        "bcl6": "BCL6",
                        "hans": "HANS",
                    }
                    for old_term, new_term in replacements.items():
                        s = re.sub(rf"\b{old_term}\b", new_term, s, flags=re.IGNORECASE)

                    # Use compact symbols for common threshold words.
                    s = re.sub(r"\bge\b", "≥", s, flags=re.IGNORECASE)
                    s = re.sub(r"\blt\b", "<", s, flags=re.IGNORECASE)
                    s = re.sub(r"\byr\b", "yr", s, flags=re.IGNORECASE)
                    s = re.sub(r"\s+", " ", s).strip()

                    # Wrap rather than truncate: target identity stays visible.
                    return textwrap.fill(s, width=28, break_long_words=False, break_on_hyphens=False)

                tick_labels = [target_axis_label(x) for x in full_labels]

                # Figure 1: horizontal bar chart with visible target names.
                # Height scales with target count so the chart is readable without becoming comically thin.
                n_targets = len(plot_df)
                fig_w = 9.4
                fig_h = min(11.5, max(4.8, 0.42 * n_targets + 2.2))
                fig, ax = plt.subplots(figsize=(fig_w, fig_h))

                y_pos = list(range(n_targets))
                ax.barh(y_pos, xvals)
                ax.axvline(0, linewidth=1)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(tick_labels, fontsize=8)
                ax.invert_yaxis()
                ax.set_xlabel("Slide − tile rank score")
                ax.set_ylabel("Target")
                ax.set_title("Slide-level benefit over tile-level model by target")
                ax.margins(y=0.01)
                fig.subplots_adjust(left=0.33, right=0.98, top=0.90, bottom=0.13)

                fig1_path = report_dir / "figure_1_tile_vs_slide_rank_score_delta.png"
                fig.savefig(fig1_path, dpi=300)
                plt.close(fig)
                outputs.append(fig1_path)

                scatter_df = table_compare.dropna(subset=["tile_score", "slide_score"]).copy()
                if not scatter_df.empty:
                    tx = scatter_df["tile_score"].astype(float)
                    sy = scatter_df["slide_score"].astype(float)
                    lo = float(min(tx.min(), sy.min()))
                    hi = float(max(tx.max(), sy.max()))
                    pad = max(0.02, (hi - lo) * 0.05)
                    lo -= pad
                    hi += pad

                    fig, ax = plt.subplots(figsize=(5.2, 5.2))
                    ax.scatter(tx, sy)
                    ax.plot([lo, hi], [lo, hi], linewidth=1)
                    ax.set_xlim(lo, hi)
                    ax.set_ylim(lo, hi)
                    ax.set_xlabel("Best tile rank score")
                    ax.set_ylabel("Best slide rank score")
                    ax.set_title("Best tile vs best slide")
                    fig.tight_layout()
                    fig2_path = report_dir / "figure_2_tile_vs_slide_rank_score_scatter.png"
                    fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
                    plt.close(fig)
                    outputs.append(fig2_path)

        except Exception as e:
            warning_path = report_dir / "figure_generation_warning.txt"
            warning_path.write_text(f"Figure generation skipped/failed: {e}\n", encoding="utf-8")
            outputs.append(warning_path)

        readme = report_dir / "report_README.md"
        readme.write_text(
            "# STAMP compact report tables\n\n"
            f"Source export: `{base_path.name}`\n\n"
            "Regression rows are excluded from the exported leaderboard and from these report tables. "
            "Only classification rows are used. The full exported CSV remains the all-combinations supplement.\n\n"
            "Model selection rule:\n\n"
            "`rank_score = f1_avg - 0.5 * (f1_max - f1_min)`\n\n"
            "For each target, the report keeps only the best row by rank_order separately within tile-level and slide-level models.\n\n"
            "Generated compact tables:\n\n"
            "1. `table_1_tile_best_per_target_compact.csv` — best tile-level model per target; 11 manuscript columns only.\n"
            "2. `table_2_slide_best_per_target_compact.csv` — best slide-level model per target; 11 manuscript columns only.\n"
            "3. `table_3_tile_vs_slide_comparison_compact.csv` — compact paired comparison of best tile and best slide model per target.\n"
            "4. `table_4_level_comparison_summary_compact.csv` — compact count of slide wins, tile wins, ties, and rank-score deltas.\n\n"
            "Generated compact figures, when matplotlib is available:\n\n"
            "- `figure_1_tile_vs_slide_rank_score_delta.png` — horizontal target-wise slide-minus-tile rank-score bar chart with visible target names.\n"
            "- `figure_2_tile_vs_slide_rank_score_scatter.png` — optional scatter plot of best tile vs best slide rank score.\n"
                        "Interpretation: positive delta values favour slide-level modelling; negative values favour tile-level modelling.\n",
            encoding="utf-8",
        )
        outputs.append(readme)

        return outputs


    def export_filtered_metrics_csv(self):
        rows = self._get_filtered_metric_rows()
        rows = [
            r for r in rows
            if str(r.get("task", "")).strip().lower() != "regression"
        ]

        if not rows:
            messagebox.showerror("No rows", "There are no classification rows to export in the current filtered view.")
            return

        messagebox.showwarning(
            "Exporting filtered classification table",
            "You are exporting the classification table as currently filtered.\n\n"
            "Regression rows are ignored. Only visible classification rows will be written to CSV."
        )

        default_path = SCRIPT_DIR / "filtered_metrics_export.csv"

        save_path = filedialog.asksaveasfilename(
            title="Save filtered metrics CSV",
            initialdir=str(SCRIPT_DIR),
            initialfile=default_path.name,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )

        if not save_path:
            return

        try:
            export_rows = []
            for rank_order, r in enumerate(rows, start=1):
                export_rows.append({
                    "experiment": r.get("experiment", ""),
                    "target": r.get("target", ""),
                    "class_info": r.get("class_info", ""),
                    "n_classes": r.get("n_classes", ""),
                    "rank_order": rank_order,
                    "rank_score": r.get("rank_score", ""),
                    "f1_range": r.get("f1_range", ""),
                    "f1_stability": r.get("f1_stability", ""),
                    "roc_avg": r.get("roc_avg", ""),
                    "roc_min": r.get("roc_min", ""),
                    "roc_max": r.get("roc_max", ""),
                    "ap_avg": r.get("ap_avg", ""),
                    "ap_min": r.get("ap_min", ""),
                    "ap_max": r.get("ap_max", ""),
                    "f1_avg": r.get("f1_avg", ""),
                    "f1_min": r.get("f1_min", ""),
                    "f1_max": r.get("f1_max", ""),
                    "sensitivity_macro": r.get("sensitivity_macro", ""),
                    "specificity_macro": r.get("specificity_macro", ""),
                    "balanced_accuracy_macro": r.get("balanced_accuracy_macro", ""),
                    "precision_macro": r.get("precision_macro", ""),
                    "npv_macro": r.get("npv_macro", ""),
                    "positive_class": r.get("positive_class", ""),
                    "positive_sensitivity": r.get("positive_sensitivity", ""),
                    "positive_specificity": r.get("positive_specificity", ""),
                    "positive_balanced_accuracy": r.get("positive_balanced_accuracy", ""),
                    "positive_precision": r.get("positive_precision", ""),
                    "positive_npv": r.get("positive_npv", ""),
                    "positive_f1": r.get("positive_f1", ""),
                    "positive_support": r.get("positive_support", ""),
                    "positive_tp": r.get("positive_tp", ""),
                    "positive_fn": r.get("positive_fn", ""),
                    "positive_fp": r.get("positive_fp", ""),
                    "positive_tn": r.get("positive_tn", ""),
                    "accuracy": r.get("accuracy", ""),
                    "pred_count": r.get("pred_count", ""),
                    "pred_splits": r.get("pred_splits", ""),
                    "per_class_sens_spec_display": r.get("per_class_sens_spec_display", ""),
                    "per_class_sens_spec_json": json.dumps(r.get("per_class_sens_spec", {}), sort_keys=True),
                    "pred_metrics_note": r.get("pred_metrics_note", ""),
                    "count_total": r.get("count_total", ""),
                    "best_split": r.get("best_split", ""),
                    "best_checkpoint_path": r.get("best_checkpoint_path", ""),
                    "best_split_reason": r.get("best_split_reason", ""),
                    "csv_path": r.get("csv_path", ""),
                    "dataset": r.get("dataset", ""),
                    "target_name": r.get("target_name", ""),
                    "extractor_name": r.get("extractor_name", ""),
                    "encoding_level_name": r.get("encoding_level_name", ""),
                    "encoder_name": r.get("encoder_name", ""),
                    "task": r.get("task", ""),
                })

            pd.DataFrame(export_rows).to_csv(save_path, index=False)
            report_outputs = self.write_metrics_report_tables(save_path, export_rows)

            report_msg = ""
            if report_outputs:
                report_dir = report_outputs[0].parent
                report_msg = f"\n\nCompanion report tables written to:\n{report_dir}"

            messagebox.showinfo(
                "Export complete",
                f"Exported {len(export_rows)} filtered classification rows to:\n{save_path}" + report_msg
            )
        except Exception as e:
            messagebox.showerror("Export error", str(e))

    def open_selected_crossval_folder(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showerror("No selection", "Select an experiment row first.")
            return

        vals = self.tree.item(sel[0], "values")
        csv_path = vals[-1]
        if not isinstance(csv_path, str) or not csv_path:
            messagebox.showerror("No path", "Selected row does not contain a CSV path.")
            return

        try:
            p = Path(to_extended_unc(csv_path))
            crossval_dir = p.parents[1]  # .../cross_val_output/statistics/file.csv -> cross_val_output

            if not crossval_dir.exists():
                messagebox.showerror("Missing folder", f"Cross-val folder not found:\n{crossval_dir}")
                return

            subprocess.Popen(["explorer.exe", str(crossval_dir)])
        except Exception as e:
            messagebox.showerror("Open folder error", str(e))

    def copy_selected_crossval_path(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showerror("No selection", "Select an experiment row first.")
            return

        vals = self.tree.item(sel[0], "values")
        csv_path = vals[-1]

        if not isinstance(csv_path, str) or not csv_path.strip():
            messagebox.showerror("No path", "Selected row does not contain a CSV path.")
            return

        try:
            csv_path = csv_path.strip()

            # Derive:
            # .../cross_val_output/statistics/file.csv
            # -> .../cross_val_output
            p = Path(csv_path)
            crossval_dir = p.parents[1]

            # Clipboard should get Explorer-friendly path, not \\?\UNC\...
            explorer_path = from_extended_unc(str(crossval_dir))

            self.clipboard_clear()
            self.clipboard_append(explorer_path)
            self.update()

            messagebox.showinfo(
                "Copied",
                "Cross-val path copied to clipboard:\n\n"
                f"{explorer_path}"
            )

        except Exception as e:
            messagebox.showerror("Copy cross-val path error", str(e))

    def on_metrics_select(self, event):
        sel = self.tree.selection()
        if not sel:
            return
        vals = self.tree.item(sel[0], "values")
        csv_path = vals[-1]
        if not isinstance(csv_path, str) or not csv_path:
            return

        try:
            p = Path(to_extended_unc(csv_path))
            run_dir = p.parents[2]  # .../<run_id>/cross_val_output/statistics/file.csv
            cfg_path = run_dir / "config.yaml"
            if cfg_path.exists():
                self.stamp_cmd.set(build_stamp_command(str(cfg_path), self.wsl_distro.get(), "crossval"))
        except Exception:
            pass

if __name__ == "__main__":
    # Windows deps:
    #   pip install pyyaml pandas
    App().mainloop()
