from __future__ import annotations

import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1

DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "project": {
        "name": "HAEOS_Multimodal_Project",
        "output_root": ".multimodal_experiments",
        "execution_backend": "native",
        "wsl_distro": "Ubuntu-22.04",
        "wsl_python": "python3",
    },
    "data": {
        "dataset": "",
        "preprocessing_root": "",
        "clinical_table": "",
        "slide_table": "",
        "targets_file": "",
        "feature_set_file": "",
        "clinical_patient_id_column": "PATIENT",
        "slide_patient_id_column": "PATIENT",
        "slide_filename_column": "FILENAME",
        "require_all_slide_files": False,
    },
    "cv": {
        "n_splits": 5,
        "seed": 42,
        "shuffle": True,
    },
    "training": {
        "max_epochs": 100,
        "patience": 20,
        "batch_size": 16,
        "bag_size": 512,
        "learning_rate": 1.0e-4,
        "weight_decay": 1.0e-4,
        "num_workers": 0,
        "mixed_precision": True,
        "class_weight": "balanced",
        "bootstrap_iterations": 500,
        "device": "auto",
        "early_stop_min_delta": 1.0e-4,
    },
    "models": {
        "vit": {
            "dim_model": 512,
            "dim_feedforward": 512,
            "n_heads": 8,
            "n_layers": 2,
            "dropout": 0.25,
            "use_alibi": False,
        },
        "trans_mil": {
            "dim_hidden": 512,
            "dropout": 0.25,
        },
        "mlp": {
            "dim_hidden": 512,
            "num_layers": 2,
            "dropout": 0.25,
        },
        "clinical": {
            "dim_hidden": 128,
            "num_layers": 2,
            "dropout": 0.25,
        },
        "fusion": {
            "dim_hidden": 256,
            "num_layers": 2,
            "dropout": 0.25,
            "projection_dim": 256,
        },
    },
    "image_sources": {},
    "clinical_feature_sets": {},
    "experiments": [],
}


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def windows_path_to_wsl(path: str | os.PathLike[str], distro: str = "Ubuntu-22.04") -> str:
    """Convert a Windows drive/WSL UNC path to a path visible inside WSL."""
    text = str(path).strip().replace("/", "\\")
    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[len("\\\\?\\UNC\\"):]
    for prefix in (
        f"\\\\wsl.localhost\\{distro}\\",
        f"\\\\wsl$\\{distro}\\",
    ):
        if text.lower().startswith(prefix.lower()):
            return "/" + text[len(prefix):].replace("\\", "/").lstrip("/")
    if len(text) >= 3 and text[1:3] == ":\\":
        drive = text[0].lower()
        return f"/mnt/{drive}/" + text[3:].replace("\\", "/")
    # Already a Linux path or a relative path.
    original = str(path).strip()
    return original.replace("\\", "/") if original.startswith("/") else original


def convert_project_paths_for_wsl(config: dict[str, Any], distro: str) -> dict[str, Any]:
    """Return a copied project config whose filesystem paths are WSL-visible."""
    cfg = deepcopy(config)
    for key in ("clinical_table", "slide_table", "targets_file"):
        value = str(cfg.get("data", {}).get(key, "")).strip()
        if value:
            cfg["data"][key] = windows_path_to_wsl(value, distro)
    for source in cfg.get("image_sources", {}).values():
        value = str(source.get("feature_dir", "")).strip()
        if value:
            source["feature_dir"] = windows_path_to_wsl(value, distro)
    output = str(cfg.get("project", {}).get("output_root", "")).strip()
    if output and Path(output).is_absolute():
        cfg["project"]["output_root"] = windows_path_to_wsl(output, distro)
    return cfg


def load_project(path: str | os.PathLike[str]) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as handle:
        if p.suffix.lower() == ".json":
            loaded = json.load(handle)
        else:
            loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError("Project configuration must be a YAML/JSON object.")
    cfg = deep_merge(DEFAULT_CONFIG, loaded)
    cfg["schema_version"] = SCHEMA_VERSION
    return cfg


def atomic_write_text(path: Path, text: str) -> None:
    """Write text robustly across local filesystems and Windows-to-WSL UNC paths.

    Critical files still raise after bounded retries. Non-critical progress files
    are handled by ``best_effort_json`` in the runner so a GUI polling race can
    never terminate model training.
    """
    import time
    import uuid

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    last_error: OSError | None = None

    try:
        # Create the unique temporary file, retrying transient UNC permission errors.
        for attempt in range(20):
            try:
                with temp.open("w", encoding="utf-8", newline="\n") as handle:
                    handle.write(text)
                    handle.flush()
                    try:
                        os.fsync(handle.fileno())
                    except OSError:
                        pass
                break
            except PermissionError as exc:
                last_error = exc
                time.sleep(min(0.05 * (attempt + 1), 0.5))
        else:
            assert last_error is not None
            raise last_error

        # Prefer atomic replacement. Windows may briefly deny replacement while
        # the GUI is polling a file through \wsl.localhost, so retry first.
        for attempt in range(20):
            try:
                os.replace(temp, path)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(min(0.05 * (attempt + 1), 0.5))

        # Final fallback: rewrite the destination in place. The GUI already
        # ignores transient partial/invalid JSON reads and retries next poll.
        for attempt in range(20):
            try:
                with path.open("w", encoding="utf-8", newline="\n") as handle:
                    handle.write(text)
                    handle.flush()
                    try:
                        os.fsync(handle.fileno())
                    except OSError:
                        pass
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(min(0.05 * (attempt + 1), 0.5))

        assert last_error is not None
        raise last_error
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def save_project(path: str | os.PathLike[str], config: dict[str, Any]) -> Path:
    p = Path(path)
    config = deep_merge(DEFAULT_CONFIG, config)
    if p.suffix.lower() == ".json":
        text = json.dumps(config, indent=2, ensure_ascii=False)
    else:
        text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    atomic_write_text(p, text)
    return p


def slug(value: Any, max_length: int = 80) -> str:
    text = str(value or "experiment").strip().lower()
    text = re.sub(r"[^a-z0-9._-]+", "-", text).strip("-._")
    return (text or "experiment")[:max_length]


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass
    return value


def stable_hash(value: Any, length: int = 12) -> str:
    payload = json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def file_fingerprint(path: str | os.PathLike[str]) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    stat = p.stat()
    return {
        "path": str(p.resolve()),
        "exists": True,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def resolve_output_root(config: dict[str, Any], script_dir: Path) -> Path:
    raw = str(config.get("project", {}).get("output_root", ".multimodal_experiments")).strip()
    p = Path(raw)
    if not p.is_absolute():
        p = script_dir / p
    return p.resolve()


def load_feature_set_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a single feature set or a bundle of named feature sets.

    Supported single-set HELLO_ML text format::

        #Dataset#:clinical.csv
        #target#:os_ge_8yr_class
        Age
        Stage

    Supported YAML/JSON single-set format::

        name: os8_sfs4
        target: os_ge_8yr_class
        features: [Age, Stage, MUM1_IHC, MYC_FISH]

    Supported YAML bundle format::

        feature_sets:
          os8_sfs4:
            - Age
            - Stage
          stage_no_leakage:
            features:
              - LDH
              - ECOG PS
            target: stage_bin

    YAML content is detected from its structure even when the file has a ``.txt``
    extension, which keeps existing user-maintained feature bundle files usable.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    raw_text = p.read_text(encoding="utf-8-sig")
    stripped = raw_text.lstrip()

    # Treat standard YAML/JSON extensions as structured input. Also recognise a
    # feature_sets bundle saved with a .txt suffix, as in older HELLO_ML setups.
    structured = suffix in {".yaml", ".yml", ".json"} or stripped.startswith("feature_sets:")
    if structured:
        if suffix == ".json":
            obj = json.loads(raw_text)
        else:
            obj = yaml.safe_load(raw_text)

        if isinstance(obj, list):
            return {
                "name": p.stem,
                "features": [str(x).strip() for x in obj if str(x).strip()],
                "source_file": str(p.resolve()),
            }
        if not isinstance(obj, dict):
            raise ValueError("Feature-set file must contain a list or object.")

        bundle_obj = obj.get("feature_sets")
        if bundle_obj is not None:
            if not isinstance(bundle_obj, dict) or not bundle_obj:
                raise ValueError("'feature_sets' must be a non-empty mapping of names to feature lists.")
            bundle: dict[str, dict[str, Any]] = {}
            for raw_name, raw_spec in bundle_obj.items():
                name = str(raw_name).strip()
                if not name:
                    raise ValueError("Every bundled feature set must have a name.")
                target = ""
                dataset = ""
                if isinstance(raw_spec, list):
                    features = raw_spec
                elif isinstance(raw_spec, dict):
                    features = raw_spec.get("features", raw_spec.get("selected_features", []))
                    target = str(raw_spec.get("target") or "")
                    dataset = str(raw_spec.get("dataset") or "")
                else:
                    raise ValueError(f"Feature set '{name}' must be a list or an object.")
                if not isinstance(features, list):
                    raise ValueError(f"Feature set '{name}' must contain a list named 'features'.")
                cleaned = [str(x).strip() for x in features if str(x).strip()]
                if not cleaned:
                    raise ValueError(f"Feature set '{name}' is empty.")
                bundle[name] = {
                    "name": name,
                    "dataset": dataset,
                    "target": target,
                    "features": cleaned,
                    "source_file": str(p.resolve()),
                }
            return {
                "name": p.stem,
                "feature_sets": bundle,
                "source_file": str(p.resolve()),
            }

        features = obj.get("features", obj.get("selected_features", []))
        if not isinstance(features, list):
            raise ValueError("Feature-set object must contain a list named 'features'.")
        return {
            "name": str(obj.get("name") or p.stem),
            "dataset": str(obj.get("dataset") or ""),
            "target": str(obj.get("target") or ""),
            "features": [str(x).strip() for x in features if str(x).strip()],
            "source_file": str(p.resolve()),
        }

    lines = raw_text.splitlines()
    dataset = ""
    target = ""
    features: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#Dataset#:"):
            dataset = line.split(":", 1)[1].strip()
        elif line.startswith("#target#:"):
            target = line.split(":", 1)[1].strip()
        elif not line.startswith("#"):
            features.append(line)
    return {
        "name": p.stem,
        "dataset": dataset,
        "target": target,
        "features": features,
        "source_file": str(p.resolve()),
    }


def save_feature_set_file(
    path: str | os.PathLike[str],
    *,
    name: str,
    features: list[str],
    dataset: str = "",
    target: str = "",
) -> Path:
    p = Path(path)
    features = [str(x).strip() for x in features if str(x).strip()]
    if p.suffix.lower() == ".txt":
        lines = [f"#Dataset#:{dataset}\n", f"#target#:{target}\n"]
        lines.extend(f"{feature}\n" for feature in features)
        atomic_write_text(p, "".join(lines))
    else:
        payload = {"name": name or p.stem, "dataset": dataset, "target": target, "features": features}
        if p.suffix.lower() == ".json":
            atomic_write_text(p, json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            atomic_write_text(p, yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
    return p


def resolve_experiment(config: dict[str, Any], experiment: dict[str, Any]) -> dict[str, Any]:
    resolved = deepcopy(experiment)
    resolved.setdefault("id", slug(f"{resolved.get('target', 'target')}-experiment"))
    resolved.setdefault("image_sources", [])
    if isinstance(resolved["image_sources"], str):
        resolved["image_sources"] = [resolved["image_sources"]]
    resolved.setdefault("clinical_feature_set", "")
    resolved.setdefault("fusion", "concat")
    resolved.setdefault("include_controls", True)
    resolved["cv"] = deep_merge(config.get("cv", {}), resolved.get("cv", {}))
    resolved["training"] = deep_merge(config.get("training", {}), resolved.get("training", {}))
    resolved["models"] = deep_merge(config.get("models", {}), resolved.get("models", {}))
    return resolved


def validate_project(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    data = config.get("data", {})
    for key in ("clinical_table", "slide_table"):
        value = str(data.get(key, "")).strip()
        if not value:
            errors.append(f"data.{key} is required")
        elif not Path(value).exists():
            errors.append(f"data.{key} does not exist: {value}")

    sources = config.get("image_sources", {})
    if not isinstance(sources, dict) or not sources:
        errors.append("At least one image source is required")
    else:
        for source_id, source in sources.items():
            if source.get("level") not in {"tile", "slide"}:
                errors.append(f"Image source '{source_id}' level must be tile or slide")
            aggregation = source.get("aggregation")
            if aggregation not in {"vit", "trans_mil", "mlp"}:
                errors.append(f"Image source '{source_id}' aggregation must be vit, trans_mil, or mlp")
            if source.get("level") == "tile" and aggregation not in {"vit", "trans_mil"}:
                errors.append(f"Tile source '{source_id}' must use vit or trans_mil")
            if source.get("level") == "slide" and aggregation != "mlp":
                errors.append(f"Slide source '{source_id}' must use mlp")
            feature_dir = Path(str(source.get("feature_dir", "")))
            if not feature_dir.exists():
                errors.append(f"Image source '{source_id}' feature directory does not exist: {feature_dir}")

    feature_sets = config.get("clinical_feature_sets", {})
    for set_id, spec in feature_sets.items():
        if not spec.get("features"):
            errors.append(f"Clinical feature set '{set_id}' is empty")

    seen_ids: set[str] = set()
    for idx, experiment in enumerate(config.get("experiments", [])):
        exp = resolve_experiment(config, experiment)
        exp_id = str(exp.get("id", ""))
        if not exp_id:
            errors.append(f"Experiment {idx + 1} has no id")
        elif exp_id in seen_ids:
            errors.append(f"Duplicate experiment id: {exp_id}")
        seen_ids.add(exp_id)
        if not exp.get("target"):
            errors.append(f"Experiment '{exp_id}' has no target")
        if not exp.get("image_sources"):
            errors.append(f"Experiment '{exp_id}' has no image source")
        for source_id in exp.get("image_sources", []):
            if source_id not in sources:
                errors.append(f"Experiment '{exp_id}' references missing image source '{source_id}'")
        set_id = exp.get("clinical_feature_set")
        if not set_id or set_id not in feature_sets:
            errors.append(f"Experiment '{exp_id}' references missing clinical feature set '{set_id}'")
        if exp.get("fusion") not in {"concat", "gated", "late_average"}:
            errors.append(f"Experiment '{exp_id}' has unsupported fusion '{exp.get('fusion')}'")
        n_splits = int(exp.get("cv", {}).get("n_splits", 5))
        if n_splits != 5:
            errors.append(f"Experiment '{exp_id}' must use 5-fold CV (n_splits=5)")
    return errors
