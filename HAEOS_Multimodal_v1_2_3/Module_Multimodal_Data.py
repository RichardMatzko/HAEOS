from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# Source feature H5 files are read-only. Windows HDF5 locking is unreliable
# across \\wsl.localhost UNC paths.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset

from Module_Multimodal_Config import atomic_write_text, jsonable

MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "?", "-", "--"}


@dataclass
class PatientRecord:
    patient_id: str
    target_raw: str
    target_index: int
    clinical_values: dict[str, Any]
    feature_files: dict[str, list[Path]]
    slide_ids: list[str] = field(default_factory=list)
    fold: int | None = None


@dataclass
class CohortBundle:
    records: list[PatientRecord]
    categories: list[str]
    positive_class: str
    positive_index: int
    audit: pd.DataFrame
    summary: dict[str, Any]
    source_specs: dict[str, dict[str, Any]]
    clinical_features: list[str]


def _norm_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        head = text[:-2]
        if head.replace("-", "").isdigit():
            text = head
    return text


def _is_missing(value: Any) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip().lower() in MISSING_TOKENS


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=object)
    return pd.read_csv(path, dtype=object)


def load_targets_file(path: str | Path | None) -> dict[str, Any]:
    """Load a JSON target registry or enumerate categorical targets from a table.

    A clinical CSV/XLSX may be used directly as the target source. Columns with
    2-20 non-missing unique values are registered with their explicit categories
    and class counts before any neural model is created.
    """
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    if p.suffix.lower() in {".csv", ".xlsx", ".xls"}:
        df = _read_table(p)
        registry: dict[str, Any] = {}
        for column in df.columns:
            if str(column).strip().upper() in {"PATIENT", "PATIENT_ID", "SLIDE", "SLIDE_ID", "FILENAME"}:
                continue
            values = [str(v).strip() for v in df[column].tolist() if not _is_missing(v)]
            categories = sorted(set(values))
            if 2 <= len(categories) <= 20:
                counts = pd.Series(values, dtype="object").value_counts().to_dict()
                registry[str(column)] = {
                    "categories": categories,
                    "class_counts": {str(k): int(v) for k, v in counts.items()},
                    "source": "clinical_table",
                }
        return registry
    with p.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)
    return obj if isinstance(obj, dict) else {}


def build_feature_index(
    feature_dir: Path,
    *,
    level: str | None = None,
) -> tuple[dict[str, Path], list[str]]:
    """Index H5 files by basename. Tile sources ignore nested slide encodings."""
    index: dict[str, Path] = {}
    duplicates: list[str] = []
    if not feature_dir.exists():
        return index, duplicates
    for path in feature_dir.rglob("*.h5"):
        if str(level or "").lower() == "tile" and ".slide_encodings" in path.parts:
            continue
        name = path.name
        if name in index and index[name].resolve() != path.resolve():
            duplicates.append(name)
        else:
            index[name] = path
    return index, sorted(set(duplicates))


def _target_categories(
    clinical_df: pd.DataFrame,
    target: str,
    target_spec: dict[str, Any] | None,
    experiment: dict[str, Any],
) -> tuple[list[str], str]:
    explicit = experiment.get("categories")
    if explicit:
        categories = [str(x) for x in explicit]
    elif target_spec and target_spec.get("categories"):
        categories = [str(x) for x in target_spec["categories"]]
    else:
        values = [str(v).strip() for v in clinical_df[target].tolist() if not _is_missing(v)]
        categories = sorted(set(values))
    if len(categories) < 2:
        raise ValueError(f"Target '{target}' has fewer than two non-missing classes.")

    positive = str(
        experiment.get("positive_class")
        or (target_spec or {}).get("true_class")
        or categories[-1]
    )
    if positive not in categories:
        raise ValueError(
            f"Positive class '{positive}' is not in target categories: {categories}"
        )
    return categories, positive


def build_cohort(
    config: dict[str, Any],
    experiment: dict[str, Any],
    *,
    save_dir: Path | None = None,
) -> CohortBundle:
    data_cfg = config["data"]
    clinical_path = Path(data_cfg["clinical_table"])
    slide_path = Path(data_cfg["slide_table"])
    clinical_df = _read_table(clinical_path)
    slide_df = _read_table(slide_path)

    clinical_pid_col = str(data_cfg.get("clinical_patient_id_column", "PATIENT"))
    slide_pid_col = str(data_cfg.get("slide_patient_id_column", "PATIENT"))
    filename_col = str(data_cfg.get("slide_filename_column", "FILENAME"))
    required_columns = {clinical_pid_col, experiment["target"]}

    feature_set_id = experiment["clinical_feature_set"]
    feature_set = config["clinical_feature_sets"][feature_set_id]
    clinical_features = [str(x) for x in feature_set.get("features", [])]
    required_columns.update(clinical_features)
    missing_columns = sorted(required_columns - set(clinical_df.columns))
    if missing_columns:
        raise KeyError(f"Clinical table is missing required columns: {missing_columns}")
    slide_missing = sorted({slide_pid_col, filename_col} - set(slide_df.columns))
    if slide_missing:
        raise KeyError(f"Slide table is missing required columns: {slide_missing}")

    clinical_df = clinical_df.copy()
    slide_df = slide_df.copy()
    clinical_df[clinical_pid_col] = clinical_df[clinical_pid_col].map(_norm_id)
    slide_df[slide_pid_col] = slide_df[slide_pid_col].map(_norm_id)
    slide_df[filename_col] = slide_df[filename_col].astype(str).str.strip()

    if (clinical_df[clinical_pid_col] == "").any():
        raise ValueError("Clinical table contains an empty patient identifier.")
    duplicated_clinical = clinical_df.loc[
        clinical_df[clinical_pid_col].duplicated(keep=False), clinical_pid_col
    ].tolist()
    if duplicated_clinical:
        raise ValueError(
            "Clinical table must contain exactly one row per patient. Duplicates: "
            + ", ".join(sorted(set(duplicated_clinical))[:20])
        )
    duplicated_filenames = slide_df.loc[
        slide_df[filename_col].duplicated(keep=False), filename_col
    ].tolist()
    if duplicated_filenames:
        raise ValueError(
            "Slide filenames must map to exactly one patient. Duplicates: "
            + ", ".join(sorted(set(duplicated_filenames))[:20])
        )

    target = str(experiment["target"])
    targets = load_targets_file(data_cfg.get("targets_file"))
    target_spec = targets.get(target, {}) if isinstance(targets, dict) else {}
    categories, positive_class = _target_categories(
        clinical_df, target, target_spec, experiment
    )
    category_to_index = {category: i for i, category in enumerate(categories)}

    source_specs: dict[str, dict[str, Any]] = {}
    source_indices: dict[str, dict[str, Path]] = {}
    source_duplicate_names: dict[str, list[str]] = {}
    for source_id in experiment["image_sources"]:
        spec = dict(config["image_sources"][source_id])
        spec["id"] = source_id
        feature_dir = Path(spec["feature_dir"])
        index, duplicates = build_feature_index(feature_dir, level=spec.get("level"))
        if duplicates:
            raise ValueError(
                f"Image source '{source_id}' contains duplicate H5 basenames: {duplicates[:20]}"
            )
        if not index:
            raise FileNotFoundError(
                f"Image source '{source_id}' has no .h5 files under {feature_dir}"
            )
        source_specs[source_id] = spec
        source_indices[source_id] = index
        source_duplicate_names[source_id] = duplicates

    slide_rows_by_patient: dict[str, list[str]] = defaultdict(list)
    for _, row in slide_df.iterrows():
        pid = _norm_id(row[slide_pid_col])
        filename = str(row[filename_col]).strip()
        if pid and filename:
            slide_rows_by_patient[pid].append(filename)

    clinical_by_patient = clinical_df.set_index(clinical_pid_col, drop=False)
    all_patients = sorted(set(clinical_df[clinical_pid_col]) | set(slide_rows_by_patient))
    audit_rows: list[dict[str, Any]] = []
    records: list[PatientRecord] = []
    target_image_eligible_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    require_all = bool(data_cfg.get("require_all_slide_files", False))

    for pid in all_patients:
        reasons: list[str] = []
        missing_features: list[str] = []
        missing_sources: list[str] = []
        missing_slide_files_by_source: dict[str, list[str]] = {}
        available_files: dict[str, list[Path]] = {}
        slide_names = slide_rows_by_patient.get(pid, [])

        if pid not in clinical_by_patient.index:
            reasons.append("no_clinical_row")
            row = None
            target_value = ""
        else:
            row = clinical_by_patient.loc[pid]
            target_value = "" if _is_missing(row[target]) else str(row[target]).strip()
            if not target_value:
                reasons.append("missing_target")
            elif target_value not in category_to_index:
                reasons.append("target_not_in_categories")

        if not slide_names:
            reasons.append("no_slide_mapping")

        for source_id, index in source_indices.items():
            source_files: list[Path] = []
            missing_names: list[str] = []
            for slide_name in slide_names:
                basename = Path(slide_name).name
                path = index.get(basename)
                if path is None:
                    # STAMP-style feature tables commonly use .h5 names, but accepting
                    # an original WSI extension here makes the explicit slide mapping
                    # robust without ever relying on row order.
                    path = index.get(Path(basename).with_suffix(".h5").name)
                if path is None:
                    missing_names.append(slide_name)
                else:
                    source_files.append(path)
            if missing_names:
                missing_slide_files_by_source[source_id] = missing_names
            if not source_files or (require_all and missing_names):
                missing_sources.append(source_id)
            available_files[source_id] = source_files
        if missing_sources:
            reasons.append("missing_image_features")

        # This count deliberately ignores selected clinical predictor missingness.
        image_target_ok = (
            row is not None
            and target_value in category_to_index
            and bool(slide_names)
            and not missing_sources
        )
        if image_target_ok:
            target_image_eligible_counts[target_value] += 1

        clinical_values: dict[str, Any] = {}
        if row is not None:
            for feature in clinical_features:
                value = row[feature]
                clinical_values[feature] = value
                if _is_missing(value):
                    missing_features.append(feature)
            if missing_features:
                reasons.append("missing_clinical_features")

        included = not reasons
        if included:
            target_index = category_to_index[target_value]
            final_counts[target_value] += 1
            records.append(
                PatientRecord(
                    patient_id=pid,
                    target_raw=target_value,
                    target_index=target_index,
                    clinical_values=clinical_values,
                    feature_files=available_files,
                    slide_ids=slide_names,
                )
            )

        audit_rows.append(
            {
                "patient_id": pid,
                "target": target_value,
                "included": bool(included),
                "exclusion_reasons": ";".join(reasons),
                "missing_clinical_features": ";".join(missing_features),
                "missing_image_sources": ";".join(missing_sources),
                "mapped_slide_count": len(slide_names),
                "mapped_slides": ";".join(slide_names),
                "available_slide_counts_by_source": json.dumps(
                    {k: len(v) for k, v in available_files.items()}, sort_keys=True
                ),
                "missing_slide_files_by_source": json.dumps(
                    missing_slide_files_by_source, sort_keys=True
                ),
            }
        )

    audit = pd.DataFrame(audit_rows)
    if len(records) == 0:
        raise ValueError("No patients remain after target, image, and clinical complete-case filtering.")
    if len(final_counts) < 2:
        raise ValueError(
            f"Only one target class remains after filtering: {dict(final_counts)}"
        )

    positive_index = category_to_index[positive_class]
    summary = {
        "target": target,
        "categories": categories,
        "positive_class": positive_class,
        "clinical_feature_set": feature_set_id,
        "clinical_features": clinical_features,
        "image_sources": experiment["image_sources"],
        "image_source_details": {
            source_id: {
                "extractor": source_specs[source_id].get("extractor", ""),
                "level": source_specs[source_id].get("level", ""),
                "aggregation": source_specs[source_id].get("aggregation", ""),
                "feature_dir": str(source_specs[source_id].get("feature_dir", "")),
            }
            for source_id in experiment["image_sources"]
        },
        "clinical_rows": int(len(clinical_df)),
        "slide_rows": int(len(slide_df)),
        "unique_clinical_patients": int(clinical_df[clinical_pid_col].nunique()),
        "unique_slide_patients": int(slide_df[slide_pid_col].nunique()),
        "target_and_image_eligible_n": int(sum(target_image_eligible_counts.values())),
        "target_and_image_class_balance": dict(target_image_eligible_counts),
        "final_paired_n": int(len(records)),
        "final_class_balance": dict(final_counts),
        "excluded_n": int((~audit["included"]).sum()),
        "exclusion_reason_counts": _reason_counts(audit["exclusion_reasons"]),
        "missingness_by_feature": {
            feature: int(
                audit["missing_clinical_features"]
                .fillna("")
                .str.split(";")
                .apply(lambda values: feature in values)
                .sum()
            )
            for feature in clinical_features
        },
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        audit.to_csv(save_dir / "cohort_audit.csv", index=False)
        atomic_write_text(
            save_dir / "cohort_summary.json",
            json.dumps(jsonable(summary), indent=2, ensure_ascii=False),
        )
        pd.DataFrame(
            [
                {"stage": "target_and_image", "class": key, "count": value}
                for key, value in target_image_eligible_counts.items()
            ]
            + [
                {"stage": "final_paired", "class": key, "count": value}
                for key, value in final_counts.items()
            ]
        ).to_csv(save_dir / "class_balance.csv", index=False)
        pd.DataFrame(
            [
                {"feature": feature, "missing_patient_count": count}
                for feature, count in summary["missingness_by_feature"].items()
            ]
        ).to_csv(save_dir / "missingness_by_feature.csv", index=False)

    return CohortBundle(
        records=records,
        categories=categories,
        positive_class=positive_class,
        positive_index=positive_index,
        audit=audit,
        summary=summary,
        source_specs=source_specs,
        clinical_features=clinical_features,
    )


def _reason_counts(series: pd.Series) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for value in series.fillna(""):
        for reason in str(value).split(";"):
            if reason:
                counts[reason] += 1
    return dict(counts)


def infer_clinical_column_types(
    frame: pd.DataFrame, features: list[str]
) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for feature in features:
        series = frame[feature]
        converted = pd.to_numeric(series, errors="coerce")
        nonmissing = int(series.notna().sum())
        numeric_fraction = float(converted.notna().sum() / max(1, nonmissing))
        if numeric_fraction >= 0.95:
            numeric.append(feature)
        else:
            categorical.append(feature)
    return numeric, categorical


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)


def fit_clinical_preprocessor(
    records: list[PatientRecord],
    train_indices: Iterable[int],
    features: list[str],
) -> tuple[ColumnTransformer, np.ndarray, list[str], dict[str, list[str]]]:
    frame = pd.DataFrame([record.clinical_values for record in records], columns=features)
    train_idx = list(train_indices)
    numeric, categorical = infer_clinical_column_types(frame.iloc[train_idx], features)
    for feature in numeric:
        frame[feature] = pd.to_numeric(frame[feature], errors="raise")
    for feature in categorical:
        frame[feature] = frame[feature].astype(str)

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", StandardScaler(), numeric))
    if categorical:
        transformers.append(("categorical", make_one_hot_encoder(), categorical))
    if not transformers:
        raise ValueError("Clinical feature set produced no usable columns.")

    processor = ColumnTransformer(transformers=transformers, remainder="drop")
    processor.fit(frame.iloc[train_idx])
    matrix = np.asarray(processor.transform(frame), dtype=np.float32)
    try:
        feature_names = [str(x) for x in processor.get_feature_names_out()]
    except Exception:
        feature_names = [f"clinical_{i}" for i in range(matrix.shape[1])]
    return processor, matrix, feature_names, {
        "numeric": numeric,
        "categorical": categorical,
    }


def read_h5_features(path: Path, *, level: str) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        if "feats" in h5:
            arr = np.asarray(h5["feats"][()])
        elif "patch_embeddings" in h5:
            arr = np.asarray(h5["patch_embeddings"][()])
        else:
            raise KeyError(f"{path} contains neither 'feats' nor 'patch_embeddings'.")
    arr = np.asarray(arr, dtype=np.float32)
    if level == "slide":
        if arr.ndim == 1:
            return arr
        if arr.ndim == 2 and arr.shape[0] == 1:
            return arr[0]
        raise ValueError(
            f"Slide-level source expects [F] or [1,F], got {arr.shape} in {path}"
        )
    if arr.ndim != 2:
        raise ValueError(f"Tile-level source expects [N,F], got {arr.shape} in {path}")
    return arr


def inspect_source_dimensions(
    records: list[PatientRecord], source_specs: dict[str, dict[str, Any]]
) -> dict[str, int]:
    dims: dict[str, int] = {}
    for source_id, spec in source_specs.items():
        first_path = records[0].feature_files[source_id][0]
        arr = read_h5_features(first_path, level=spec["level"])
        dims[source_id] = int(arr.shape[-1])
        for record in records[: min(20, len(records))]:
            for path in record.feature_files[source_id][:2]:
                check = read_h5_features(path, level=spec["level"])
                if int(check.shape[-1]) != dims[source_id]:
                    raise ValueError(
                        f"Inconsistent feature dimension for source '{source_id}': "
                        f"{dims[source_id]} versus {check.shape[-1]} in {path}"
                    )
    return dims


class MultimodalPatientDataset(Dataset):
    def __init__(
        self,
        *,
        records: list[PatientRecord],
        indices: list[int],
        source_specs: dict[str, dict[str, Any]],
        clinical_matrix: np.ndarray,
        bag_size: int,
        deterministic: bool,
    ) -> None:
        self.records = records
        self.indices = list(indices)
        self.source_specs = source_specs
        self.clinical_matrix = clinical_matrix
        self.bag_size = int(bag_size)
        self.deterministic = bool(deterministic)

    def __len__(self) -> int:
        return len(self.indices)

    def _load_tile_bag(self, paths: list[Path]) -> tuple[torch.Tensor, int]:
        arrays = [read_h5_features(path, level="tile") for path in paths]
        bag = np.concatenate(arrays, axis=0)
        n = int(len(bag))
        if n > self.bag_size:
            if self.deterministic:
                chosen = np.linspace(0, n - 1, self.bag_size).round().astype(int)
            else:
                chosen = np.random.choice(n, size=self.bag_size, replace=False)
            bag = bag[chosen]
            actual = self.bag_size
        else:
            actual = n
            if n < self.bag_size:
                padded = np.zeros((self.bag_size, bag.shape[1]), dtype=np.float32)
                padded[:n] = bag
                bag = padded
        return torch.from_numpy(np.asarray(bag, dtype=np.float32)), actual

    def _load_slide_vector(self, paths: list[Path]) -> torch.Tensor:
        vectors = [read_h5_features(path, level="slide") for path in paths]
        vector = np.mean(np.stack(vectors, axis=0), axis=0, dtype=np.float32)
        return torch.from_numpy(np.asarray(vector, dtype=np.float32))

    def __getitem__(self, local_index: int) -> dict[str, Any]:
        global_index = self.indices[local_index]
        record = self.records[global_index]
        sources: dict[str, torch.Tensor] = {}
        bag_sizes: dict[str, int] = {}
        for source_id, spec in self.source_specs.items():
            paths = record.feature_files[source_id]
            if spec["level"] == "tile":
                tensor, actual = self._load_tile_bag(paths)
                sources[source_id] = tensor
                bag_sizes[source_id] = actual
            else:
                sources[source_id] = self._load_slide_vector(paths)
                bag_sizes[source_id] = 1
        return {
            "patient_id": record.patient_id,
            "sources": sources,
            "bag_sizes": bag_sizes,
            "clinical": torch.from_numpy(self.clinical_matrix[global_index]),
            "target": torch.tensor(record.target_index, dtype=torch.long),
            "global_index": global_index,
        }


def multimodal_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    source_ids = list(batch[0]["sources"].keys())
    return {
        "patient_id": [item["patient_id"] for item in batch],
        "sources": {
            source_id: torch.stack([item["sources"][source_id] for item in batch])
            for source_id in source_ids
        },
        "bag_sizes": {
            source_id: torch.tensor(
                [item["bag_sizes"][source_id] for item in batch], dtype=torch.long
            )
            for source_id in source_ids
        },
        "clinical": torch.stack([item["clinical"] for item in batch]),
        "target": torch.stack([item["target"] for item in batch]),
        "global_index": torch.tensor(
            [item["global_index"] for item in batch], dtype=torch.long
        ),
    }
