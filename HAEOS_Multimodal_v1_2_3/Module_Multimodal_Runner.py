#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader

from Module_Multimodal_Config import (
    atomic_write_text,
    file_fingerprint,
    jsonable,
    load_project,
    resolve_experiment,
    resolve_output_root,
    save_project,
    slug,
    stable_hash,
    validate_project,
)
from Module_Multimodal_Data import (
    CohortBundle,
    MultimodalPatientDataset,
    build_cohort,
    fit_clinical_preprocessor,
    inspect_source_dimensions,
    multimodal_collate,
)
from Module_Multimodal_Models import MultimodalClassifier, count_trainable_parameters
from Module_Multimodal_Reporting import (
    aggregate_experiment_outputs,
    bootstrap_auc_ci,
    classification_metrics,
    write_experiment_report,
)

SCRIPT_DIR = Path(__file__).resolve().parent


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception:
        # Older checkpoints may not contain compatible RNG state.
        pass


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(jsonable(payload), indent=2, ensure_ascii=False),
    )


_PROGRESS_WRITE_WARNINGS: set[str] = set()

def best_effort_json(path: Path, payload: dict[str, Any]) -> bool:
    """Write non-critical live-progress JSON without aborting training.

    The Windows GUI can transiently block replacement of files hosted under
    ``\\wsl.localhost``. Checkpoints, predictions, metrics, manifests, and
    resolved configurations remain strict writes; only disposable progress
    telemetry uses this helper.
    """
    try:
        atomic_json(path, payload)
        return True
    except OSError as exc:
        key = str(path)
        if key not in _PROGRESS_WRITE_WARNINGS:
            _PROGRESS_WRITE_WARNINGS.add(key)
            try:
                print(
                    f"WARNING: live progress update skipped for {path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception:
                pass
        return False


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(jsonable(payload), ensure_ascii=False) + "\n")
        handle.flush()


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    try:
        print(line, flush=True)
    except Exception:
        pass


def directory_fingerprint(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    files = list(p.rglob("*.h5"))
    newest = max((f.stat().st_mtime_ns for f in files), default=0)
    total_size = sum(f.stat().st_size for f in files)
    return {
        "path": str(p.resolve()),
        "exists": True,
        "h5_count": len(files),
        "h5_total_size": int(total_size),
        "newest_mtime_ns": int(newest),
    }


def experiment_signature(config: dict[str, Any], exp: dict[str, Any]) -> dict[str, Any]:
    feature_set = config["clinical_feature_sets"][exp["clinical_feature_set"]]
    sources = {
        source_id: {
            **config["image_sources"][source_id],
            "directory_fingerprint": directory_fingerprint(
                config["image_sources"][source_id]["feature_dir"]
            ),
        }
        for source_id in exp["image_sources"]
    }
    data_cfg = config["data"]
    return {
        "experiment": exp,
        "clinical_feature_set": feature_set,
        "image_sources": sources,
        "clinical_table": file_fingerprint(data_cfg["clinical_table"]),
        "slide_table": file_fingerprint(data_cfg["slide_table"]),
        "targets_file": file_fingerprint(data_cfg.get("targets_file", ""))
        if data_cfg.get("targets_file")
        else None,
        "id_columns": {
            "clinical": data_cfg.get("clinical_patient_id_column"),
            "slide": data_cfg.get("slide_patient_id_column"),
            "filename": data_cfg.get("slide_filename_column"),
        },
    }


def choose_device(requested: str) -> torch.device:
    requested = str(requested or "auto").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "patient_id": batch["patient_id"],
        "sources": {k: v.to(device, non_blocking=True) for k, v in batch["sources"].items()},
        "bag_sizes": {k: v.to(device, non_blocking=True) for k, v in batch["bag_sizes"].items()},
        "clinical": batch["clinical"].to(device, non_blocking=True),
        "target": batch["target"].to(device, non_blocking=True),
        "global_index": batch["global_index"],
    }


def make_class_weights(y_train: np.ndarray, n_classes: int, mode: str) -> torch.Tensor:
    if str(mode).lower() != "balanced":
        return torch.ones(n_classes, dtype=torch.float32)
    counts = np.bincount(y_train.astype(int), minlength=n_classes).astype(float)
    weights = len(y_train) / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def create_loaders(
    *,
    cohort: CohortBundle,
    train_indices: list[int],
    valid_indices: list[int],
    clinical_matrix: np.ndarray,
    training_cfg: dict[str, Any],
) -> tuple[DataLoader, DataLoader]:
    bag_size = int(training_cfg["bag_size"])
    batch_size = int(training_cfg["batch_size"])
    num_workers = int(training_cfg.get("num_workers", 0))
    train_ds = MultimodalPatientDataset(
        records=cohort.records,
        indices=train_indices,
        source_specs=cohort.source_specs,
        clinical_matrix=clinical_matrix,
        bag_size=bag_size,
        deterministic=False,
    )
    valid_ds = MultimodalPatientDataset(
        records=cohort.records,
        indices=valid_indices,
        source_specs=cohort.source_specs,
        clinical_matrix=clinical_matrix,
        bag_size=bag_size,
        deterministic=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=multimodal_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=multimodal_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return train_loader, valid_loader


def _autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)
    return torch.autocast(device_type="cpu", enabled=False)


def _make_grad_scaler(enabled: bool):
    """Construct a GradScaler across supported PyTorch API versions."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _torch_load(path: Path, device: torch.device):
    """Load a trusted local checkpoint across PyTorch versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mixed_precision: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, float]:
    model.eval()
    probs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    patient_ids: list[str] = []
    global_indices: list[np.ndarray] = []
    losses: list[float] = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            patient_ids.extend(batch["patient_id"])
            global_indices.append(batch["global_index"].numpy())
            batch = move_batch(batch, device)
            with _autocast_context(device, mixed_precision):
                logits = model(
                    sources=batch["sources"],
                    bag_sizes=batch["bag_sizes"],
                    clinical=batch["clinical"],
                )
                loss = criterion(logits, batch["target"])
            probabilities = torch.softmax(logits.float(), dim=1)
            probs.append(probabilities.cpu().numpy())
            targets.append(batch["target"].cpu().numpy())
            losses.append(float(loss.detach().cpu()))
    return (
        np.concatenate(targets),
        np.concatenate(probs),
        patient_ids,
        np.concatenate(global_indices),
        float(np.mean(losses)) if losses else float("nan"),
    )


def train_fold_arm(
    *,
    exp_dir: Path,
    exp: dict[str, Any],
    cohort: CohortBundle,
    source_dims: dict[str, int],
    fold_index: int,
    train_indices: list[int],
    valid_indices: list[int],
    arm: str,
    fusion_method: str,
    config_hash: str,
    event_path: Path,
    progress_path: Path,
    log_path: Path,
    project_progress: dict[str, Any],
    project_progress_path: Path,
) -> pd.DataFrame:
    fold_dir = exp_dir / arm / f"fold_{fold_index}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    status_path = fold_dir / "status.json"
    prediction_path = fold_dir / "predictions.csv"
    checkpoint_last = fold_dir / "checkpoint_last.pt"
    checkpoint_best = fold_dir / "checkpoint_best.pt"
    preprocessor_path = fold_dir / "clinical_preprocessor.joblib"

    if status_path.exists() and prediction_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") == "complete" and status.get("config_hash") == config_hash:
                append_log(log_path, f"Skipping completed {arm} fold {fold_index}.")
                return pd.read_csv(prediction_path)
        except Exception:
            pass

    training_cfg = exp["training"]
    model_cfg = exp["models"]
    seed = int(exp["cv"]["seed"]) + fold_index * 1009 + stable_int(arm)
    set_seed(seed)
    device = choose_device(training_cfg.get("device", "auto"))
    mixed_precision = bool(training_cfg.get("mixed_precision", True) and device.type == "cuda")

    processor, clinical_matrix, clinical_names, clinical_types = fit_clinical_preprocessor(
        cohort.records, train_indices, cohort.clinical_features
    )
    joblib.dump(processor, preprocessor_path)
    atomic_json(
        fold_dir / "clinical_preprocessing.json",
        {
            "output_feature_names": clinical_names,
            "output_dimension": len(clinical_names),
            "column_types": clinical_types,
            "fit_patient_ids": [cohort.records[i].patient_id for i in train_indices],
        },
    )
    train_loader, valid_loader = create_loaders(
        cohort=cohort,
        train_indices=train_indices,
        valid_indices=valid_indices,
        clinical_matrix=clinical_matrix,
        training_cfg=training_cfg,
    )

    model = MultimodalClassifier(
        arm=arm,
        n_classes=len(cohort.categories),
        source_specs=cohort.source_specs,
        source_dims=source_dims,
        clinical_dim=clinical_matrix.shape[1],
        model_cfg=model_cfg,
        fusion_method=fusion_method,
    ).to(device)
    class_weights = make_class_weights(
        np.array([cohort.records[i].target_index for i in train_indices]),
        len(cohort.categories),
        training_cfg.get("class_weight", "balanced"),
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
    )
    max_epochs = int(training_cfg["max_epochs"])
    total_steps = max(1, max_epochs * max(1, len(train_loader)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(training_cfg["learning_rate"]),
        total_steps=total_steps,
        pct_start=0.1,
    )
    scaler = _make_grad_scaler(mixed_precision)

    start_epoch = 0
    best_loss = float("inf")
    bad_epochs = 0
    if checkpoint_last.exists():
        state = _torch_load(checkpoint_last, device)
        if state.get("config_hash") == config_hash:
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            try:
                scheduler.load_state_dict(state["scheduler_state"])
            except Exception:
                append_log(log_path, f"Scheduler state could not be restored for {arm} fold {fold_index}; rebuilding.")
            if mixed_precision and state.get("scaler_state"):
                scaler.load_state_dict(state["scaler_state"])
            start_epoch = int(state.get("epoch", -1)) + 1
            best_loss = float(state.get("best_loss", best_loss))
            bad_epochs = int(state.get("bad_epochs", 0))
            restore_rng_state(state.get("rng_state"))
            append_log(log_path, f"Resuming {arm} fold {fold_index} at epoch {start_epoch + 1}.")

    atomic_json(
        status_path,
        {
            "status": "running",
            "config_hash": config_hash,
            "arm": arm,
            "fold": fold_index,
            "started_at": now_iso(),
            "device": str(device),
            "trainable_parameters": count_trainable_parameters(model),
        },
    )

    patience = int(training_cfg["patience"])
    fold_started = time.time()
    for epoch in range(start_epoch, max_epochs):
        model.train()
        train_losses: list[float] = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, mixed_precision):
                logits = model(
                    sources=batch["sources"],
                    bag_sizes=batch["bag_sizes"],
                    clinical=batch["clinical"],
                )
                loss = criterion(logits, batch["target"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_losses.append(float(loss.detach().cpu()))

        _, _, _, _, valid_loss = evaluate_model(
            model, valid_loader, device, mixed_precision
        )
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        min_delta = float(training_cfg.get("early_stop_min_delta", 1.0e-4))
        improved = valid_loss < best_loss - min_delta
        if improved:
            best_loss = valid_loss
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "best_loss": best_loss,
                    "config_hash": config_hash,
                },
                checkpoint_best,
            )
        else:
            bad_epochs += 1

        checkpoint_payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if mixed_precision else None,
            "epoch": epoch,
            "best_loss": best_loss,
            "bad_epochs": bad_epochs,
            "config_hash": config_hash,
            "rng_state": capture_rng_state(),
        }
        torch.save(checkpoint_payload, checkpoint_last)

        event = {
            "event": "epoch_end",
            "timestamp": now_iso(),
            "experiment": exp["id"],
            "arm": arm,
            "fold": fold_index,
            "folds": int(exp["cv"]["n_splits"]),
            "epoch": epoch + 1,
            "epochs": max_epochs,
            "train_loss": train_loss,
            "validation_loss": valid_loss,
            "best_validation_loss": best_loss,
            "bad_epochs": bad_epochs,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.time() - fold_started,
        }
        append_jsonl(event_path, event)
        project_progress.update(event)
        best_effort_json(progress_path, project_progress)
        best_effort_json(project_progress_path, project_progress)
        append_log(
            log_path,
            f"{arm} fold {fold_index} epoch {epoch + 1}/{max_epochs}: "
            f"train_loss={train_loss:.4f}, val_loss={valid_loss:.4f}, best={best_loss:.4f}",
        )
        if bad_epochs >= patience:
            append_log(log_path, f"Early stopping {arm} fold {fold_index} after epoch {epoch + 1}.")
            break

    if not checkpoint_best.exists():
        raise RuntimeError(f"No best checkpoint was produced for {arm} fold {fold_index}.")
    best_state = _torch_load(checkpoint_best, device)
    model.load_state_dict(best_state["model_state"])
    y_true, probabilities, patient_ids, global_indices, final_loss = evaluate_model(
        model, valid_loader, device, mixed_precision
    )
    output = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "global_index": global_indices,
            "fold": fold_index,
            "arm": arm,
            "target_index": y_true,
            "target_label": [cohort.categories[int(i)] for i in y_true],
            "predicted_index": probabilities.argmax(axis=1),
            "predicted_label": [
                cohort.categories[int(i)] for i in probabilities.argmax(axis=1)
            ],
        }
    )
    for idx, category in enumerate(cohort.categories):
        output[f"probability__{category}"] = probabilities[:, idx]
    output.to_csv(prediction_path, index=False)
    atomic_json(
        status_path,
        {
            "status": "complete",
            "config_hash": config_hash,
            "arm": arm,
            "fold": fold_index,
            "completed_at": now_iso(),
            "best_validation_loss": best_loss,
            "final_validation_loss": final_loss,
            "epochs_completed": int(best_state.get("epoch", 0)) + 1,
            "runtime_seconds": time.time() - fold_started,
            "trainable_parameters": count_trainable_parameters(model),
        },
    )
    append_jsonl(
        event_path,
        {
            "event": "fold_complete",
            "timestamp": now_iso(),
            "experiment": exp["id"],
            "arm": arm,
            "fold": fold_index,
            "runtime_seconds": time.time() - fold_started,
        },
    )
    return output


def stable_int(text: str) -> int:
    return int(stable_hash(text, 8), 16) % 100000


def create_or_load_folds(
    *,
    exp_dir: Path,
    cohort: CohortBundle,
    exp: dict[str, Any],
    config_hash: str,
) -> list[tuple[list[int], list[int]]]:
    path = exp_dir / "fold_assignments.csv"
    n_splits = int(exp["cv"]["n_splits"])
    seed = int(exp["cv"]["seed"])
    ids = [record.patient_id for record in cohort.records]
    labels = np.array([record.target_index for record in cohort.records])
    min_count = int(np.bincount(labels).min())
    if min_count < n_splits:
        raise ValueError(
            f"The smallest class has {min_count} patients, fewer than {n_splits} folds."
        )
    if path.exists():
        frame = pd.read_csv(path, dtype={"patient_id": str})
        if set(frame["patient_id"]) == set(ids) and frame.get("config_hash", pd.Series([config_hash])).iloc[0] == config_hash:
            fold_by_id = dict(zip(frame["patient_id"], frame["fold"]))
            for record in cohort.records:
                record.fold = int(fold_by_id[record.patient_id])
            splits = []
            for fold in range(n_splits):
                valid = [i for i, record in enumerate(cohort.records) if record.fold == fold]
                train = [i for i, record in enumerate(cohort.records) if record.fold != fold]
                splits.append((train, valid))
            return splits

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=bool(exp["cv"].get("shuffle", True)),
        random_state=seed if bool(exp["cv"].get("shuffle", True)) else None,
    )
    rows: list[dict[str, Any]] = []
    splits: list[tuple[list[int], list[int]]] = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        train = train_idx.tolist()
        valid = valid_idx.tolist()
        splits.append((train, valid))
        for idx in valid:
            cohort.records[idx].fold = fold
            rows.append(
                {
                    "patient_id": cohort.records[idx].patient_id,
                    "target_label": cohort.records[idx].target_raw,
                    "target_index": cohort.records[idx].target_index,
                    "fold": fold,
                    "config_hash": config_hash,
                }
            )
    pd.DataFrame(rows).sort_values(["fold", "patient_id"]).to_csv(path, index=False)
    fold_balance = (
        pd.DataFrame(rows)
        .groupby(["fold", "target_label"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    fold_balance.to_csv(exp_dir / "fold_class_balance.csv", index=False)
    return splits


def combine_late_average(
    image_predictions: pd.DataFrame,
    clinical_predictions: pd.DataFrame,
    categories: list[str],
) -> pd.DataFrame:
    keys = ["patient_id", "global_index", "fold", "target_index", "target_label"]
    merged = image_predictions.merge(
        clinical_predictions,
        on=keys,
        suffixes=("__image", "__clinical"),
        validate="one_to_one",
    )
    output = merged[keys].copy()
    output["arm"] = "late_average"
    probabilities = []
    for category in categories:
        col_image = f"probability__{category}__image"
        col_clinical = f"probability__{category}__clinical"
        avg = (merged[col_image].to_numpy() + merged[col_clinical].to_numpy()) / 2.0
        output[f"probability__{category}"] = avg
        probabilities.append(avg)
    matrix = np.stack(probabilities, axis=1)
    output["predicted_index"] = matrix.argmax(axis=1)
    output["predicted_label"] = [categories[int(i)] for i in matrix.argmax(axis=1)]
    return output


def summarize_predictions(
    *,
    all_predictions: dict[str, pd.DataFrame],
    cohort: CohortBundle,
    exp: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    arm_payloads: dict[str, Any] = {}
    fold_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []
    probability_columns = [f"probability__{category}" for category in cohort.categories]
    for arm, frame in all_predictions.items():
        frame = frame.sort_values("global_index").reset_index(drop=True)
        oof_frames.append(frame)
        y_true = frame["target_index"].to_numpy(dtype=int)
        probabilities = frame[probability_columns].to_numpy(dtype=float)
        aggregate = classification_metrics(
            y_true=y_true,
            probabilities=probabilities,
            categories=cohort.categories,
            positive_index=cohort.positive_index,
        )
        low, high = bootstrap_auc_ci(
            y_true=y_true,
            probabilities=probabilities,
            n_classes=len(cohort.categories),
            positive_index=cohort.positive_index,
            iterations=int(exp["training"].get("bootstrap_iterations", 0)),
            seed=int(exp["cv"]["seed"]) + stable_int(arm),
        )
        aggregate["auc_ci_low"] = low
        aggregate["auc_ci_high"] = high
        fold_aucs: list[float] = []
        fold_metrics: list[dict[str, Any]] = []
        for fold, fold_frame in frame.groupby("fold"):
            metric = classification_metrics(
                y_true=fold_frame["target_index"].to_numpy(dtype=int),
                probabilities=fold_frame[probability_columns].to_numpy(dtype=float),
                categories=cohort.categories,
                positive_index=cohort.positive_index,
            )
            metric["fold"] = int(fold)
            fold_metrics.append(metric)
            if metric.get("roc_auc") is not None:
                fold_aucs.append(float(metric["roc_auc"]))
            fold_rows.append(
                {
                    "arm": arm,
                    "fold": int(fold),
                    "n": metric.get("n"),
                    "roc_auc": metric.get("roc_auc"),
                    "balanced_accuracy": metric.get("balanced_accuracy"),
                    "macro_f1": metric.get("macro_f1"),
                    "accuracy": metric.get("accuracy"),
                    "sensitivity": metric.get("sensitivity"),
                    "specificity": metric.get("specificity"),
                    "class_balance": json.dumps(metric.get("class_balance", {}), sort_keys=True),
                }
            )
        arm_payloads[arm] = {
            "aggregate": aggregate,
            "fold_metrics": fold_metrics,
            "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else None,
            "fold_auc_sd": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else None,
        }
    return arm_payloads, pd.concat(oof_frames, ignore_index=True), pd.DataFrame(fold_rows)


def run_experiment(
    *,
    config: dict[str, Any],
    experiment_raw: dict[str, Any],
    output_root: Path,
    project_progress_path: Path,
    project_index: int,
    project_total: int,
) -> Path:
    exp = resolve_experiment(config, experiment_raw)
    signature = experiment_signature(config, exp)
    config_hash = stable_hash(signature)
    exp_dir = output_root / f"{slug(exp['id'])}__cfg-{config_hash[:8]}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "run.log"
    event_path = exp_dir / "events.jsonl"
    progress_path = exp_dir / "progress.json"
    manifest_path = exp_dir / "manifest.json"
    started = time.time()

    if (exp_dir / "metrics.json").exists():
        try:
            metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
            if metrics.get("config_hash") == config_hash and metrics.get("status") == "complete":
                append_log(log_path, "Experiment already complete; skipping.")
                return exp_dir
        except Exception:
            pass

    atomic_json(
        manifest_path,
        {
            "status": "running",
            "experiment_id": exp["id"],
            "config_hash": config_hash,
            "started_at": now_iso(),
            "signature": signature,
        },
    )
    save_project(exp_dir / "resolved_config.yaml", {**config, "experiments": [exp]})
    append_log(log_path, f"Starting experiment {exp['id']} ({config_hash}).")
    project_progress = {
        "event": "experiment_start",
        "timestamp": now_iso(),
        "experiment": exp["id"],
        "experiment_index": project_index,
        "experiment_total": project_total,
        "status": "running",
    }
    best_effort_json(progress_path, project_progress)
    best_effort_json(project_progress_path, project_progress)
    append_jsonl(event_path, project_progress)

    try:
        cohort = build_cohort(config, exp, save_dir=exp_dir)
        source_dims = inspect_source_dimensions(cohort.records, cohort.source_specs)
        atomic_json(exp_dir / "source_dimensions.json", source_dims)
        append_log(
            log_path,
            f"Final paired cohort: N={len(cohort.records)}, balance={cohort.summary['final_class_balance']}.",
        )
        folds = create_or_load_folds(
            exp_dir=exp_dir,
            cohort=cohort,
            exp=exp,
            config_hash=config_hash,
        )
        fusion = exp["fusion"]
        arms = ["image_only", "clinical_only"] if exp.get("include_controls", True) else []
        if fusion in {"concat", "gated"}:
            arms.append("fused")
        if not arms:
            raise ValueError("At least one model arm must be enabled.")

        predictions_by_arm: dict[str, list[pd.DataFrame]] = {arm: [] for arm in arms}
        for arm_index, arm in enumerate(arms):
            for fold_index, (train_indices, valid_indices) in enumerate(folds):
                project_progress.update(
                    {
                        "event": "fold_start",
                        "timestamp": now_iso(),
                        "experiment": exp["id"],
                        "experiment_index": project_index,
                        "experiment_total": project_total,
                        "arm": arm,
                        "arm_index": arm_index + 1,
                        "arm_total": len(arms),
                        "fold": fold_index,
                        "folds": len(folds),
                        "status": "running",
                    }
                )
                best_effort_json(progress_path, project_progress)
                best_effort_json(project_progress_path, project_progress)
                pred = train_fold_arm(
                    exp_dir=exp_dir,
                    exp=exp,
                    cohort=cohort,
                    source_dims=source_dims,
                    fold_index=fold_index,
                    train_indices=train_indices,
                    valid_indices=valid_indices,
                    arm=arm,
                    fusion_method=fusion,
                    config_hash=config_hash,
                    event_path=event_path,
                    progress_path=progress_path,
                    log_path=log_path,
                    project_progress=project_progress,
                    project_progress_path=project_progress_path,
                )
                predictions_by_arm[arm].append(pred)
                best_effort_json(project_progress_path, project_progress)

        all_predictions = {
            arm: pd.concat(frames, ignore_index=True)
            for arm, frames in predictions_by_arm.items()
        }
        if fusion == "late_average":
            if "image_only" not in all_predictions or "clinical_only" not in all_predictions:
                raise RuntimeError("Late averaging requires image-only and clinical-only controls.")
            all_predictions["late_average"] = combine_late_average(
                all_predictions["image_only"],
                all_predictions["clinical_only"],
                cohort.categories,
            )

        arm_payloads, oof, fold_metrics = summarize_predictions(
            all_predictions=all_predictions,
            cohort=cohort,
            exp=exp,
        )
        oof.to_csv(exp_dir / "oof_predictions.csv", index=False)
        fold_metrics.to_csv(exp_dir / "fold_metrics.csv", index=False)
        payload = {
            "status": "complete",
            "config_hash": config_hash,
            "experiment": exp,
            "cohort": cohort.summary,
            "source_dimensions": source_dims,
            "arms": arm_payloads,
            "runtime_seconds": time.time() - started,
            "completed_at": now_iso(),
        }
        atomic_json(exp_dir / "metrics.json", payload)
        write_experiment_report(
            experiment_dir=exp_dir,
            experiment=exp,
            cohort_summary=cohort.summary,
            metrics_payload=payload,
        )
        atomic_json(
            manifest_path,
            {
                "status": "complete",
                "experiment_id": exp["id"],
                "config_hash": config_hash,
                "started_at": datetime.fromtimestamp(started).astimezone().isoformat(timespec="seconds"),
                "completed_at": now_iso(),
                "runtime_seconds": time.time() - started,
            },
        )
        complete_event = {
            "event": "experiment_complete",
            "timestamp": now_iso(),
            "experiment": exp["id"],
            "experiment_index": project_index,
            "experiment_total": project_total,
            "status": "complete",
            "runtime_seconds": time.time() - started,
        }
        append_jsonl(event_path, complete_event)
        best_effort_json(progress_path, complete_event)
        best_effort_json(project_progress_path, complete_event)
        append_log(log_path, f"Completed experiment {exp['id']} in {time.time() - started:.1f}s.")
        return exp_dir
    except Exception as exc:
        error_text = traceback.format_exc()
        append_log(log_path, f"FAILED: {exc}\n{error_text}")
        failed = {
            "status": "failed",
            "experiment_id": exp["id"],
            "config_hash": config_hash,
            "failed_at": now_iso(),
            "runtime_seconds": time.time() - started,
            "error": str(exc),
            "traceback": error_text,
        }
        atomic_json(manifest_path, failed)
        best_effort_json(progress_path, {"event": "experiment_failed", **failed})
        best_effort_json(project_progress_path, {"event": "experiment_failed", **failed})
        append_jsonl(event_path, {"event": "experiment_failed", **failed})
        raise


def run_project(
    config_path: Path,
    *,
    experiment_ids: list[str] | None = None,
    validate_only: bool = False,
) -> int:
    config = load_project(config_path)
    errors = validate_project(config)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 2
    output_root = resolve_output_root(config, SCRIPT_DIR)
    output_root.mkdir(parents=True, exist_ok=True)
    projects_dir = output_root / "projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
    snapshot = projects_dir / f"{slug(config['project']['name'])}__{stable_hash(config, 8)}.yaml"
    save_project(snapshot, config)

    experiments = [resolve_experiment(config, exp) for exp in config.get("experiments", [])]
    if experiment_ids:
        wanted = set(experiment_ids)
        experiments = [exp for exp in experiments if exp["id"] in wanted]
    if not experiments:
        print("No experiments selected.", file=sys.stderr)
        return 2

    if validate_only:
        for exp in experiments:
            bundle = build_cohort(config, exp)
            print(
                f"VALID {exp['id']}: N={bundle.summary['final_paired_n']}, "
                f"balance={bundle.summary['final_class_balance']}"
            )
        return 0

    project_progress_path = output_root / "project_progress.json"
    failures = 0
    for index, exp in enumerate(experiments, start=1):
        try:
            run_experiment(
                config=config,
                experiment_raw=exp,
                output_root=output_root,
                project_progress_path=project_progress_path,
                project_index=index,
                project_total=len(experiments),
            )
        except Exception:
            failures += 1
    summary, failed = aggregate_experiment_outputs(output_root)
    best_effort_json(
        project_progress_path,
        {
            "event": "project_complete",
            "timestamp": now_iso(),
            "status": "complete" if failures == 0 else "complete_with_failures",
            "experiment_total": len(experiments),
            "failed_experiments": failures,
            "summary_csv": str(summary),
            "failed_csv": str(failed),
        },
    )
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run resumable HAEOS multimodal experiments.")
    parser.add_argument("config", nargs="?", help="Project YAML/JSON")
    parser.add_argument("--experiment", action="append", default=[], help="Experiment id to run")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--aggregate", help="Aggregate an output root and exit")
    args = parser.parse_args()
    if args.aggregate:
        summary, failed = aggregate_experiment_outputs(Path(args.aggregate))
        print(summary)
        print(failed)
        return 0
    if not args.config:
        parser.error("config is required unless --aggregate is used")
    return run_project(
        Path(args.config),
        experiment_ids=args.experiment or None,
        validate_only=args.validate_only,
    )


if __name__ == "__main__":
    raise SystemExit(main())
