from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from Module_Multimodal_Config import atomic_write_text, jsonable


def _safe_float(value: Any) -> float | None:
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except Exception:
        return None


def classification_metrics(
    *,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    categories: list[str],
    positive_index: int,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    y_pred = probabilities.argmax(axis=1)
    n_classes = len(categories)
    metrics: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": _safe_float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": _safe_float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": _safe_float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "class_balance": {
            categories[i]: int((y_true == i).sum()) for i in range(n_classes)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(n_classes))
        ).tolist(),
    }
    try:
        if n_classes == 2:
            metrics["roc_auc"] = _safe_float(
                roc_auc_score((y_true == positive_index).astype(int), probabilities[:, positive_index])
            )
        else:
            one_hot = np.eye(n_classes)[y_true]
            metrics["roc_auc"] = _safe_float(
                roc_auc_score(one_hot, probabilities, average="macro", multi_class="ovr")
            )
    except Exception:
        metrics["roc_auc"] = None

    per_class: dict[str, Any] = {}
    for idx, category in enumerate(categories):
        binary_true = (y_true == idx).astype(int)
        binary_pred = (y_pred == idx).astype(int)
        cm = confusion_matrix(binary_true, binary_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan
        precision = tp / (tp + fp) if tp + fp else np.nan
        npv = tn / (tn + fn) if tn + fn else np.nan
        per_class[category] = {
            "support": int(binary_true.sum()),
            "sensitivity": _safe_float(sensitivity),
            "specificity": _safe_float(specificity),
            "precision": _safe_float(precision),
            "npv": _safe_float(npv),
            "f1": _safe_float(
                f1_score(binary_true, binary_pred, zero_division=0)
            ),
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
        }
    metrics["per_class"] = per_class
    positive_name = categories[positive_index]
    metrics["positive_class"] = positive_name
    metrics["sensitivity"] = per_class[positive_name]["sensitivity"]
    metrics["specificity"] = per_class[positive_name]["specificity"]
    return metrics


def bootstrap_auc_ci(
    *,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_classes: int,
    positive_index: int,
    iterations: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if iterations <= 0:
        return None, None
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    values: list[float] = []
    n = len(y_true)
    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        y = y_true[idx]
        p = probabilities[idx]
        if len(np.unique(y)) < 2:
            continue
        try:
            if n_classes == 2:
                score = roc_auc_score((y == positive_index).astype(int), p[:, positive_index])
            else:
                one_hot = np.eye(n_classes)[y]
                score = roc_auc_score(one_hot, p, average="macro", multi_class="ovr")
            if np.isfinite(score):
                values.append(float(score))
        except Exception:
            continue
    if len(values) < 20:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def write_experiment_report(
    *,
    experiment_dir: Path,
    experiment: dict[str, Any],
    cohort_summary: dict[str, Any],
    metrics_payload: dict[str, Any],
) -> Path:
    lines: list[str] = []
    lines.append(f"# Multimodal experiment: {experiment['id']}\n")
    lines.append("## Configuration\n")
    lines.append(f"- Target: `{experiment['target']}`")
    lines.append(f"- Image sources: {', '.join(experiment['image_sources'])}")
    lines.append(f"- Clinical feature set: `{experiment['clinical_feature_set']}`")
    lines.append(f"- Fusion: `{experiment['fusion']}`")
    lines.append(f"- Cross-validation: {experiment['cv']['n_splits']}-fold, seed {experiment['cv']['seed']}")
    source_details = cohort_summary.get("image_source_details", {})
    for source_id in experiment.get("image_sources", []):
        detail = source_details.get(source_id, {})
        lines.append(
            f"- Image source `{source_id}`: extractor={detail.get('extractor', '')}, "
            f"level={detail.get('level', '')}, aggregation={detail.get('aggregation', '')}"
        )
    training = experiment.get("training", {})
    lines.append(
        "- Training: "
        f"epochs={training.get('max_epochs')}, patience={training.get('patience')}, "
        f"batch={training.get('batch_size')}, bag={training.get('bag_size')}, "
        f"lr={training.get('learning_rate')}"
    )
    lines.append("")
    lines.append("## Cohort audit\n")
    before_balance = cohort_summary.get("target_and_image_class_balance", {})
    final_balance = cohort_summary.get("final_class_balance", {})
    lines.append(
        f"- Target-and-image eligible patients before clinical complete-case filtering: "
        f"**{cohort_summary.get('target_and_image_eligible_n', 0)}** "
        + "(" + ", ".join(f"{key}={value}" for key, value in before_balance.items()) + ")"
    )
    lines.append(
        f"- Final paired complete-case cohort: **{cohort_summary['final_paired_n']}** "
        + "(" + ", ".join(f"{key}={value}" for key, value in final_balance.items()) + ")"
    )
    lines.append(f"- Clinical variables: {', '.join(cohort_summary.get('clinical_features', []))}")
    lines.append(
        f"- Patients excluded after target/image/clinical checks: {cohort_summary.get('excluded_n', 0)}"
    )
    reasons = cohort_summary.get("exclusion_reason_counts", {})
    if reasons:
        lines.append(
            "- Exclusion counts: "
            + ", ".join(f"{key}={value}" for key, value in sorted(reasons.items()))
        )
    missingness = cohort_summary.get("missingness_by_feature", {})
    if missingness:
        lines.append(
            "- Selected-feature missingness: "
            + ", ".join(f"{key}={value}" for key, value in missingness.items())
        )
    lines.append("")
    lines.append("## Aggregated out-of-fold performance\n")
    lines.append("| Arm | N | ROC AUC | Balanced accuracy | Macro F1 | Sensitivity | Specificity |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm, arm_payload in metrics_payload.get("arms", {}).items():
        metric = arm_payload.get("aggregate", {})
        def fmt(key: str) -> str:
            value = metric.get(key)
            return "NA" if value is None else f"{float(value):.3f}"
        lines.append(
            f"| {arm} | {metric.get('n', '')} | {fmt('roc_auc')} | {fmt('balanced_accuracy')} | "
            f"{fmt('macro_f1')} | {fmt('sensitivity')} | {fmt('specificity')} |"
        )
    lines.append("")
    lines.append("## Files\n")
    lines.append("- `cohort_audit.csv`: patient-level inclusion/exclusion audit")
    lines.append("- `fold_assignments.csv`: frozen patient folds")
    lines.append("- `oof_predictions.csv`: all out-of-fold probabilities")
    lines.append("- `fold_metrics.csv`: fold-wise performance")
    lines.append("- `metrics.json`: canonical machine-readable results")
    lines.append("- `run.log` and `events.jsonl`: execution audit trail")
    report_path = experiment_dir / "report.md"
    atomic_write_text(report_path, "\n".join(lines) + "\n")
    return report_path


def aggregate_experiment_outputs(output_root: Path) -> tuple[Path, Path]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for metrics_path in output_root.rglob("metrics.json"):
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            experiment = payload.get("experiment", {})
            cohort = payload.get("cohort", {})
            for arm, arm_payload in payload.get("arms", {}).items():
                metric = arm_payload.get("aggregate", {})
                source_details = cohort.get("image_source_details", {})
                row = {
                    "experiment_id": experiment.get("id"),
                    "target": experiment.get("target"),
                    "arm": arm,
                    "n": metric.get("n"),
                    "class_balance": json.dumps(metric.get("class_balance", {}), sort_keys=True),
                    "target_image_eligible_n": cohort.get("target_and_image_eligible_n"),
                    "target_image_class_balance": json.dumps(
                        cohort.get("target_and_image_class_balance", {}), sort_keys=True
                    ),
                    "final_paired_n": cohort.get("final_paired_n"),
                    "excluded_n": cohort.get("excluded_n"),
                    "exclusion_reason_counts": json.dumps(
                        cohort.get("exclusion_reason_counts", {}), sort_keys=True
                    ),
                    "image_sources": ";".join(experiment.get("image_sources", [])),
                    "extractors": ";".join(
                        str(source_details.get(source_id, {}).get("extractor", ""))
                        for source_id in experiment.get("image_sources", [])
                    ),
                    "image_levels": ";".join(
                        str(source_details.get(source_id, {}).get("level", ""))
                        for source_id in experiment.get("image_sources", [])
                    ),
                    "aggregations": ";".join(
                        str(source_details.get(source_id, {}).get("aggregation", ""))
                        for source_id in experiment.get("image_sources", [])
                    ),
                    "image_source_details": json.dumps(source_details, sort_keys=True),
                    "clinical_feature_set": experiment.get("clinical_feature_set"),
                    "clinical_feature_count": len(cohort.get("clinical_features", [])),
                    "clinical_features": ";".join(cohort.get("clinical_features", [])),
                    "fusion": experiment.get("fusion"),
                    "roc_auc": metric.get("roc_auc"),
                    "auc_ci_low": metric.get("auc_ci_low"),
                    "auc_ci_high": metric.get("auc_ci_high"),
                    "balanced_accuracy": metric.get("balanced_accuracy"),
                    "macro_f1": metric.get("macro_f1"),
                    "accuracy": metric.get("accuracy"),
                    "sensitivity": metric.get("sensitivity"),
                    "specificity": metric.get("specificity"),
                    "fold_auc_mean": arm_payload.get("fold_auc_mean"),
                    "fold_auc_sd": arm_payload.get("fold_auc_sd"),
                    "status": payload.get("status"),
                    "runtime_seconds": payload.get("runtime_seconds"),
                    "output_directory": str(metrics_path.parent),
                    "config_hash": payload.get("config_hash"),
                }
                rows.append(row)
        except Exception as exc:
            failures.append({"path": str(metrics_path), "error": str(exc)})

    for manifest_path in output_root.rglob("manifest.json"):
        if (manifest_path.parent / "metrics.json").exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") == "failed":
                failures.append(
                    {
                        "path": str(manifest_path.parent),
                        "error": manifest.get("error", "Experiment failed"),
                    }
                )
        except Exception:
            continue

    summaries = output_root / "summaries"
    summaries.mkdir(parents=True, exist_ok=True)
    summary_path = summaries / "multimodal_experiments_summary.csv"
    failed_path = summaries / "failed_experiments.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    pd.DataFrame(failures).to_csv(failed_path, index=False)
    atomic_write_text(
        summaries / "aggregation_manifest.json",
        json.dumps(
            jsonable(
                {
                    "experiment_arm_rows": len(rows),
                    "failed_rows": len(failures),
                    "summary_csv": str(summary_path),
                    "failed_csv": str(failed_path),
                }
            ),
            indent=2,
        ),
    )
    return summary_path, failed_path
