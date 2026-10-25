from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import (
    Annotation,
    Dataset,
    DatasetVersion,
    Image,
    Label,
    ModelVersion,
    Project,
    TrainingJob,
    TrainingMetric,
)


MAX_CONTEXT_TEXT_CHARS = 4000
MAX_RECENT_METRIC_ROWS = 40
MAX_FRONTEND_CONTEXT_CHARS = 2000


def build_agent_context(
    db: Session,
    *,
    frontend_context: dict[str, Any],
    dataset_id: int | None = None,
    training_job_id: int | None = None,
    model_id: int | None = None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "frontend_context": _safe_frontend_context(frontend_context),
        "available_context": [],
        "warnings": [],
        "readonly_policy": {
            "agent_can_execute_platform_actions": False,
            "allowed_scope": "read-only analysis and suggestions",
        },
    }

    model = db.get(ModelVersion, model_id) if model_id else None
    if model is not None:
        context["model_version"] = _model_summary(model)
        context["available_context"].append("model_version")
        training_job_id = training_job_id or model.training_job_id

    job = db.get(TrainingJob, training_job_id) if training_job_id else None
    version = db.get(DatasetVersion, job.dataset_version_id) if job is not None else None
    if job is not None:
        context["training_job"] = _training_job_summary(job, version)
        context["training_metrics"] = _training_metrics_summary(db, job, version)
        context["training_logs"] = _training_logs_tail(job)
        context["available_context"].extend(["training_job", "training_metrics"])
        if context["training_logs"].get("available"):
            context["available_context"].append("training_logs")
        dataset_id = dataset_id or (version.dataset_id if version is not None else None)

    if version is not None:
        context["dataset_version"] = _dataset_version_summary(version)
        context["available_context"].append("dataset_version")

    dataset = db.get(Dataset, dataset_id) if dataset_id else None
    if dataset is not None:
        context["dataset_summary"] = _dataset_summary(db, dataset)
        context["available_context"].append("dataset_summary")

    _append_context_warnings(context)
    return context


def _safe_frontend_context(frontend_context: dict[str, Any]) -> dict[str, Any]:
    if not frontend_context:
        return {}
    safe_keys = {
        "current_page",
        "route_path",
        "route_full_path",
        "dataset_id",
        "training_job_id",
        "model_id",
    }
    safe_context = {key: value for key, value in frontend_context.items() if key in safe_keys}
    serialized = json.dumps(safe_context, ensure_ascii=False, default=str)
    if len(serialized) <= MAX_FRONTEND_CONTEXT_CHARS:
        return safe_context
    return {"truncated": True, "raw": serialized[:MAX_FRONTEND_CONTEXT_CHARS]}


def _dataset_summary(db: Session, dataset: Dataset) -> dict[str, Any]:
    project = db.get(Project, dataset.project_id)
    label_rows = (
        db.query(Label)
        .filter(Label.dataset_id == dataset.id)
        .order_by(Label.sort_order, Label.id)
        .all()
    )
    image_status_rows = (
        db.query(Image.status, func.count(Image.id))
        .filter(Image.dataset_id == dataset.id)
        .group_by(Image.status)
        .all()
    )
    annotation_type_rows = (
        db.query(Annotation.type, func.count(Annotation.id))
        .join(Image, Annotation.image_id == Image.id)
        .filter(Image.dataset_id == dataset.id)
        .group_by(Annotation.type)
        .all()
    )
    class_distribution_rows = (
        db.query(Label.name, func.count(Annotation.id))
        .join(Annotation, Annotation.label_id == Label.id)
        .join(Image, Annotation.image_id == Image.id)
        .filter(Image.dataset_id == dataset.id)
        .group_by(Label.name)
        .order_by(Label.name)
        .all()
    )
    classification_distribution_rows = (
        db.query(Label.name, func.count(Image.id))
        .join(Image, Image.classification_label_id == Label.id)
        .filter(Image.dataset_id == dataset.id)
        .group_by(Label.name)
        .order_by(Label.name)
        .all()
    )
    latest_versions = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset.id)
        .order_by(DatasetVersion.id.desc())
        .limit(5)
        .all()
    )
    image_count = db.query(func.count(Image.id)).filter(Image.dataset_id == dataset.id).scalar() or 0
    annotated_images = (
        db.query(func.count(func.distinct(Annotation.image_id)))
        .join(Image, Annotation.image_id == Image.id)
        .filter(Image.dataset_id == dataset.id)
        .scalar()
        or 0
    )
    annotation_count = (
        db.query(func.count(Annotation.id))
        .join(Image, Annotation.image_id == Image.id)
        .filter(Image.dataset_id == dataset.id)
        .scalar()
        or 0
    )
    return {
        "id": dataset.id,
        "name": dataset.name,
        "project": {"id": project.id, "name": project.name} if project else None,
        "task_type": dataset.task_type,
        "image_count": image_count,
        "annotated_image_count": annotated_images,
        "annotation_count": annotation_count,
        "annotation_completion_rate": round(annotated_images / image_count, 4) if image_count else 0.0,
        "image_status_distribution": dict(image_status_rows),
        "annotation_type_distribution": dict(annotation_type_rows),
        "labels": [
            {"id": label.id, "name": label.name, "color": label.color, "sort_order": label.sort_order}
            for label in label_rows
        ],
        "instance_class_distribution": dict(class_distribution_rows),
        "classification_distribution": dict(classification_distribution_rows),
        "latest_versions": [_dataset_version_summary(version, include_class_map=False) for version in latest_versions],
    }


def _dataset_version_summary(version: DatasetVersion, *, include_class_map: bool = True) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": version.id,
        "dataset_id": version.dataset_id,
        "name": version.name,
        "task_type": version.task_type,
        "export_format": version.export_format,
        "image_count": version.image_count,
        "annotation_count": version.annotation_count,
        "train_ratio": version.train_ratio,
        "val_ratio": version.val_ratio,
        "test_ratio": version.test_ratio,
        "has_test_split": version.test_ratio > 0,
        "export_ready": bool(version.export_path),
    }
    if include_class_map:
        class_map = version.class_map_json or {}
        summary["class_map"] = class_map
        summary["foreground_class_count"] = len(class_map.get("classes", []))
        summary["class_count"] = summary["foreground_class_count"] + (1 if class_map.get("background") else 0)
    return summary


def _training_job_summary(job: TrainingJob, version: DatasetVersion | None) -> dict[str, Any]:
    return {
        "id": job.id,
        "dataset_version_id": job.dataset_version_id,
        "dataset_id": version.dataset_id if version is not None else None,
        "task_type": job.task_type,
        "model_name": job.model_name,
        "status": job.status,
        "progress": job.progress,
        "selected_metrics": job.selected_metrics_json or [],
        "config": job.normalized_config_json or job.config_json or {},
        "resolved_args": job.resolved_args_json or {},
        "error_message": job.error_message,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "has_work_dir": bool(job.work_dir),
        "has_log_file": bool(job.log_path and Path(job.log_path).exists()),
    }


def _training_metrics_summary(db: Session, job: TrainingJob, version: DatasetVersion | None) -> dict[str, Any]:
    rows = (
        db.query(TrainingMetric)
        .filter(TrainingMetric.training_job_id == job.id)
        .order_by(TrainingMetric.id)
        .all()
    )
    latest: dict[str, float] = {}
    best: dict[str, float] = {}
    trend: dict[str, dict[str, float | str]] = {}
    series: dict[str, list[tuple[int, float]]] = {}
    split_counts: dict[str, int] = {}

    for row in rows:
        key = _metric_context_key(row)
        latest[key] = row.metric_value
        split_counts[row.split or "unknown"] = split_counts.get(row.split or "unknown", 0) + 1
        if row.epoch is not None:
            series.setdefault(key, []).append((row.epoch, row.metric_value))
        if key not in best:
            best[key] = row.metric_value
        elif _metric_prefers_lower(key):
            best[key] = min(best[key], row.metric_value)
        else:
            best[key] = max(best[key], row.metric_value)

    for key, values in series.items():
        if len(values) < 2:
            continue
        first_epoch, first_value = values[0]
        last_epoch, last_value = values[-1]
        delta = last_value - first_value
        trend[key] = {
            "first_epoch": first_epoch,
            "first_value": first_value,
            "last_epoch": last_epoch,
            "last_value": last_value,
            "delta": delta,
            "direction": "down" if delta < 0 else "up" if delta > 0 else "flat",
        }

    warnings: list[str] = []
    has_test_metrics = any((row.split == "test") or _metric_context_key(row).startswith("test/") for row in rows)
    if version is not None and version.test_ratio <= 0 and not has_test_metrics:
        warnings.append("当前数据集版本没有测试集划分，因此不会产生测试集指标。")

    return {
        "row_count": len(rows),
        "split_counts": split_counts,
        "latest": latest,
        "best": best,
        "trend": trend,
        "recent_rows": [
            {
                "epoch": row.epoch,
                "split": row.split,
                "metric_key": row.metric_key,
                "metric_value": row.metric_value,
            }
            for row in rows[-MAX_RECENT_METRIC_ROWS:]
        ],
        "warnings": warnings,
    }


def _metric_context_key(row: TrainingMetric) -> str:
    if row.split:
        return f"{row.split}/{row.metric_key}"
    return row.metric_key


def _metric_prefers_lower(key: str) -> bool:
    normalized = key.lower()
    return "loss" in normalized or "error" in normalized


def _training_logs_tail(job: TrainingJob) -> dict[str, Any]:
    candidates = []
    if job.log_path:
        candidates.append(Path(job.log_path))
    if job.work_dir:
        candidates.append(Path(job.work_dir) / "log.txt")
    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        return {
            "available": True,
            "path_name": path.name,
            "tail": text[-MAX_CONTEXT_TEXT_CHARS:],
            "truncated": len(text) > MAX_CONTEXT_TEXT_CHARS,
        }
    return {"available": False, "tail": None}


def _model_summary(model: ModelVersion) -> dict[str, Any]:
    model_path = Path(model.model_path)
    return {
        "id": model.id,
        "name": model.name,
        "model_name": model.model_name,
        "training_job_id": model.training_job_id,
        "status": model.status,
        "model_file": model_path.name,
        "model_file_exists": model_path.exists(),
        "resume_checkpoint_available": bool(model.resume_path and Path(model.resume_path).exists()),
        "onnx_available": bool(model.onnx_path and Path(model.onnx_path).exists()),
        "metrics": model.metrics_json or {},
        "created_at": model.created_at.isoformat() if model.created_at else None,
    }


def _append_context_warnings(context: dict[str, Any]) -> None:
    if not any(key in context for key in ("dataset_summary", "training_job", "model_version")):
        context["warnings"].append("当前问题没有关联数据集、训练任务或模型版本，Agent 只能给通用建议。")
    metrics_warnings = context.get("training_metrics", {}).get("warnings", [])
    context["warnings"].extend(metrics_warnings)
