from __future__ import annotations

import contextlib
import csv
import json
import logging
import shutil
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import DatasetVersion, ModelVersion, TrainingJob, TrainingMetric
from app.db.session import SessionLocal
from app.services.training_service import get_job_work_dir
from app.training.control import TrainingStopped
from app.training.unet_train import train_unet
from app.training.yolo_train import train_yolo
from app.workers.celery_app import celery_app


logger = logging.getLogger(__name__)


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _append_job_log(work_dir: Path, message: str) -> None:
    log_path = work_dir / "log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(f"[{_timestamp()}] {message}\n")


class _TeeStream:
    def __init__(self, primary, log_handle) -> None:
        self.primary = primary
        self.log_handle = log_handle
        self.encoding = getattr(primary, "encoding", "utf-8")

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.log_handle.write(data)
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        self.log_handle.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.primary, "isatty", lambda: False)())


@contextlib.contextmanager
def _capture_training_output(log_path: Path) -> Iterator[None]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1, newline="") as handle:
        formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
        handler = logging.StreamHandler(handle)
        handler.setFormatter(formatter)
        target_loggers = [logging.getLogger(), logging.getLogger("ultralytics")]
        for target_logger in target_loggers:
            target_logger.addHandler(handler)
        try:
            with contextlib.redirect_stdout(_TeeStream(sys.stdout, handle)), contextlib.redirect_stderr(
                _TeeStream(sys.stderr, handle)
            ):
                yield
        finally:
            for target_logger in target_loggers:
                target_logger.removeHandler(handler)


def _read_final_metrics(results_csv: Path) -> dict:
    if not results_csv.exists():
        return {}

    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}

    final_row = rows[-1]
    metrics: dict[str, float | str] = {}
    for key, value in final_row.items():
        clean_key = key.strip()
        clean_value = value.strip() if isinstance(value, str) else value
        if clean_value in {"", None}:
            continue
        try:
            metrics[clean_key] = float(clean_value)
        except (TypeError, ValueError):
            metrics[clean_key] = clean_value
    return metrics


def _read_model_metrics(work_dir: Path) -> dict:
    metrics = _read_final_metrics(work_dir / "results.csv")
    metrics.update(_read_final_metrics(work_dir / "test_results.csv"))
    return metrics


def _read_metric_rows(results_csv: Path) -> list[dict[str, str]]:
    if not results_csv.exists():
        return []
    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{(key or "").strip(): (value or "").strip() for key, value in row.items()} for row in reader]


def _as_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _metric_split_and_name(key: str) -> tuple[str | None, str]:
    for split in ("train", "val", "test"):
        prefix = f"{split}/"
        if key.startswith(prefix):
            return split, key[len(prefix) :]
    if key in {"pixel_accuracy", "miou", "mean_dice"}:
        return "val", key
    return None, key


def _metric_selected(key: str, selected_metrics: set[str]) -> bool:
    if not selected_metrics or key in selected_metrics:
        return True
    split, metric_name = _metric_split_and_name(key)
    if split == "test":
        return metric_name in selected_metrics or f"val/{metric_name}" in selected_metrics
    return False


def _sync_training_metrics(job_id: int, results_csv: Path) -> None:
    rows = _read_metric_rows(results_csv) + _read_metric_rows(results_csv.parent / "test_results.csv")
    if not rows:
        return

    with SessionLocal() as db:
        job = db.get(TrainingJob, job_id)
        if job is None:
            return
        selected_metrics = set(job.selected_metrics_json or [])
        db.query(TrainingMetric).filter(TrainingMetric.training_job_id == job.id).delete()

        metric_rows: list[TrainingMetric] = []
        max_epoch = 0
        for row_index, row in enumerate(rows, start=1):
            epoch_value = _as_float(row.get("epoch", ""))
            epoch = int(epoch_value) if epoch_value is not None else row_index
            max_epoch = max(max_epoch, epoch)
            for key, raw_value in row.items():
                if key in {"epoch", "time"} or not key:
                    continue
                if not _metric_selected(key, selected_metrics):
                    continue
                value = _as_float(raw_value)
                if value is None:
                    continue
                split, metric_name = _metric_split_and_name(key)
                metric_rows.append(
                    TrainingMetric(
                        training_job_id=job.id,
                        epoch=epoch,
                        step=None,
                        split=split,
                        metric_key=metric_name,
                        metric_value=value,
                        metric_unit=None,
                    )
                )

        db.add_all(metric_rows)
        total_epochs = int(
            (job.normalized_config_json or {}).get("epochs")
            or (job.resolved_args_json or {}).get("epochs")
            or 0
        )
        if total_epochs > 0:
            job.progress = min(95.0, round((max_epoch / total_epochs) * 100, 2))
        db.commit()


def _sync_training_metrics_safely(job_id: int, results_csv: Path) -> None:
    try:
        _sync_training_metrics(job_id, results_csv)
    except SQLAlchemyError:
        logger.exception("Failed to synchronize metrics for training job %s", job_id)


def _run_training_with_metric_polling(job_id: int, work_dir: Path, train_callable) -> None:
    errors: list[BaseException] = []

    def target() -> None:
        try:
            train_callable()
        except BaseException as exc:  # noqa: BLE001 - preserve worker failure handling.
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    results_csv = work_dir / "results.csv"
    while thread.is_alive():
        _sync_training_metrics_safely(job_id, results_csv)
        time.sleep(5)
    thread.join()
    if errors:
        raise errors[0]
    _sync_training_metrics_safely(job_id, results_csv)


def _stop_requested(job_id: int) -> bool:
    with SessionLocal() as db:
        job = db.get(TrainingJob, job_id)
        return job is None or job.status in {"stopping", "stopped"}


def _checkpoint_belongs_to_run(path: Path, started_at: datetime | None) -> bool:
    if not path.exists():
        return False
    if started_at is None:
        return True
    checkpoint_time = datetime.fromtimestamp(path.stat().st_mtime)
    return checkpoint_time >= started_at - timedelta(seconds=2)


def _resolve_checkpoint_paths(job: TrainingJob, work_dir: Path) -> tuple[Path | None, Path | None]:
    weights_dir = work_dir / "weights"
    best_path = weights_dir / "best.pt"
    last_path = weights_dir / "last.pt"
    inference_path = best_path if _checkpoint_belongs_to_run(best_path, job.started_at) else None
    resume_path = last_path if _checkpoint_belongs_to_run(last_path, job.started_at) else None
    if inference_path is None:
        inference_path = resume_path
    if resume_path is None:
        resume_path = inference_path
    return inference_path, resume_path


def register_model_version(
    db: Session,
    job: TrainingJob,
    work_dir: Path,
    *,
    model_status: str,
    require_checkpoint: bool,
) -> ModelVersion | None:
    existing = db.query(ModelVersion).filter(ModelVersion.training_job_id == job.id).one_or_none()
    inference_path, resume_path = _resolve_checkpoint_paths(job, work_dir)
    if inference_path is None:
        if existing is not None and not require_checkpoint:
            existing.status = "interrupted"
            return existing
        if require_checkpoint:
            raise RuntimeError(f"Training completed but no model weight was found in {work_dir / 'weights'}")
        return None

    model_name = f"{job.model_name}-job-{job.id}"
    if model_status == "interrupted":
        model_name = f"{model_name}-interrupted"

    if existing is not None:
        existing.name = model_name
        existing.status = model_status
        existing.model_path = str(inference_path.resolve())
        existing.resume_path = str(resume_path.resolve()) if resume_path is not None else None
        existing.metrics_json = _read_model_metrics(work_dir)
        return existing

    model_version = ModelVersion(
        training_job_id=job.id,
        name=model_name,
        model_name=job.model_name,
        status=model_status,
        model_path=str(inference_path.resolve()),
        resume_path=str(resume_path.resolve()) if resume_path is not None else None,
        onnx_path=None,
        metrics_json=_read_model_metrics(work_dir),
        created_by=job.created_by,
    )
    db.add(model_version)
    return model_version


@celery_app.task(name="app.workers.training_tasks.train_detection_job")
def train_detection_job(job_id: int) -> None:
    run_training_job(job_id)


def run_training_job(job_id: int) -> None:
    work_dir = get_job_work_dir(job_id)
    try:
        with SessionLocal() as db:
            job = db.get(TrainingJob, job_id)
            if job is None:
                return
            if job.status in {"stopping", "stopped"}:
                job.status = "stopped"
                job.error_message = None
                job.finished_at = datetime.now()
                db.commit()
                return

            is_resume = bool((job.resolved_args_json or {}).get("resume_checkpoint"))
            job.status = "running"
            if not is_resume:
                job.progress = 0.0
            job.started_at = datetime.now()
            job.finished_at = None
            db.commit()

            version = db.get(DatasetVersion, job.dataset_version_id)
            if version is None or not version.export_path:
                raise RuntimeError("Dataset version export is missing")

            source_data_yaml = Path(version.export_path) / "dataset.yaml"
            if not source_data_yaml.exists():
                raise RuntimeError(f"dataset.yaml not found: {source_data_yaml}")

            work_dir.mkdir(parents=True, exist_ok=True)
            data_yaml = work_dir / "dataset.yaml"
            shutil.copy2(source_data_yaml, data_yaml)
            job.work_dir = str(work_dir)
            log_path = work_dir / "log.txt"
            if is_resume:
                log_path.touch(exist_ok=True)
                _append_job_log(work_dir, f"Resume requested for job {job.id}")
            else:
                log_path.write_text("", encoding="utf-8")
            job.log_path = str(log_path)
            model_name = job.model_name
            resolved_args = dict(job.resolved_args_json or {})
            db.commit()

            safe_args = dict(resolved_args)
            _append_job_log(work_dir, f"Job {job.id} started")
            _append_job_log(work_dir, f"Model: {model_name}")
            _append_job_log(work_dir, f"Task type: {job.task_type}")
            _append_job_log(work_dir, f"Dataset version: {job.dataset_version_id}")
            _append_job_log(work_dir, f"Work directory: {work_dir.resolve()}")
            _append_job_log(work_dir, f"Resolved args: {json.dumps(safe_args, ensure_ascii=False, default=str)}")

        def run_training() -> None:
            with _capture_training_output(work_dir / "log.txt"):
                print(f"[{_timestamp()}] Training process entered", flush=True)
                if model_name == "unet":
                    train_unet(
                        data_yaml=data_yaml,
                        project_dir=work_dir.parent,
                        run_name=work_dir.name,
                        args=resolved_args,
                        stop_requested=lambda: _stop_requested(job_id),
                        log_callback=lambda message: print(f"[{_timestamp()}] {message}", flush=True),
                    )
                else:
                    train_yolo(
                        data_yaml=data_yaml,
                        project_dir=work_dir.parent,
                        run_name=work_dir.name,
                        args=resolved_args,
                        stop_requested=lambda: _stop_requested(job_id),
                    )
                print(f"[{_timestamp()}] Training process exited", flush=True)

        _run_training_with_metric_polling(job_id, work_dir, run_training)
        if _stop_requested(job_id):
            raise TrainingStopped("Training stopped by user")

        with SessionLocal() as db:
            job = db.get(TrainingJob, job_id)
            if job is None:
                return
            register_model_version(
                db,
                job,
                work_dir,
                model_status="completed",
                require_checkpoint=True,
            )
            job.status = "completed"
            job.progress = 100.0
            job.error_message = None
            job.finished_at = datetime.now()
            _append_job_log(work_dir, "Training completed and model version registered")
            db.commit()
    except TrainingStopped:
        _append_job_log(work_dir, "Stop requested by user")
        _sync_training_metrics_safely(job_id, work_dir / "results.csv")
        with SessionLocal() as db:
            job = db.get(TrainingJob, job_id)
            if job is not None:
                register_model_version(
                    db,
                    job,
                    work_dir,
                    model_status="interrupted",
                    require_checkpoint=False,
                )
                job.status = "stopped"
                job.error_message = None
                job.finished_at = datetime.now()
                _append_job_log(work_dir, "Training stopped; interrupted model version registered when weights are available")
                db.commit()
    except Exception as exc:
        logger.exception("Training job %s failed", job_id)
        _append_job_log(work_dir, f"Training failed: {exc}")
        _append_job_log(work_dir, traceback.format_exc())
        with SessionLocal() as db:
            job = db.get(TrainingJob, job_id)
            if job is not None:
                job.status = "failed"
                job.error_message = str(exc)
                job.finished_at = datetime.now()
                db.commit()
        raise
