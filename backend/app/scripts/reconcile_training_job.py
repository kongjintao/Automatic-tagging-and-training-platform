from __future__ import annotations

import argparse
import time

from app.db.models import TrainingJob
from app.db.session import SessionLocal
from app.services.training_service import get_job_work_dir
from app.workers.training_tasks import register_model_version


TERMINAL_STATUSES = {"completed", "failed", "stopped"}


def reconcile_training_job(job_id: int) -> bool:
    with SessionLocal() as db:
        job = db.get(TrainingJob, job_id)
        if job is None:
            raise ValueError(f"Training job not found: {job_id}")
        if job.status not in TERMINAL_STATUSES:
            return False
        if job.status == "failed":
            return True

        model_status = "interrupted" if job.status == "stopped" else "completed"
        register_model_version(
            db,
            job,
            get_job_work_dir(job.id),
            model_status=model_status,
            require_checkpoint=job.status == "completed",
        )
        db.commit()
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile model artifacts for a training job.")
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()

    while True:
        if reconcile_training_job(args.job_id):
            print(f"Training job {args.job_id} artifacts reconciled.")
            return
        if not args.wait:
            print(f"Training job {args.job_id} is not terminal.")
            return
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    main()
