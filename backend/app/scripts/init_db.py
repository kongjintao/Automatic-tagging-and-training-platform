from __future__ import annotations

from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import OperationalError

from app.core.config import get_settings
from app.db import models  # noqa: F401
from app.db.session import Base, engine


def _masked_database_url(database_url: str) -> str:
    url = make_url(database_url)
    if url.password:
        url = url.set(password="***")
    return str(url)


def _add_column_if_missing(engine: Engine, table_name: str, column_name: str, ddl: str) -> None:
    inspector = inspect(engine)
    existing = {column["name"] for column in inspector.get_columns(table_name)}
    if column_name in existing:
        return
    with engine.begin() as connection:
        connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {ddl}"))
    print(f"Added missing column: {table_name}.{column_name}")


def _apply_lightweight_migrations(engine: Engine) -> None:
    _add_column_if_missing(engine, "images", "classification_label_id", "classification_label_id INT NULL")
    _add_column_if_missing(engine, "dataset_versions", "class_map_json", "class_map_json JSON NULL")
    _add_column_if_missing(
        engine,
        "model_versions",
        "status",
        "status VARCHAR(32) NOT NULL DEFAULT 'completed'",
    )
    _add_column_if_missing(engine, "model_versions", "resume_path", "resume_path VARCHAR(500) NULL")


def _backfill_model_artifact_metadata(engine: Engine) -> None:
    with engine.begin() as connection:
        rows = list(
            connection.execute(
                text(
                    """
                    SELECT
                        model_versions.id,
                        model_versions.model_path,
                        model_versions.resume_path,
                        training_jobs.status AS training_status
                    FROM model_versions
                    JOIN training_jobs ON training_jobs.id = model_versions.training_job_id
                    """
                )
            ).mappings()
        )
        for row in rows:
            updates: dict[str, str] = {}
            model_path = row["model_path"]
            if not row["resume_path"] and model_path:
                last_path = Path(model_path).with_name("last.pt")
                if last_path.exists():
                    updates["resume_path"] = str(last_path.resolve())
            if row["training_status"] == "stopped":
                updates["status"] = "interrupted"
            if updates:
                connection.execute(
                    text(
                        """
                        UPDATE model_versions
                        SET
                            resume_path = COALESCE(:resume_path, resume_path),
                            status = COALESCE(:status, status)
                        WHERE id = :model_id
                        """
                    ),
                    {
                        "model_id": row["id"],
                        "resume_path": updates.get("resume_path"),
                        "status": updates.get("status"),
                    },
                )


def main() -> None:
    settings = get_settings()
    try:
        Base.metadata.create_all(bind=engine)
        _apply_lightweight_migrations(engine)
        _backfill_model_artifact_metadata(engine)
    except OperationalError as exc:
        print("Database connection failed.")
        print(f"Current DATABASE_URL: {_masked_database_url(settings.database_url)}")
        print("Check backend/.env and make sure the MySQL database and user exist.")
        print("See docs/mysql-setup.md for the exact setup commands.")
        raise SystemExit(1) from exc

    print("Database tables are ready.")


if __name__ == "__main__":
    main()
