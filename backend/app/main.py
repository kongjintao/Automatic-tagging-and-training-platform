from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    agent,
    annotations,
    auth,
    dataset_imports,
    dataset_versions,
    datasets,
    health,
    inference,
    labels,
    models,
    projects,
    system,
    training,
    users,
)
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    settings.validate_runtime_security()
    app = FastAPI(title=settings.app_name)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, prefix="/api")
    app.include_router(auth.router, prefix="/api")
    app.include_router(users.router, prefix="/api")
    app.include_router(projects.router, prefix="/api")
    app.include_router(datasets.router, prefix="/api")
    app.include_router(dataset_imports.router, prefix="/api")
    app.include_router(dataset_versions.router, prefix="/api")
    app.include_router(labels.router, prefix="/api")
    app.include_router(annotations.router, prefix="/api")
    app.include_router(training.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    app.include_router(inference.router, prefix="/api")
    app.include_router(agent.router, prefix="/api")
    app.include_router(system.router, prefix="/api")
    return app


app = create_app()
