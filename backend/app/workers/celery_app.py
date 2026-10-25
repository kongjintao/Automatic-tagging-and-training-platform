from __future__ import annotations

from celery import Celery

from app.core.config import get_settings


settings = get_settings()
celery_app = Celery(
    "vision_train",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)
celery_app.conf.task_routes = {"app.workers.training_tasks.*": {"queue": "training"}}
celery_app.conf.broker_connection_timeout = 3
celery_app.conf.broker_connection_retry_on_startup = True
celery_app.conf.broker_transport_options = {
    "socket_connect_timeout": 3,
    "socket_timeout": 3,
    "retry_on_timeout": False,
}
celery_app.conf.result_backend_transport_options = {
    "socket_connect_timeout": 3,
    "socket_timeout": 3,
    "retry_on_timeout": False,
}
