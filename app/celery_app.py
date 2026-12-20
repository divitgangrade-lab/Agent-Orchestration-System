"""Celery application. Redis is the broker; PostgreSQL holds all durable run state."""

from __future__ import annotations

from celery import Celery

from app.config import get_settings
from app.logging import configure_logging

settings = get_settings()
configure_logging(settings.log_level)

celery_app = Celery(
    "agent_orchestrator",
    broker=settings.redis_url,
    include=["app.tasks"],
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_default_queue="agent_runs",
    task_default_max_retries=settings.celery_max_retries,
    broker_connection_retry_on_startup=True,
    timezone="UTC",
    enable_utc=True,
)
