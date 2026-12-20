"""Celery task that drives a durable run until completion or the next handoff."""

from __future__ import annotations

import logging

import psycopg
from psycopg_pool import PoolTimeout

from app.celery_app import celery_app, settings
from app.errors import TransientRunError
from app.logging import log_event
from app.runtime import get_runtime

logger = logging.getLogger("app.tasks")


@celery_app.task(
    bind=True,
    name="app.tasks.execute_run",
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=settings.celery_max_retries,
)
def execute_run_task(self, run_id: str, resume_text: str | None = None) -> None:
    try:
        runtime = get_runtime()
        runtime.engine.run_until_pause(run_id, resume_text)
    except (TransientRunError, psycopg.OperationalError, PoolTimeout) as exc:
        retries = self.request.retries
        if retries >= settings.celery_max_retries:
            log_event(
                logger,
                "celery_retries_exhausted",
                level=logging.ERROR,
                run_id=run_id,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        countdown = settings.celery_retry_backoff_seconds * (2**retries)
        log_event(
            logger,
            "celery_task_retry_scheduled",
            level=logging.WARNING,
            run_id=run_id,
            attempt=retries + 1,
            error=f"{type(exc).__name__}: {exc}",
            duration_ms=round(countdown * 1000, 2),
        )
        raise self.retry(exc=exc, countdown=countdown)
