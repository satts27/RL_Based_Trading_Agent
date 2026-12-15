from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from time import perf_counter

from flask import Flask, Response, g, request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

HTTP_REQUESTS = Counter(
    "rl_trading_http_requests_total",
    "HTTP requests served by the RL trading application.",
    ("service", "method", "endpoint", "status"),
)
HTTP_REQUEST_DURATION = Histogram(
    "rl_trading_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ("service", "method", "endpoint"),
    buckets=(
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1,
        2.5,
        5,
        10,
        30,
        60,
        120,
        300,
        600,
        900,
    ),
)
HTTP_REQUESTS_IN_PROGRESS = Gauge(
    "rl_trading_http_requests_in_progress",
    "HTTP requests currently being served.",
    ("service",),
)
MONGODB_OPERATIONS = Counter(
    "rl_trading_mongodb_operations_total",
    "MongoDB operations performed by the application.",
    ("operation", "outcome"),
)
MONGODB_OPERATION_DURATION = Histogram(
    "rl_trading_mongodb_operation_duration_seconds",
    "MongoDB operation duration in seconds.",
    ("operation",),
)
MONGODB_UP = Gauge(
    "rl_trading_mongodb_up",
    "Whether the most recently observed MongoDB operation succeeded.",
)
INGESTION_LAST_RUN_TIMESTAMP = Gauge(
    "rl_trading_ingestion_last_run_timestamp_seconds",
    "Unix timestamp when the latest ingestion run started.",
)
INGESTION_LAST_SUCCESS_TIMESTAMP = Gauge(
    "rl_trading_ingestion_last_success_timestamp_seconds",
    "Unix timestamp when the latest successful ingestion run finished.",
)
INGESTION_LAST_RUN_STATUS = Gauge(
    "rl_trading_ingestion_last_run_status",
    "Status of the latest ingestion run, represented by one active status label.",
    ("status",),
)
INGESTION_LAST_RUN_MARKET_ROWS = Gauge(
    "rl_trading_ingestion_last_run_market_rows",
    "Market rows written by the latest ingestion run.",
)
INGESTION_LAST_RUN_NEWS_ARTICLES = Gauge(
    "rl_trading_ingestion_last_run_news_articles",
    "News articles written by the latest ingestion run.",
)
MODEL_CACHE_EVENTS = Counter(
    "rl_trading_model_cache_events_total",
    "Model and transformer cache hits, misses, and load failures.",
    ("cache", "event"),
)
MODEL_CACHE_ENTRIES = Gauge(
    "rl_trading_model_cache_entries",
    "Number of loaded model or transformer objects in process memory.",
    ("cache",),
)
MODEL_LOAD_DURATION = Histogram(
    "rl_trading_model_load_duration_seconds",
    "Time spent loading models and transformers.",
    ("cache",),
)

MONGODB_UP.set(0)
for _status in ("running", "completed", "failed", "unknown"):
    INGESTION_LAST_RUN_STATUS.labels(status=_status).set(0)

_HTTP_METHODS = {
    "DELETE",
    "GET",
    "HEAD",
    "OPTIONS",
    "PATCH",
    "POST",
    "PUT",
}


@contextmanager
def observe_mongodb_operation(
    operation: str,
) -> Generator[None, None, None]:
    started_at = perf_counter()
    try:
        yield
    except Exception:
        MONGODB_OPERATIONS.labels(operation=operation, outcome="error").inc()
        MONGODB_UP.set(0)
        raise
    else:
        MONGODB_OPERATIONS.labels(operation=operation, outcome="success").inc()
        MONGODB_UP.set(1)
    finally:
        MONGODB_OPERATION_DURATION.labels(operation=operation).observe(
            perf_counter() - started_at
        )


def set_ingestion_metrics(
    latest_run: dict | None,
    latest_successful_run: dict | None,
) -> None:
    def timestamp(value: datetime | None) -> float:
        if value is None:
            return 0
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()

    if latest_run is None:
        INGESTION_LAST_RUN_TIMESTAMP.set(0)
        INGESTION_LAST_RUN_MARKET_ROWS.set(0)
        INGESTION_LAST_RUN_NEWS_ARTICLES.set(0)
        active_status = "unknown"
    else:
        INGESTION_LAST_RUN_TIMESTAMP.set(timestamp(latest_run.get("started_at")))
        INGESTION_LAST_RUN_MARKET_ROWS.set(latest_run.get("market_rows", 0))
        INGESTION_LAST_RUN_NEWS_ARTICLES.set(latest_run.get("news_articles", 0))
        active_status = latest_run.get("status", "unknown")
        if active_status not in {"running", "completed", "failed"}:
            active_status = "unknown"

    finished_at = (
        latest_successful_run.get("finished_at")
        if latest_successful_run is not None
        else None
    )
    INGESTION_LAST_SUCCESS_TIMESTAMP.set(timestamp(finished_at))
    for status in ("running", "completed", "failed", "unknown"):
        INGESTION_LAST_RUN_STATUS.labels(status=status).set(
            int(status == active_status)
        )


def install_metrics(
    app: Flask,
    service: str,
    before_scrape: Callable[[], None] | None = None,
) -> None:
    @app.before_request
    def start_request_metrics() -> None:
        if request.path == "/metrics":
            return
        g.prometheus_started_at = perf_counter()
        HTTP_REQUESTS_IN_PROGRESS.labels(service=service).inc()

    @app.after_request
    def finish_request_metrics(response: Response) -> Response:
        started_at = getattr(g, "prometheus_started_at", None)
        if started_at is None:
            return response

        endpoint = request.url_rule.rule if request.url_rule else "unmatched"
        labels = {
            "service": service,
            "method": (
                request.method
                if request.method in _HTTP_METHODS
                else "OTHER"
            ),
            "endpoint": endpoint,
        }
        HTTP_REQUESTS.labels(
            **labels,
            status=str(response.status_code),
        ).inc()
        HTTP_REQUEST_DURATION.labels(**labels).observe(
            perf_counter() - started_at
        )
        HTTP_REQUESTS_IN_PROGRESS.labels(service=service).dec()
        return response

    @app.get("/metrics")
    def prometheus_scrape() -> Response:
        if before_scrape is not None:
            before_scrape()
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)
