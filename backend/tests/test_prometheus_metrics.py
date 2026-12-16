from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prometheus_client import REGISTRY

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard_backend
import inference_service
from prometheus_metrics import set_ingestion_metrics


class PrometheusMetricsTests(unittest.TestCase):
    def setUp(self):
        self.client = dashboard_backend.app.test_client()

    def test_metrics_endpoint_exports_route_templates_and_skips_scrape_itself(self):
        labels = {
            "service": "api",
            "method": "GET",
            "endpoint": "/api/health",
            "status": "200",
        }
        before = REGISTRY.get_sample_value(
            "rl_trading_http_requests_total",
            labels,
        ) or 0

        with patch.object(
            dashboard_backend,
            "_ingestion_metrics_last_refresh",
            1e12,
        ):
            self.client.get("/api/health")
            response = self.client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            REGISTRY.get_sample_value("rl_trading_http_requests_total", labels),
            before + 1,
        )
        self.assertNotIn('endpoint="/metrics"', response.get_data(as_text=True))

    def test_metrics_scrape_stays_available_when_mongodb_is_unavailable(self):
        with patch.object(
            dashboard_backend,
            "_ingestion_metrics_last_refresh",
            0,
        ), patch.object(
            dashboard_backend,
            "get_mongo_database",
            side_effect=RuntimeError("MongoDB is not configured"),
        ):
            response = self.client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertIn("rl_trading_mongodb_up", response.get_data(as_text=True))

    def test_inference_service_exports_separate_http_metrics(self):
        labels = {
            "service": "inference",
            "method": "GET",
            "endpoint": "/health",
            "status": "200",
        }
        before = REGISTRY.get_sample_value(
            "rl_trading_http_requests_total",
            labels,
        ) or 0
        client = inference_service.app.test_client()

        client.get("/health")
        response = client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            REGISTRY.get_sample_value("rl_trading_http_requests_total", labels),
            before + 1,
        )

    def test_ingestion_metrics_report_latest_run_and_successful_run(self):
        started_at = datetime(2026, 12, 14)
        finished_at = datetime(2026, 12, 14, 1)

        set_ingestion_metrics(
            {
                "started_at": started_at,
                "status": "completed",
                "market_rows": 25,
                "news_articles": 6,
            },
            {"finished_at": finished_at},
        )

        self.assertEqual(
            REGISTRY.get_sample_value(
                "rl_trading_ingestion_last_run_market_rows"
            ),
            25,
        )
        self.assertEqual(
            REGISTRY.get_sample_value(
                "rl_trading_ingestion_last_run_news_articles"
            ),
            6,
        )
        self.assertEqual(
            REGISTRY.get_sample_value(
                "rl_trading_ingestion_last_run_status",
                {"status": "completed"},
            ),
            1,
        )
        self.assertEqual(
            REGISTRY.get_sample_value(
                "rl_trading_ingestion_last_success_timestamp_seconds"
            ),
            finished_at.replace(tzinfo=timezone.utc).timestamp(),
        )

    def test_model_cache_records_misses_then_hits(self):
        class ModelLoader:
            def load(self, model_path):
                return model_path

        predictor = SimpleNamespace(MODEL_LOADERS={"A2C": ModelLoader()})
        cache_before = REGISTRY.get_sample_value(
            "rl_trading_model_cache_events_total",
            {"cache": "policy", "event": "miss"},
        ) or 0
        hit_before = REGISTRY.get_sample_value(
            "rl_trading_model_cache_events_total",
            {"cache": "policy", "event": "hit"},
        ) or 0

        with patch.object(dashboard_backend, "_model_cache", {}):
            first = dashboard_backend.load_cached_model(
                predictor,
                Path("model.zip"),
                "A2C",
            )
            second = dashboard_backend.load_cached_model(
                predictor,
                Path("model.zip"),
                "A2C",
            )

        self.assertIs(first, second)
        self.assertEqual(
            REGISTRY.get_sample_value(
                "rl_trading_model_cache_events_total",
                {"cache": "policy", "event": "miss"},
            ),
            cache_before + 1,
        )
        self.assertEqual(
            REGISTRY.get_sample_value(
                "rl_trading_model_cache_events_total",
                {"cache": "policy", "event": "hit"},
            ),
            hit_before + 1,
        )


if __name__ == "__main__":
    unittest.main()
