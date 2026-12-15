from __future__ import annotations

import sys
import unittest
from pathlib import Path
from urllib.error import URLError
from unittest.mock import Mock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard_backend


class DashboardMongoTests(unittest.TestCase):
    def setUp(self):
        self.client = dashboard_backend.app.test_client()

    def test_market_endpoint_reports_mongodb_as_its_source(self):
        market_data = pd.DataFrame(
            {
                "date": [pd.Timestamp("2025-01-02")],
                "adj_close": [10.5],
            }
        )
        news = [{"headline": "Example market headline"}]

        with patch.object(
            dashboard_backend,
            "download_market_data",
            return_value=market_data,
        ), patch.object(
            dashboard_backend,
            "add_dashboard_indicators",
            return_value=market_data,
        ), patch.object(dashboard_backend, "fetch_news", return_value=news):
            response = self.client.get("/api/market/AAPL")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["source"], "mongodb")
        self.assertEqual(response.get_json()["news"], news)

    def test_market_endpoint_reports_database_failures(self):
        with patch.object(
            dashboard_backend,
            "download_market_data",
            side_effect=RuntimeError("No market data found in MongoDB."),
        ):
            response = self.client.get("/api/market/AAPL")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["source"], "mongodb")
        self.assertIn("MongoDB", response.get_json()["error"])

    def test_news_endpoint_reports_mongodb_as_its_source(self):
        news = [{"headline": "Example market headline"}]
        with patch.object(dashboard_backend, "fetch_news", return_value=news):
            response = self.client.get("/api/news/AAPL")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["source"], "mongodb")
        self.assertEqual(response.get_json()["news"], news)

    def test_ingestion_status_reads_the_latest_mongodb_run(self):
        database = Mock()
        database.ingestion_runs.find_one.return_value = {"status": "completed"}
        with patch.object(
            dashboard_backend,
            "get_mongo_database",
            return_value=database,
        ):
            response = self.client.get("/api/ingestion/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["source"], "mongodb")
        self.assertEqual(
            response.get_json()["latest_run"]["status"],
            "completed",
        )

    def test_predict_forwards_requests_to_the_configured_inference_service(self):
        payload = {"ticker": "AAPL"}
        upstream = Mock()
        upstream.__enter__ = Mock(return_value=upstream)
        upstream.__exit__ = Mock(return_value=False)
        upstream.read.return_value = b'{"rows":[],"saved_to":"outputs/predictions.csv"}'
        upstream.status = 200
        upstream.headers = {"Content-Type": "application/json"}

        with patch.object(
            dashboard_backend,
            "INFERENCE_SERVICE_URL",
            "http://inference:5001",
        ), patch.object(
            dashboard_backend.url_request,
            "urlopen",
            return_value=upstream,
        ) as urlopen:
            response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["rows"], [])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://inference:5001/predict")
        self.assertEqual(request.data, b'{"ticker": "AAPL"}')

    def test_predict_reports_an_unavailable_inference_service(self):
        with patch.object(
            dashboard_backend,
            "INFERENCE_SERVICE_URL",
            "http://inference:5001",
        ), patch.object(
            dashboard_backend.url_request,
            "urlopen",
            side_effect=URLError("connection refused"),
        ):
            response = self.client.post("/api/predict", json={"ticker": "AAPL"})

        self.assertEqual(response.status_code, 503)
        self.assertIn("unavailable", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
