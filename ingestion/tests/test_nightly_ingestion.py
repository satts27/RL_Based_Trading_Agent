from __future__ import annotations

import os
import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ingestion import collect_market_data, email_notification


class NightlyIngestionTests(unittest.TestCase):
    def test_finite_value_preserves_finite_number(self):
        self.assertEqual(collect_market_data.finite_value(3.5), 3.5)

    def test_finite_value_rejects_missing_and_infinite_values(self):
        for value in (None, np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                self.assertIsNone(collect_market_data.finite_value(value))

    def test_market_document_maps_fields_and_uses_utc_date(self):
        collected_at = datetime(2025, 1, 3, tzinfo=timezone.utc)
        frame = pd.DataFrame(
            [
                {
                    "trading_date": date(2025, 1, 2),
                    "open": 10.0,
                    "high": 12.0,
                    "low": 9.0,
                    "close": 11.0,
                    "adj_close": 10.5,
                    "volume": 100,
                    "macd": 0.25,
                    "rsi": np.nan,
                    "cci": 20.0,
                    "adx": 30.0,
                }
            ]
        )

        document = collect_market_data.market_documents(
            "AAPL", frame, collected_at
        )[0]

        self.assertEqual(document["ticker"], "AAPL")
        self.assertEqual(document["adj_close"], 10.5)
        self.assertEqual(document["trading_date"].tzinfo, timezone.utc)
        self.assertIsNone(document["indicators"]["rsi"])
        self.assertEqual(document["collected_at"], collected_at)

    def test_news_documents_skip_missing_dates_and_blank_headlines(self):
        client = Mock()
        client.company_news.return_value = [
            {"headline": "   ", "datetime": 1},
            {"headline": "Missing timestamp"},
            {"headline": "Valid headline", "datetime": 1},
        ]

        documents = collect_market_data.news_documents(
            "AAPL",
            client,
            datetime(1970, 1, 1, tzinfo=timezone.utc),
            datetime(1970, 1, 2, tzinfo=timezone.utc),
            datetime(1970, 1, 2, tzinfo=timezone.utc),
        )

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["headline"], "Valid headline")

    def test_news_documents_generate_repeatable_article_ids(self):
        client = Mock()
        client.company_news.return_value = [
            {"headline": "Market headline", "datetime": 1}
        ]
        args = (
            "AAPL",
            client,
            datetime(1970, 1, 1, tzinfo=timezone.utc),
            datetime(1970, 1, 2, tzinfo=timezone.utc),
            datetime(1970, 1, 2, tzinfo=timezone.utc),
        )

        first_id = collect_market_data.news_documents(*args)[0]["article_id"]
        second_id = collect_market_data.news_documents(*args)[0]["article_id"]

        self.assertEqual(first_id, second_id)
        self.assertEqual(len(first_id), 64)

    def test_news_documents_keep_provider_article_id(self):
        client = Mock()
        client.company_news.return_value = [
            {
                "id": 123,
                "headline": "Market headline",
                "datetime": 1,
            }
        ]

        document = collect_market_data.news_documents(
            "AAPL",
            client,
            datetime(1970, 1, 1, tzinfo=timezone.utc),
            datetime(1970, 1, 2, tzinfo=timezone.utc),
            datetime(1970, 1, 2, tzinfo=timezone.utc),
        )[0]

        self.assertEqual(document["article_id"], "123")

    def test_upsert_skips_empty_document_lists(self):
        collection = Mock()

        count = collect_market_data.upsert_documents(collection, [], ["ticker"])

        self.assertEqual(count, 0)
        collection.bulk_write.assert_not_called()

    def test_upsert_returns_inserted_and_modified_count(self):
        collection = Mock()
        collection.bulk_write.return_value.upserted_count = 2
        collection.bulk_write.return_value.modified_count = 1
        documents = [
            {"ticker": "AAPL", "trading_date": "2025-01-02"},
            {"ticker": "MSFT", "trading_date": "2025-01-02"},
        ]

        count = collect_market_data.upsert_documents(
            collection, documents, ["ticker", "trading_date"]
        )

        self.assertEqual(count, 3)
        collection.bulk_write.assert_called_once()
        self.assertEqual(len(collection.bulk_write.call_args.args[0]), 2)

    def test_ensure_indexes_creates_unique_and_date_indexes(self):
        database = Mock()

        collect_market_data.ensure_indexes(database)

        database.market_data.create_index.assert_called_once_with(
            [("ticker", 1), ("trading_date", 1)],
            unique=True,
        )
        self.assertEqual(database.news.create_index.call_count, 2)
        database.ingestion_runs.create_index.assert_called_once_with("started_at")

    def test_notification_emails_run_and_test_status(self):
        values = {
            "SMTP_HOST": "smtp.example.test",
            "SMTP_PORT": "587",
            "SMTP_USERNAME": "sender@example.test",
            "SMTP_PASSWORD": "test-password",
            "SMTP_FROM": "sender@example.test",
            "SMTP_TO": "recipient@example.test",
            "JOB_STATUS": "success",
            "TEST_OUTCOME": "ingestion=success; backend=success",
            "PUBLISH_OUTCOME": "api=success; frontend=success; inference=success",
            "GITHUB_WORKFLOW": "Push tests and email update",
            "GITHUB_REPOSITORY": "example/trading-agent",
            "GITHUB_RUN_ID": "42",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REF_NAME": "main",
            "GITHUB_SHA": "abcdef",
        }

        with patch.dict(os.environ, values, clear=True), patch(
            "ingestion.email_notification.smtplib.SMTP"
        ) as smtp:
            email_notification.main()

        server = smtp.return_value.__enter__.return_value
        server.starttls.assert_called_once()
        server.login.assert_called_once_with(
            "sender@example.test",
            "test-password",
        )
        message = server.send_message.call_args.args[0]
        self.assertEqual(
            message["Subject"],
            "Push tests and email update: success",
        )
        self.assertIn(
            "Docker image publish: api=success; frontend=success; inference=success",
            message.get_content(),
        )
        self.assertIn(
            "Tests: ingestion=success; backend=success",
            message.get_content(),
        )


if __name__ == "__main__":
    unittest.main()
