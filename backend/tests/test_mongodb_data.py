from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mongodb_data


class FakeCollection:
    def __init__(self, documents):
        self.documents = documents
        self.query = None

    def find(self, query):
        self.query = query
        return iter(self.documents)


class FakeDatabase:
    def __init__(self, market_documents=(), news_documents=()):
        self.market_data = FakeCollection(list(market_documents))
        self.news = FakeCollection(list(news_documents))


class MongoDataTests(unittest.TestCase):
    def test_market_rows_map_to_training_schema_and_bound_dates(self):
        database = FakeDatabase(
            market_documents=[
                {
                    "ticker": "AAPL",
                    "trading_date": datetime(2025, 1, 2, tzinfo=timezone.utc),
                    "open": 10.0,
                    "high": 12.0,
                    "low": 9.0,
                    "close": 11.0,
                    "adj_close": 10.5,
                    "volume": 100,
                    "indicators": {
                        "macd": 0.1,
                        "rsi": 55.0,
                        "cci": 20.0,
                        "adx": 30.0,
                    },
                }
            ]
        )

        with patch.object(mongodb_data, "get_mongo_database", return_value=database):
            frame = mongodb_data.load_market_data(
                ["aapl"], "2025-01-01", "2025-01-02"
            )

        self.assertEqual(frame.loc[0, "tic"], "AAPL")
        self.assertEqual(frame.loc[0, "adjcp"], 10.5)
        self.assertEqual(frame.loc[0, "macd"], 0.1)
        self.assertEqual(frame.loc[0, "datadate"], pd.Timestamp("2025-01-02"))
        self.assertEqual(
            database.market_data.query["trading_date"]["$lt"],
            datetime(2025, 1, 3, tzinfo=timezone.utc),
        )

    def test_missing_requested_ticker_is_reported(self):
        database = FakeDatabase(
            market_documents=[
                {
                    "ticker": "AAPL",
                    "trading_date": datetime(2025, 1, 2, tzinfo=timezone.utc),
                }
            ]
        )

        with patch.object(mongodb_data, "get_mongo_database", return_value=database):
            with self.assertRaisesRegex(RuntimeError, "MSFT"):
                mongodb_data.load_market_data(["AAPL", "MSFT"])

    def test_news_rows_map_to_daily_records_and_empty_news_is_valid(self):
        database = FakeDatabase(
            news_documents=[
                {
                    "ticker": "AAPL",
                    "published_at": datetime(2025, 1, 2, 15, tzinfo=timezone.utc),
                    "headline": "Example market headline",
                    "summary": "Example summary",
                    "source": "Example source",
                    "url": "https://example.test/article",
                }
            ]
        )

        with patch.object(mongodb_data, "get_mongo_database", return_value=database):
            news = mongodb_data.load_news_data("aapl", "2025-01-02", "2025-01-02")

        self.assertEqual(news.loc[0, "tic"], "AAPL")
        self.assertEqual(news.loc[0, "datadate"], pd.Timestamp("2025-01-02"))
        self.assertEqual(news.loc[0, "headline"], "Example market headline")

        empty_database = FakeDatabase()
        with patch.object(
            mongodb_data, "get_mongo_database", return_value=empty_database
        ):
            empty_news = mongodb_data.load_news_data("AAPL")

        self.assertTrue(empty_news.empty)
        self.assertEqual(list(empty_news.columns), mongodb_data.NEWS_COLUMNS)


if __name__ == "__main__":
    unittest.main()
