from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import certifi
from dotenv import load_dotenv
from pymongo import MongoClient

if __package__:
    from .prometheus_metrics import observe_mongodb_operation
else:
    from prometheus_metrics import observe_mongodb_operation

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPOSITORY_ROOT / ".env")

DEFAULT_DATABASE = "mlops_repe"
MARKET_COLUMNS = [
    "datadate",
    "tic",
    "open",
    "high",
    "low",
    "close",
    "adjcp",
    "volume",
    "macd",
    "rsi",
    "cci",
    "adx",
]
NEWS_COLUMNS = ["datadate", "tic", "headline", "summary", "source", "url"]


@lru_cache(maxsize=1)
def get_mongo_database():
    mongo_uri = os.getenv("MONGODB_URI")
    if not mongo_uri:
        raise RuntimeError(
            "MONGODB_URI is not configured in the repository .env or environment."
        )

    client = MongoClient(
        mongo_uri,
        serverSelectionTimeoutMS=10000,
        tlsCAFile=certifi.where(),
    )
    with observe_mongodb_operation("connect"):
        client.admin.command("ping")
    database_name = os.getenv("MONGODB_DATABASE", DEFAULT_DATABASE)
    return client[database_name]


def _utc_day_start(value: Any) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.normalize().to_pydatetime()


def _date_query(field: str, start_date: Any | None, end_date: Any | None) -> dict:
    bounds = {}
    if start_date is not None:
        bounds["$gte"] = _utc_day_start(start_date)
    if end_date is not None:
        bounds["$lt"] = (
            pd.Timestamp(_utc_day_start(end_date)) + pd.Timedelta(days=1)
        ).to_pydatetime()
    return {field: bounds} if bounds else {}


def _naive_normalized_dates(values: pd.Series) -> pd.Series:
    return (
        pd.to_datetime(values, utc=True)
        .dt.tz_localize(None)
        .dt.normalize()
    )


def load_market_data(
    tickers: list[str],
    start_date: Any | None = None,
    end_date: Any | None = None,
) -> pd.DataFrame:
    normalized_tickers = [ticker.strip().upper() for ticker in tickers]
    query = {"ticker": {"$in": normalized_tickers}}
    query.update(_date_query("trading_date", start_date, end_date))

    with observe_mongodb_operation("market_data_query"):
        documents = list(get_mongo_database().market_data.find(query))
    if not documents:
        raise RuntimeError(
            f"No market data found in MongoDB for: {', '.join(normalized_tickers)}."
        )

    rows = []
    for document in documents:
        indicators = document.get("indicators") or {}
        rows.append(
            {
                "datadate": document.get("trading_date"),
                "tic": document.get("ticker"),
                "open": document.get("open"),
                "high": document.get("high"),
                "low": document.get("low"),
                "close": document.get("close"),
                "adjcp": document.get("adj_close"),
                "volume": document.get("volume"),
                "macd": indicators.get("macd"),
                "rsi": indicators.get("rsi"),
                "cci": indicators.get("cci"),
                "adx": indicators.get("adx"),
            }
        )

    frame = pd.DataFrame(rows, columns=MARKET_COLUMNS)
    frame["datadate"] = _naive_normalized_dates(frame["datadate"])
    frame["tic"] = frame["tic"].str.upper()
    frame = frame.sort_values(["datadate", "tic"]).reset_index(drop=True)

    missing_tickers = sorted(set(normalized_tickers) - set(frame["tic"]))
    if missing_tickers:
        raise RuntimeError(
            "No market data found in MongoDB for ticker(s): "
            f"{', '.join(missing_tickers)}."
        )

    return frame


def load_news_data(
    ticker: str,
    start_date: Any | None = None,
    end_date: Any | None = None,
) -> pd.DataFrame:
    query = {"ticker": ticker.strip().upper()}
    query.update(_date_query("published_at", start_date, end_date))

    with observe_mongodb_operation("news_query"):
        documents = list(get_mongo_database().news.find(query))
    if not documents:
        return pd.DataFrame(columns=NEWS_COLUMNS)

    rows = [
        {
            "datadate": document.get("published_at"),
            "tic": document.get("ticker"),
            "headline": document.get("headline", ""),
            "summary": document.get("summary", ""),
            "source": document.get("source", ""),
            "url": document.get("url", ""),
        }
        for document in documents
    ]
    frame = pd.DataFrame(rows, columns=NEWS_COLUMNS)
    frame["datadate"] = _naive_normalized_dates(frame["datadate"])
    frame["tic"] = frame["tic"].str.upper()
    return frame.sort_values(["datadate", "tic"]).reset_index(drop=True)
