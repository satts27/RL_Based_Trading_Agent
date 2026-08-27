from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

try:
    import finnhub
except ImportError:
    finnhub = None

from env_config import load_backend_env
from db import database_url, get_conn, init_schema

TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
]

INSERT_SQL = """
INSERT INTO news (ticker, published_at, headline, source, url, summary)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (ticker, url) DO NOTHING
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fetch Finnhub company news into Postgres."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=10,
        help="Lookback window in days (default: 10).",
    )
    return parser.parse_args()


def article_row(ticker, article):
    url = (article.get("url") or "").strip()
    if not url:
        return None

    published_at = None
    if article.get("datetime") is not None:
        published_at = pd.to_datetime(
            article.get("datetime"),
            unit="s",
            utc=True,
        ).to_pydatetime()

    return (
        ticker,
        published_at,
        article.get("headline"),
        article.get("source"),
        url,
        article.get("summary"),
    )


def fetch_ticker_articles(client, ticker, days):
    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.Timedelta(days=int(days))
    return client.company_news(
        ticker,
        _from=start_date.strftime("%Y-%m-%d"),
        to=end_date.strftime("%Y-%m-%d"),
    )


def main():
    load_backend_env(Path(__file__).resolve().parent)
    args = parse_args()

    if not database_url():
        print("DATABASE_URL is not set", flush=True)
        sys.exit(1)

    try:
        conn = get_conn()
    except Exception as exc:
        print(f"Could not connect to Postgres: {exc}", flush=True)
        sys.exit(1)

    if conn is None:
        print("Could not connect to Postgres", flush=True)
        sys.exit(1)

    if not init_schema(conn):
        print("Failed to initialize news schema", flush=True)
        conn.close()
        sys.exit(1)

    api_key = os.getenv("FINNHUB_API_KEY", "").strip()
    if finnhub is None or not api_key:
        print(
            "FINNHUB_API_KEY missing or finnhub is not installed; nothing to fetch",
            flush=True,
        )
        conn.close()
        sys.exit(0)

    client = finnhub.Client(api_key=api_key)
    inserted_total = 0
    seen_total = 0

    for ticker in TICKERS:
        try:
            articles = fetch_ticker_articles(client, ticker, args.days) or []
        except Exception as exc:
            print(f"[{ticker}] Finnhub error: {exc}", flush=True)
            continue

        rows = []
        for article in articles:
            row = article_row(ticker, article)
            if row is not None:
                rows.append(row)

        seen_total += len(rows)
        inserted = 0
        try:
            with conn.cursor() as cur:
                for row in rows:
                    cur.execute(INSERT_SQL, row)
                    inserted += cur.rowcount or 0
            conn.commit()
        except Exception as exc:
            conn.rollback()
            print(f"[{ticker}] insert error: {exc}", flush=True)
            continue

        inserted_total += inserted
        print(
            f"[{ticker}] fetched={len(articles)} stored={len(rows)} inserted={inserted}",
            flush=True,
        )

    conn.close()
    print(
        f"done lookback_days={args.days} candidates={seen_total} inserted={inserted_total}",
        flush=True,
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
