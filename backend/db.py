from __future__ import annotations

import os

try:
    import psycopg
except ImportError:
    psycopg = None


NEWS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS news (
  id            BIGSERIAL PRIMARY KEY,
  ticker        TEXT NOT NULL,
  published_at  TIMESTAMPTZ,
  headline      TEXT,
  source        TEXT,
  url           TEXT NOT NULL,
  summary       TEXT,
  fetched_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (ticker, url)
);
"""

NEWS_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS news_ticker_published_idx
  ON news (ticker, published_at DESC);
"""


def database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def get_conn():
    """Return a psycopg connection, or None if DATABASE_URL is unset."""

    url = database_url()
    if not url or psycopg is None:
        return None
    return psycopg.connect(url)


def init_schema(conn=None) -> bool:
    """Create the news table if needed. No-op without DATABASE_URL.

    Returns True if schema was applied. Swallows connection errors so the
    API can still boot without Postgres.
    """

    close = False
    if conn is None:
        try:
            conn = get_conn()
        except Exception as exc:
            print(f"[db] init_schema skipped: {exc}", flush=True)
            return False
        close = True

    if conn is None:
        return False

    try:
        with conn.cursor() as cur:
            cur.execute(NEWS_TABLE_SQL)
            cur.execute(NEWS_INDEX_SQL)
        conn.commit()
        return True
    except Exception as exc:
        print(f"[db] init_schema failed: {exc}", flush=True)
        try:
            conn.rollback()
        except Exception:
            pass
        return False
    finally:
        if close and conn is not None:
            conn.close()


def list_news(ticker: str, days: int) -> list[dict]:
    """Return news rows for the dashboard, or [] if DB is unavailable."""

    try:
        conn = get_conn()
    except Exception as exc:
        print(f"[db] list_news skipped: {exc}", flush=True)
        return []

    if conn is None:
        return []

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT headline, source, url, summary, published_at
                FROM news
                WHERE ticker = %s
                  AND (
                    published_at IS NULL
                    OR published_at >= NOW() - (%s * INTERVAL '1 day')
                  )
                ORDER BY published_at DESC NULLS LAST
                """,
                (ticker.upper(), int(days)),
            )
            rows = []
            for headline, source, url, summary, published_at in cur.fetchall():
                datetime_str = None
                if published_at is not None:
                    datetime_str = published_at.strftime("%Y-%m-%d")
                rows.append({
                    "datetime": datetime_str,
                    "headline": headline,
                    "source": source,
                    "url": url,
                    "summary": summary,
                })
            return rows
    except Exception as exc:
        print(f"[db] list_news failed: {exc}", flush=True)
        return []
    finally:
        conn.close()

