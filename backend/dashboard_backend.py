from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter
from urllib import error as url_error
from urllib import request as url_request

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

try:
    from flask_cors import CORS
except ImportError:
    CORS = None

from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, CCIIndicator, MACD
from pymongo.errors import PyMongoError

if __package__:
    from .mongodb_data import get_mongo_database, load_market_data, load_news_data
    from .prometheus_metrics import (
        MODEL_CACHE_ENTRIES,
        MODEL_CACHE_EVENTS,
        MODEL_LOAD_DURATION,
        install_metrics,
        observe_mongodb_operation,
        set_ingestion_metrics,
    )
else:
    from mongodb_data import get_mongo_database, load_market_data, load_news_data
    from prometheus_metrics import (
        MODEL_CACHE_ENTRIES,
        MODEL_CACHE_EVENTS,
        MODEL_LOAD_DURATION,
        install_metrics,
        observe_mongodb_operation,
        set_ingestion_metrics,
    )


# =========================================================
# CONFIG
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "multimodal" / "window_180" / "A2C.zip"
DEFAULT_TRANSFORMER_PATH = OUTPUT_DIR / "multimodal_transformer_latest.pt"

TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
]

SUMMARY_FILES = {
    "baseline": OUTPUT_DIR / "ensemble_summary.csv",
    "bert": OUTPUT_DIR / "bert_ensemble_summary.csv",
    "multimodal": OUTPUT_DIR / "multimodal_ensemble_summary.csv",
}

BENCHMARK_RESULTS_PATH = OUTPUT_DIR / "benchmark_comparison_results.csv"
CURVES_PATH = OUTPUT_DIR / "benchmark_equity_drawdown_curves.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "multimodal_daily_predictions.csv"
INFERENCE_SERVICE_URL = os.getenv("INFERENCE_SERVICE_URL")

app = Flask(__name__)

if CORS is not None:
    CORS(app)


@app.after_request
def add_cors_headers(response):

    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = (
        "Content-Type, Authorization"
    )
    response.headers["Access-Control-Allow-Methods"] = (
        "GET, POST, OPTIONS"
    )

    return response


_prediction_module = None
_model_cache = {}
_transformer_cache = {}
_ingestion_metrics_lock = Lock()
_ingestion_metrics_last_refresh = 0.0


def refresh_ingestion_metrics():

    global _ingestion_metrics_last_refresh

    now = monotonic()
    if now - _ingestion_metrics_last_refresh < 60:
        return
    if not _ingestion_metrics_lock.acquire(blocking=False):
        return

    try:
        now = monotonic()
        if now - _ingestion_metrics_last_refresh < 60:
            return

        database = get_mongo_database()
        with observe_mongodb_operation("ingestion_status_query"):
            latest_run = database.ingestion_runs.find_one(
                {}, {"_id": 0}, sort=[("started_at", -1)]
            )
        with observe_mongodb_operation("ingestion_success_query"):
            latest_successful_run = database.ingestion_runs.find_one(
                {"status": "completed"},
                {"_id": 0},
                sort=[("finished_at", -1)],
            )
        set_ingestion_metrics(latest_run, latest_successful_run)
    except (PyMongoError, RuntimeError):
        app.logger.exception("Prometheus ingestion metrics refresh failed.")
    finally:
        _ingestion_metrics_last_refresh = monotonic()
        _ingestion_metrics_lock.release()


# =========================================================
# JSON HELPERS
# =========================================================

def clean_value(value):

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")

    if pd.isna(value):
        return None

    return value


def frame_to_records(df):

    return [
        {
            column: clean_value(value)
            for column, value in row.items()
        }
        for row in df.to_dict(orient="records")
    ]


def get_payload():

    if request.is_json:
        return request.get_json(silent=True) or {}

    payload = request.form.to_dict()
    payload.update(request.args.to_dict())

    return payload


def parse_tickers(value):

    if value is None or str(value).strip().upper() == "ALL":
        return TICKERS

    tickers = [
        ticker.strip().upper()
        for ticker in str(value).split(",")
        if ticker.strip()
    ]

    return tickers or TICKERS


def read_csv(path):

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


# =========================================================
# MARKET DATA
# =========================================================

def download_market_data(ticker, lookback_days):

    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.Timedelta(days=int(lookback_days))
    warmup_start = start_date - pd.Timedelta(days=60)
    df = load_market_data([ticker], warmup_start, end_date)
    return df.rename(
        columns={"datadate": "date", "adjcp": "adj_close"}
    )


def add_dashboard_indicators(df):

    df = df.copy()

    df["macd"] = MACD(
        close=df["adj_close"]
    ).macd()

    df["rsi"] = RSIIndicator(
        close=df["adj_close"]
    ).rsi()

    df["cci"] = CCIIndicator(
        high=df["high"],
        low=df["low"],
        close=df["adj_close"]
    ).cci()

    df["adx"] = ADXIndicator(
        high=df["high"],
        low=df["low"],
        close=df["adj_close"]
    ).adx()

    df["daily_return"] = df["adj_close"].pct_change()
    df["volatility_15d"] = (
        df["daily_return"].rolling(15).std() *
        np.sqrt(252)
    )
    df["sma_15"] = df["adj_close"].rolling(15).mean()
    df["sma_30"] = df["adj_close"].rolling(30).mean()

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def fetch_news(ticker, days):

    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.Timedelta(days=int(days))
    news = load_news_data(ticker, start_date, end_date)
    return [
        {
            "datetime": row.datadate.strftime("%Y-%m-%d"),
            "headline": row.headline,
            "source": row.source,
            "url": row.url,
            "summary": row.summary,
        }
        for row in news.itertuples(index=False)
    ]


# =========================================================
# PREDICTION
# =========================================================

def load_prediction_module():

    global _prediction_module

    if _prediction_module is not None:
        MODEL_CACHE_EVENTS.labels(cache="prediction_module", event="hit").inc()
        return _prediction_module

    MODEL_CACHE_EVENTS.labels(cache="prediction_module", event="miss").inc()
    started_at = perf_counter()
    try:
        if __package__:
            from . import MultiModal_Prediction as predictor
        else:
            import MultiModal_Prediction as predictor
    except Exception:
        MODEL_CACHE_EVENTS.labels(
            cache="prediction_module",
            event="load_error",
        ).inc()
        raise
    finally:
        MODEL_LOAD_DURATION.labels(cache="prediction_module").observe(
            perf_counter() - started_at
        )

    _prediction_module = predictor
    MODEL_CACHE_ENTRIES.labels(cache="prediction_module").set(1)

    return _prediction_module


def load_cached_model(predictor, model_path, algorithm):

    cache_key = (str(model_path), algorithm)

    if cache_key in _model_cache:
        MODEL_CACHE_EVENTS.labels(cache="policy", event="hit").inc()
        return _model_cache[cache_key]

    MODEL_CACHE_EVENTS.labels(cache="policy", event="miss").inc()
    started_at = perf_counter()
    try:
        model = predictor.MODEL_LOADERS[algorithm].load(model_path)
    except Exception:
        MODEL_CACHE_EVENTS.labels(cache="policy", event="load_error").inc()
        raise
    finally:
        MODEL_LOAD_DURATION.labels(cache="policy").observe(
            perf_counter() - started_at
        )

    _model_cache[cache_key] = model
    MODEL_CACHE_ENTRIES.labels(cache="policy").set(len(_model_cache))
    return model


def load_cached_transformer(predictor, checkpoint_path):

    cache_key = str(checkpoint_path)

    if cache_key in _transformer_cache:
        MODEL_CACHE_EVENTS.labels(cache="transformer", event="hit").inc()
        return _transformer_cache[cache_key]

    MODEL_CACHE_EVENTS.labels(cache="transformer", event="miss").inc()
    started_at = perf_counter()
    try:
        transformer = predictor.load_transformer(checkpoint_path)
    except Exception:
        MODEL_CACHE_EVENTS.labels(cache="transformer", event="load_error").inc()
        raise
    finally:
        MODEL_LOAD_DURATION.labels(cache="transformer").observe(
            perf_counter() - started_at
        )

    _transformer_cache[cache_key] = transformer
    MODEL_CACHE_ENTRIES.labels(cache="transformer").set(len(_transformer_cache))
    return transformer


def run_predictions(payload):

    predictor = load_prediction_module()

    model_path = Path(
        payload.get("model_path", DEFAULT_MODEL_PATH)
    )

    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path

    checkpoint_path = Path(
        payload.get("transformer_checkpoint", DEFAULT_TRANSFORMER_PATH)
    )

    if not checkpoint_path.is_absolute():
        checkpoint_path = BASE_DIR / checkpoint_path

    algorithm = payload.get("algorithm")

    if algorithm is None or algorithm == "":
        algorithm = predictor.infer_algorithm(model_path)

    algorithm = algorithm.upper()

    model = load_cached_model(
        predictor,
        model_path,
        algorithm
    )

    transformer = load_cached_transformer(
        predictor,
        checkpoint_path
    )

    tickers = parse_tickers(payload.get("ticker", "ALL"))

    class Args:
        pass

    args = Args()
    args.date = payload.get(
        "date",
        datetime.now().strftime("%Y-%m-%d")
    )
    args.lookback_days = int(payload.get("lookback_days", 120))
    args.buy_threshold = float(payload.get("buy_threshold", 0.10))
    args.sell_threshold = float(payload.get("sell_threshold", -0.10))

    rows = []

    for ticker in tickers:
        try:
            rows.append(
                predictor.predict_ticker(
                    ticker,
                    model,
                    model_path,
                    algorithm,
                    transformer,
                    args
                )
            )
        except Exception as error:
            rows.append({
                "Ticker": ticker,
                "Signal": "ERROR",
                "RL Action": None,
                "Transformer Return": None,
                "Latest Price Date": None,
                "Latest Adj Close": None,
                "Algorithm": algorithm,
                "Model Path": str(model_path),
                "Error": str(error),
            })

    predictions_df = pd.DataFrame(rows)
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    return predictions_df


# =========================================================
# ROUTES
# =========================================================

@app.get("/api/health")
def health():

    return jsonify({
        "status": "ok",
        "tickers": TICKERS,
        "default_model_path": str(DEFAULT_MODEL_PATH),
        "default_transformer_path": str(DEFAULT_TRANSFORMER_PATH),
    })


@app.get("/api/dashboard")
def dashboard_snapshot():

    predictions = read_csv(PREDICTIONS_PATH)
    benchmark = read_csv(BENCHMARK_RESULTS_PATH)

    summaries = {
        name: frame_to_records(read_csv(path).tail(1))
        for name, path in SUMMARY_FILES.items()
    }

    return jsonify({
        "predictions": frame_to_records(predictions),
        "benchmark": frame_to_records(benchmark),
        "summaries": summaries,
    })


@app.route("/api/predict", methods=["GET", "POST"])
def predict():

    payload = get_payload()

    if INFERENCE_SERVICE_URL:
        inference_request = url_request.Request(
            f"{INFERENCE_SERVICE_URL.rstrip('/')}/predict",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with url_request.urlopen(inference_request, timeout=900) as response:
                return (
                    response.read(),
                    response.status,
                    {"Content-Type": response.headers.get("Content-Type", "application/json")},
                )
        except url_error.HTTPError as error:
            return (
                error.read(),
                error.code,
                {"Content-Type": error.headers.get("Content-Type", "application/json")},
            )
        except (url_error.URLError, TimeoutError):
            app.logger.exception("Prediction inference service request failed.")
            return jsonify({"error": "Prediction service is currently unavailable."}), 503

    predictions_df = run_predictions(payload)

    return jsonify({
        "rows": frame_to_records(predictions_df),
        "saved_to": str(PREDICTIONS_PATH),
    })


@app.get("/api/market/<ticker>")
def market(ticker):

    lookback_days = int(request.args.get("lookback_days", 120))
    include_news = request.args.get("include_news", "true").lower() != "false"
    news_days = int(request.args.get("news_days", 7))

    try:
        price_df = download_market_data(ticker.upper(), lookback_days)
        price_df = add_dashboard_indicators(price_df)
        latest = price_df.iloc[-1].to_dict()
        news_rows = (
            fetch_news(ticker.upper(), news_days)
            if include_news
            else []
        )
    except (PyMongoError, RuntimeError) as error:
        app.logger.exception("MongoDB market data read failed.")
        return jsonify({"error": str(error), "source": "mongodb"}), 503

    return jsonify({
        "ticker": ticker.upper(),
        "source": "mongodb",
        "latest": {
            key: clean_value(value)
            for key, value in latest.items()
        },
        "history": frame_to_records(price_df.tail(90)),
        "news": news_rows,
    })


@app.get("/api/news/<ticker>")
def news(ticker):

    days = int(request.args.get("days", 7))

    try:
        news_rows = fetch_news(ticker.upper(), days)
    except (PyMongoError, RuntimeError) as error:
        app.logger.exception("MongoDB news read failed.")
        return jsonify({"error": str(error), "source": "mongodb"}), 503

    return jsonify({
        "ticker": ticker.upper(),
        "source": "mongodb",
        "news": news_rows,
    })


@app.get("/api/ingestion/status")
def ingestion_status():

    try:
        database = get_mongo_database()
        with observe_mongodb_operation("ingestion_status_query"):
            run = database.ingestion_runs.find_one(
                {}, {"_id": 0}, sort=[("started_at", -1)]
            )
    except (PyMongoError, RuntimeError) as error:
        app.logger.exception("MongoDB ingestion status read failed.")
        return jsonify({"error": str(error), "source": "mongodb"}), 503

    return jsonify({"source": "mongodb", "latest_run": run})


@app.get("/api/summaries")
def summaries():

    return jsonify({
        name: frame_to_records(read_csv(path))
        for name, path in SUMMARY_FILES.items()
    })


@app.get("/api/benchmark")
def benchmark():

    return jsonify({
        "results": frame_to_records(read_csv(BENCHMARK_RESULTS_PATH)),
        "curves": frame_to_records(read_csv(CURVES_PATH)),
    })


@app.get("/api/files")
def files():

    return jsonify({
        "summaries": {
            name: str(path)
            for name, path in SUMMARY_FILES.items()
        },
        "benchmark_results": str(BENCHMARK_RESULTS_PATH),
        "benchmark_curves": str(CURVES_PATH),
        "predictions": str(PREDICTIONS_PATH),
    })


install_metrics(app, "api", refresh_ingestion_metrics)


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
