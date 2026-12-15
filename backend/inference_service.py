from __future__ import annotations

from flask import Flask, jsonify, request

try:
    from .dashboard_backend import PREDICTIONS_PATH, frame_to_records, run_predictions
    from .prometheus_metrics import install_metrics
except ImportError:
    from dashboard_backend import PREDICTIONS_PATH, frame_to_records, run_predictions
    from prometheus_metrics import install_metrics


app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    payload = request.get_json()
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON object is required."}), 400

    predictions_df = run_predictions(payload)
    return jsonify({
        "rows": frame_to_records(predictions_df),
        "saved_to": str(PREDICTIONS_PATH),
    })


install_metrics(app, "inference")
