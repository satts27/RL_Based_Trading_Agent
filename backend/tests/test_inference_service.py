from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference_service


class InferenceServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = inference_service.app.test_client()

    def test_health_endpoint_is_available_without_loading_models(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_prediction_endpoint_returns_the_shared_prediction_contract(self):
        predictions = pd.DataFrame([{"Ticker": "AAPL", "Signal": "BUY"}])
        with patch.object(
            inference_service,
            "run_predictions",
            return_value=predictions,
        ):
            response = self.client.post("/predict", json={"ticker": "AAPL"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["rows"],
            [{"Ticker": "AAPL", "Signal": "BUY"}],
        )


if __name__ == "__main__":
    unittest.main()
