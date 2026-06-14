import tempfile
import unittest
from pathlib import Path

from app.ml.features import WalletFeatures
from app.ml.inference import IsolationForestDetector
from app.ml.train import train_model


class InferenceTests(unittest.TestCase):
    def test_trained_model_flags_high_intent_vector(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "anomaly_forest.joblib"
            train_model(model_path)
            detector = IsolationForestDetector(model_path)
            detector.load()

            prediction = detector.predict(
                WalletFeatures(
                    interval_variance=1.0,
                    sizing_cv=0.05,
                    net_capital_velocity=50.0,
                    transaction_count=3,
                )
            )

            self.assertTrue(prediction.is_anomaly)
            self.assertEqual(prediction.label, "High-Intent Anomaly")


if __name__ == "__main__":
    unittest.main()
