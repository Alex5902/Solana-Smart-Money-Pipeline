from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.ensemble import IsolationForest

from app.ml.features import WalletFeatures


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before a valid model is available."""


@dataclass(frozen=True)
class Prediction:
    is_anomaly: bool
    anomaly_score: float
    normality_score: float
    label: str


class IsolationForestDetector:
    """Loads a trained Isolation Forest once and performs read-only scoring."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._model: IsolationForest | None = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if not self.model_path.exists():
            raise ModelNotReadyError(
                f"Model not found at {self.model_path}. Run python -m app.ml.train first."
            )

        model = joblib.load(self.model_path)

        if not isinstance(model, IsolationForest):
            raise ModelNotReadyError("Model artifact is not an IsolationForest")

        if getattr(model, "n_features_in_", None) != 3:
            raise ModelNotReadyError("Model artifact must accept exactly three features")

        self._model = model

    def predict(self, features: WalletFeatures) -> Prediction:
        if self._model is None:
            self.load()

        if self._model is None:
            raise ModelNotReadyError("Isolation Forest model is unavailable")

        vector = features.as_vector().reshape(1, -1)

        prediction = int(self._model.predict(vector)[0])
        normality_score = float(self._model.decision_function(vector)[0])
        anomaly_score = -normality_score
        is_anomaly = prediction == -1

        return Prediction(
            is_anomaly=is_anomaly,
            anomaly_score=anomaly_score,
            normality_score=normality_score,
            label="High-Intent Anomaly" if is_anomaly else "Baseline-like",
        )