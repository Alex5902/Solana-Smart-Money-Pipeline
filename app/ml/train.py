from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "anomaly_forest.joblib"


def generate_synthetic_dataset(random_seed: int = 42) -> np.ndarray:
    """Generate retail vectors plus a smaller high-intent anomaly population."""

    rng = np.random.default_rng(random_seed)

    retail = np.column_stack(
        [
            rng.lognormal(mean=np.log(900.0), sigma=0.85, size=1_000),
            np.clip(rng.normal(loc=0.58, scale=0.18, size=1_000), 0.03, 1.8),
            rng.lognormal(mean=np.log(0.08), sigma=0.75, size=1_000),
        ]
    )
    high_intent = np.column_stack(
        [
            rng.lognormal(mean=np.log(8.0), sigma=0.60, size=50),
            np.clip(rng.normal(loc=0.14, scale=0.06, size=50), 0.01, 0.45),
            rng.lognormal(mean=np.log(12.0), sigma=0.70, size=50),
        ]
    )
    return np.vstack([retail, high_intent]).astype(np.float64)


def train_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    dataset = generate_synthetic_dataset()
    model = IsolationForest(
        n_estimators=300,
        contamination=50 / 1_050,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(dataset)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    return model_path


if __name__ == "__main__":
    configured_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    saved_path = train_model(configured_path)
    print(f"Saved trained Isolation Forest to {saved_path}")
