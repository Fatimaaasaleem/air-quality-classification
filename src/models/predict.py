
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_final.joblib"
IMPUTER_PATH = PROJECT_ROOT / "models" / "median_imputer.joblib"


FEATURES = [
    "PM2.5",
    "PM10",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
]


@lru_cache(maxsize=1)
def load_artifacts():
    """Load and cache the trained model and fitted median imputer."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not IMPUTER_PATH.exists():
        raise FileNotFoundError(f"Imputer not found: {IMPUTER_PATH}")

    model = joblib.load(MODEL_PATH)
    imputer = joblib.load(IMPUTER_PATH)

    return model, imputer


def validate_input(data):
    """Validate incoming pollutant measurements."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input data cannot be empty.")

    missing_columns = set(FEATURES) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required features: {sorted(missing_columns)}"
        )

    data = data[FEATURES].copy()

    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="raise")

    if np.isinf(data.to_numpy(dtype=float)).any():
        raise ValueError("Input contains infinite values.")

    return data


def predict(data):
    """
    Predict AQI categories from raw pollutant measurements.

    Missing values are handled using the saved training-fitted
    median imputer.
    """

    data = validate_input(data)

    model, imputer = load_artifacts()

    imputed_data = pd.DataFrame(
        imputer.transform(data),
        columns=FEATURES,
        index=data.index,
    )

    # The model was trained without feature names, so pass NumPy data.
    model_input = imputed_data.to_numpy(dtype=float)

    predictions = model.predict(model_input)
    probabilities = model.predict_proba(model_input)

    results = pd.DataFrame(
        {
            "Predicted AQI Category": predictions,
            "Prediction Confidence": probabilities.max(axis=1),
        },
        index=data.index,
    )

    return results
