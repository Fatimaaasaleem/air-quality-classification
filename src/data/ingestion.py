
"""CSV ingestion and validation for air quality predictions."""

import re

import numpy as np
import pandas as pd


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


COLUMN_ALIASES = {
    "pm25": "PM2.5",
    "pm2.5": "PM2.5",
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "no2": "NO2",
    "nox": "NOx",
    "nh3": "NH3",
    "co": "CO",
    "so2": "SO2",
    "o3": "O3",
    "benzene": "Benzene",
}


def normalize_column_name(column):
    """Standardise a column name for alias matching."""

    name = str(column).strip().lower()
    return re.sub(r"[\s\-_]+", "", name)


def normalize_columns(data):
    """Map recognised pollutant column names to model feature names."""

    data = data.copy()
    renamed = {}
    recognised = {}

    for column in data.columns:
        normalised = normalize_column_name(column)
        feature = COLUMN_ALIASES.get(normalised)

        if feature:
            if feature in recognised:
                raise ValueError(
                    f"Multiple columns map to the same feature '{feature}': "
                    f"'{recognised[feature]}' and '{column}'."
                )

            renamed[column] = feature
            recognised[feature] = column

    data = data.rename(columns=renamed)

    return data, renamed


def read_csv_file(file):
    """Read a CSV file from a path or uploaded file object."""

    try:
        data = pd.read_csv(file)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError("The CSV file could not be parsed.") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(
            "The CSV file encoding is unsupported. Save it as UTF-8 and retry."
        ) from exc

    if data.empty:
        raise ValueError("The uploaded CSV contains no records.")

    if len(data.columns) == 0:
        raise ValueError("The CSV file contains no columns.")

    return data


def ingest_csv(file):
    """
    Ingest and validate a CSV file for AQI prediction.

    Non-numeric pollutant values are converted to NaN so the
    saved model imputer can handle them.

    Returns:
        prepared_data: DataFrame containing all nine model features.
        diagnostics: Information about the ingestion process.
    """

    raw_data = read_csv_file(file)

    original_columns = list(raw_data.columns)

    data, renamed_columns = normalize_columns(raw_data)

    available_features = [
        feature for feature in FEATURES if feature in data.columns
    ]

    missing_features = [
        feature for feature in FEATURES if feature not in data.columns
    ]

    unsupported_columns = [
        column for column in data.columns
        if column not in FEATURES
    ]

    if not available_features:
        raise ValueError(
            "No supported pollutant columns were found in the uploaded CSV."
        )

    prepared_data = data[available_features].copy()

    invalid_value_counts = {}
    invalid_value_examples = {}

    for column in available_features:
        original_values = prepared_data[column]

        numeric_values = pd.to_numeric(
            original_values,
            errors="coerce"
        )

        invalid_mask = original_values.notna() & numeric_values.isna()

        invalid_count = int(invalid_mask.sum())

        if invalid_count:
            invalid_value_counts[column] = invalid_count
            invalid_value_examples[column] = (
                original_values[invalid_mask]
                .astype(str)
                .drop_duplicates()
                .head(5)
                .tolist()
            )

        prepared_data[column] = numeric_values

    numeric_values = prepared_data.to_numpy(dtype=float)

    if np.isinf(numeric_values).any():
        raise ValueError(
            "The uploaded data contains infinite values."
        )

    for column in available_features:
        if (prepared_data[column].dropna() < 0).any():
            raise ValueError(
                f"Column '{column}' contains negative measurements."
            )

    # Add any features that were absent from the uploaded CSV.
    # The saved imputer will handle these missing feature columns.
    for feature in missing_features:
        prepared_data[feature] = np.nan

    # Keep the exact feature order expected by the trained model.
    prepared_data = prepared_data[FEATURES]

    missing_value_counts = {
        column: int(prepared_data[column].isna().sum())
        for column in FEATURES
        if prepared_data[column].isna().any()
    }

    completely_empty_rows = prepared_data.isna().all(axis=1)

    diagnostics = {
        "total_rows": len(raw_data),
        "total_columns": len(original_columns),
        "available_features": available_features,
        "missing_features": missing_features,
        "unsupported_columns": unsupported_columns,
        "renamed_columns": renamed_columns,
        "missing_value_counts": missing_value_counts,
        "invalid_value_counts": invalid_value_counts,
        "invalid_value_examples": invalid_value_examples,
        "total_invalid_values": sum(invalid_value_counts.values()),
        "rows_with_missing_values": int(
            prepared_data.isna().any(axis=1).sum()
        ),
        "rows_completely_missing": int(completely_empty_rows.sum()),
        "ready_for_prediction": bool((~completely_empty_rows).any()),
    }

    return prepared_data, diagnostics
