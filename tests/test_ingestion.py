
import pandas as pd
import pytest

from src.data.ingestion import FEATURES, ingest_csv


def test_valid_csv_ingestion(tmp_path):
    data = {feature: [10.0, 20.0] for feature in FEATURES}

    path = tmp_path / "valid.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    prepared, diagnostics = ingest_csv(path)

    assert list(prepared.columns) == FEATURES
    assert len(prepared) == 2
    assert diagnostics["missing_features"] == []
    assert diagnostics["ready_for_prediction"] is True


def test_column_aliases(tmp_path):
    data = pd.DataFrame({
        "PM25": [10.0],
        "PM10": [20.0],
        "NO2": [15.0],
    })

    path = tmp_path / "aliases.csv"
    data.to_csv(path, index=False)

    prepared, diagnostics = ingest_csv(path)

    assert "PM2.5" in prepared.columns
    assert diagnostics["renamed_columns"]["PM25"] == "PM2.5"


def test_unsupported_columns_are_reported(tmp_path):
    data = {feature: [10.0] for feature in FEATURES}
    data["Temperature"] = [25.0]

    path = tmp_path / "extra.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    _, diagnostics = ingest_csv(path)

    assert "Temperature" in diagnostics["unsupported_columns"]


def test_missing_features_are_reported(tmp_path):
    data = pd.DataFrame({
        "PM2.5": [10.0],
        "PM10": [20.0],
    })

    path = tmp_path / "missing.csv"
    data.to_csv(path, index=False)

    prepared, diagnostics = ingest_csv(path)

    assert len(diagnostics["missing_features"]) == 7
    assert prepared["NO2"].isna().all()


def test_missing_cells_are_preserved(tmp_path):
    data = {feature: [10.0, 20.0] for feature in FEATURES}
    data["PM2.5"] = [10.0, None]

    path = tmp_path / "nulls.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    prepared, diagnostics = ingest_csv(path)

    assert prepared["PM2.5"].isna().sum() == 1
    assert diagnostics["missing_value_counts"]["PM2.5"] == 1


def test_negative_values_are_rejected(tmp_path):
    data = {feature: [10.0] for feature in FEATURES}
    data["PM2.5"] = [-5.0]

    path = tmp_path / "negative.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    with pytest.raises(ValueError, match="negative"):
        ingest_csv(path)


def test_non_numeric_values_are_reported_and_converted_to_missing(tmp_path):
    data = {feature: [10.0] for feature in FEATURES}
    data["PM2.5"] = ["invalid"]

    path = tmp_path / "invalid.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    prepared, diagnostics = ingest_csv(path)

    assert pd.isna(prepared.loc[0, "PM2.5"])
    assert diagnostics["invalid_value_counts"]["PM2.5"] == 1
    assert diagnostics["invalid_value_examples"]["PM2.5"] == ["invalid"]
    assert diagnostics["total_invalid_values"] == 1
    assert diagnostics["ready_for_prediction"] is True


def test_duplicate_feature_aliases_are_rejected(tmp_path):
    data = pd.DataFrame({
        "PM2.5": [10.0],
        "PM25": [20.0],
    })

    path = tmp_path / "duplicate.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Multiple columns"):
        ingest_csv(path)


def test_empty_csv_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")

    with pytest.raises(ValueError, match="empty"):
        ingest_csv(path)


def test_duplicate_normalised_columns_are_rejected(tmp_path):
    data = pd.DataFrame({
        "PM2.5": [10.0],
        "PM25": [20.0],
    })

    path = tmp_path / "duplicate_normalised.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Multiple columns"):
        ingest_csv(path)


def test_infinite_values_are_rejected(tmp_path):
    data = {feature: [10.0] for feature in FEATURES}
    data["PM2.5"] = [float("inf")]

    path = tmp_path / "infinite.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    with pytest.raises(ValueError, match="infinite"):
        ingest_csv(path)


def test_only_unsupported_columns_are_rejected(tmp_path):
    data = pd.DataFrame({
        "Temperature": [25.0],
        "Humidity": [60.0],
    })

    path = tmp_path / "unsupported.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="No supported pollutant"):
        ingest_csv(path)


def test_row_with_all_missing_values_is_reported(tmp_path):
    data = {feature: [None, 10.0] for feature in FEATURES}

    path = tmp_path / "all_missing_row.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    prepared, diagnostics = ingest_csv(path)

    assert prepared.iloc[0].isna().all()
    assert diagnostics["rows_completely_missing"] == 1
    assert diagnostics["ready_for_prediction"] is True


def test_file_with_only_completely_missing_rows_is_not_ready(tmp_path):
    data = {feature: [None, None] for feature in FEATURES}

    path = tmp_path / "all_rows_missing.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    prepared, diagnostics = ingest_csv(path)

    assert prepared.isna().all().all()
    assert diagnostics["rows_completely_missing"] == 2
    assert diagnostics["ready_for_prediction"] is False
