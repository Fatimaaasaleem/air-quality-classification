
from collections import Counter
from hashlib import sha256
from html import escape

import pandas as pd
import streamlit as st

from ui.constants import (
    FEATURES,
    CATEGORIES,
    CATEGORY_ORDER,
    CATEGORY_BY_LOWER,
    LABEL_COLUMN,
    CONFIDENCE_COLUMN,
    STATUS_COLUMN,
)
from ui.components.common import html, notice


try:
    from src.models.predict import predict
    PREDICT_ERROR = None
except Exception as exc:
    predict = None
    PREDICT_ERROR = exc


try:
    from src.data.ingestion import ingest_csv
    INGESTION_ERROR = None
except Exception as exc:
    ingest_csv = None
    INGESTION_ERROR = exc


FEATURE_COLUMNS = list(FEATURES.keys())


def _clear_batch_state() -> None:
    for key in (
        "batch_results",
        "batch_diagnostics",
        "batch_signature",
    ):
        st.session_state.pop(key, None)


def _start_new_upload() -> None:
    """Clear previous results and reset the uploader."""

    _clear_batch_state()

    st.session_state["batch_upload_version"] = (
        st.session_state.get("batch_upload_version", 0) + 1
    )


def _category_assessment(results: pd.DataFrame) -> dict | None:
    if LABEL_COLUMN not in results.columns:
        return None

    categories = (
        results[LABEL_COLUMN]
        .dropna()
        .astype(str)
        .str.strip()
    )

    categories = categories[categories.isin(CATEGORY_ORDER)]

    if categories.empty:
        return None

    counts = Counter(categories)
    total = sum(counts.values())

    overall = next(
        category
        for category in CATEGORY_ORDER
        if counts.get(category, 0) == max(counts.values())
    )

    highest_risk = next(
        category
        for category in reversed(CATEGORY_ORDER)
        if counts.get(category, 0) > 0
    )

    distribution = {
        category: {
            "count": counts[category],
            "percentage": counts[category] / total * 100,
        }
        for category in CATEGORY_ORDER
        if counts.get(category, 0) > 0
    }

    return {
        "overall": overall,
        "highest_risk": highest_risk,
        "total": total,
        "distribution": distribution,
    }


def _render_assessment(results: pd.DataFrame) -> None:
    assessment = _category_assessment(results)

    if not assessment:
        notice(
            "warning",
            "No overall assessment available",
            "No valid predicted categories were available to summarize.",
        )
        return

    overall = assessment["overall"]
    highest_risk = assessment["highest_risk"]
    total = assessment["total"]

    overall_color = CATEGORIES[overall][0]
    risk_color = CATEGORIES[highest_risk][0]

    overall_message = CATEGORIES[overall][3]
    risk_message = CATEGORIES[highest_risk][2]

    html(
        f"""
        <div class="assessment" style="--assessment-color:{overall_color}">
            <div class="assessment-kicker">
                Overall dataset classification
            </div>
            <div class="assessment-category">{escape(overall)}</div>
            <div class="assessment-copy">
                This is the most frequently predicted category across
                the {total:,} rows that received predictions.
                {escape(overall_message)}
            </div>
        </div>
        """
    )

    st.markdown("#### Predicted category distribution")

    for category, values in assessment["distribution"].items():
        color = CATEGORIES[category][0]
        count = values["count"]
        percentage = values["percentage"]

        html(
            f"""
            <div class="dist-row">
                <div class="dist-name">{escape(category)}</div>
                <div class="dist-track">
                    <div class="dist-fill"
                         style="width:{percentage:.2f}%;background:{color}">
                    </div>
                </div>
                <div class="dist-value">
                    {count:,} ({percentage:.1f}%)
                </div>
            </div>
            """
        )

    html(
        f"""
        <div class="assessment"
             style="--assessment-color:{risk_color};margin-top:1.5rem">
            <div class="assessment-kicker">
                Highest-risk category detected
            </div>
            <div class="assessment-category">
                {escape(highest_risk)}
            </div>
            <div class="assessment-copy">
                {escape(risk_message)}
            </div>
        </div>
        """
    )

    notice(
        "info",
        "How to interpret this assessment",
        "The overall classification is the most frequent predicted category. "
        "The highest-risk category is the most severe category found in at "
        "least one prediction. These are summaries of model predictions, "
        "not a separately calculated numerical AQI or an average of categories.",
    )


def _process_file(uploaded_file, signature: str) -> None:
    _clear_batch_state()

    if PREDICT_ERROR is not None:
        st.error(
            f"Could not load the prediction module: {PREDICT_ERROR}"
        )
        return

    if INGESTION_ERROR is not None:
        st.error(
            f"Could not load the data ingestion module: {INGESTION_ERROR}"
        )
        return

    try:
        uploaded_file.seek(0)
        original_data = pd.read_csv(uploaded_file)
        uploaded_file.seek(0)

        if original_data.empty:
            raise ValueError("The uploaded CSV file contains no data rows.")

        prepared_data, diagnostics = ingest_csv(uploaded_file)

        if not isinstance(prepared_data, pd.DataFrame):
            raise TypeError(
                "The ingestion function did not return a pandas DataFrame."
            )

        if len(prepared_data) != len(original_data):
            raise ValueError(
                "The ingestion step changed the number of rows. "
                "Predictions cannot safely be matched to the original CSV."
            )

        missing_columns = [
            feature
            for feature in FEATURE_COLUMNS
            if feature not in prepared_data.columns
        ]

        if missing_columns:
            raise ValueError(
                "The prepared dataset is missing required model columns: "
                + ", ".join(missing_columns)
            )

        prepared_data = prepared_data[FEATURE_COLUMNS].copy()

        valid_mask = ~prepared_data.isna().all(axis=1)
        valid_data = prepared_data.loc[valid_mask]

        results = original_data.copy()

        output_columns = [
            LABEL_COLUMN,
            CONFIDENCE_COLUMN,
            STATUS_COLUMN,
        ]

        results = results.drop(
            columns=[
                column
                for column in output_columns
                if column in results.columns
            ],
            errors="ignore",
        )

        results[LABEL_COLUMN] = pd.NA
        results[CONFIDENCE_COLUMN] = pd.NA
        results[STATUS_COLUMN] = "Skipped - no pollutant data"

        if not valid_data.empty:
            predictions = predict(valid_data)

            if predictions is None:
                raise ValueError(
                    "The prediction function returned no results."
                )

            if len(predictions) != len(valid_data):
                raise ValueError(
                    "The prediction function returned an unexpected "
                    "number of results."
                )

            if LABEL_COLUMN not in predictions.columns:
                raise ValueError(
                    f"Prediction output is missing '{LABEL_COLUMN}'."
                )

            if CONFIDENCE_COLUMN not in predictions.columns:
                raise ValueError(
                    f"Prediction output is missing '{CONFIDENCE_COLUMN}'."
                )

            predicted_categories = (
                predictions[LABEL_COLUMN]
                .astype(str)
                .str.strip()
                .str.lower()
                .map(CATEGORY_BY_LOWER)
            )

            results.loc[valid_data.index, LABEL_COLUMN] = (
                predicted_categories.values
            )

            results.loc[valid_data.index, CONFIDENCE_COLUMN] = (
                predictions[CONFIDENCE_COLUMN].values
            )

            results.loc[valid_data.index, STATUS_COLUMN] = "Predicted"

        predicted_count = int(
            (results[STATUS_COLUMN] == "Predicted").sum()
        )

        skipped_count = len(results) - predicted_count

        diagnostics = diagnostics or {}
        diagnostics["predicted_rows"] = predicted_count
        diagnostics["skipped_rows"] = skipped_count
        diagnostics["total_rows"] = len(results)

        st.session_state["batch_results"] = results
        st.session_state["batch_diagnostics"] = diagnostics
        st.session_state["batch_signature"] = signature

    except Exception as exc:
        _clear_batch_state()
        st.error(f"Could not process the uploaded CSV: {exc}")


def render_batch_prediction() -> None:
    html('<hr class="rule">')

    html(
        """
        <div class="section-title">Batch prediction</div>
        <div class="section-copy">
            Upload a CSV file containing pollutant measurements to classify
            multiple records in one operation.
        </div>
        """
    )

    st.session_state.setdefault("batch_upload_version", 0)

    upload_version = st.session_state["batch_upload_version"]
    uploader_key = f"batch_csv_upload_{upload_version}"

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        key=uploader_key,
        help="Upload a CSV containing pollutant measurements.",
    )

    if uploaded_file is None:
        _clear_batch_state()
        return

    file_bytes = uploaded_file.getvalue()
    signature = sha256(file_bytes).hexdigest()

    previous_signature = st.session_state.get("batch_signature")

    if previous_signature != signature:
        _clear_batch_state()

    try:
        uploaded_file.seek(0)
        preview = pd.read_csv(uploaded_file, nrows=5)
        uploaded_file.seek(0)
    except Exception as exc:
        _clear_batch_state()
        st.error(f"Could not read this CSV file: {exc}")
        return

    st.markdown("#### File preview")

    st.caption(
        f"File: {uploaded_file.name} · "
        f"Size: {len(file_bytes) / 1024:.1f} KB"
    )

    st.dataframe(preview, use_container_width=True)

    if st.button(
        "Process CSV and generate predictions",
        type="primary",
        use_container_width=True,
        key=f"process_batch_button_{upload_version}",
    ):
        with st.spinner(
            "Preparing data and generating predictions..."
        ):
            _process_file(uploaded_file, signature)

    results = st.session_state.get("batch_results")

    if results is None:
        return

    if st.session_state.get("batch_signature") != signature:
        return

    diagnostics = st.session_state.get("batch_diagnostics", {})

    html('<hr class="rule">')
    st.markdown("### Batch prediction results")

    predicted_count = int(
        (results[STATUS_COLUMN] == "Predicted").sum()
    )

    skipped_count = len(results) - predicted_count

    metric_columns = st.columns(3)

    metric_values = [
        ("Total rows", len(results)),
        ("Predictions generated", predicted_count),
        ("Rows skipped", skipped_count),
    ]

    for column, (label, value) in zip(
        metric_columns,
        metric_values,
    ):
        with column:
            html(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value:,}</div>
                </div>
                """
            )

    if predicted_count:
        st.markdown("### Dataset conclusion")

        predicted_results = results.loc[
            results[STATUS_COLUMN] == "Predicted"
        ]

        _render_assessment(predicted_results)
    else:
        notice(
            "warning",
            "No predictions generated",
            "The uploaded file did not contain usable pollutant measurements.",
        )

    if diagnostics:
        with st.expander("Data preparation details"):
            st.write(
                "**Available model features:**",
                diagnostics.get("available_features", []),
            )

            st.write(
                "**Missing model features:**",
                diagnostics.get("missing_features", []),
            )

            st.write(
                "**Unsupported columns:**",
                diagnostics.get("unsupported_columns", []),
            )

            if diagnostics.get("renamed_columns"):
                st.write(
                    "**Renamed columns:**",
                    diagnostics["renamed_columns"],
                )

            if diagnostics.get("missing_value_counts"):
                st.write(
                    "**Missing values by feature:**",
                    diagnostics["missing_value_counts"],
                )

            if diagnostics.get("invalid_value_counts"):
                st.write(
                    "**Non-numeric values converted to missing:**",
                    diagnostics["invalid_value_counts"],
                )

                st.write(
                    "**Examples of converted values:**",
                    diagnostics.get("invalid_value_examples", {}),
                )

                st.write(
                    "**Total invalid values converted:**",
                    diagnostics.get("total_invalid_values", 0),
                )

            if diagnostics.get("rows_with_missing_values") is not None:
                st.write(
                    "**Rows containing missing values:**",
                    diagnostics["rows_with_missing_values"],
                )

            if diagnostics.get("rows_completely_missing") is not None:
                st.write(
                    "**Rows with no pollutant measurements:**",
                    diagnostics["rows_completely_missing"],
                )

            if diagnostics.get("missing_features"):
                notice(
                    "warning",
                    "Some pollutant columns are missing",
                    "The saved imputer may fill missing feature values using "
                    "training-data medians. Predictions from files missing "
                    "entire pollutant columns may be less informative.",
                )

    st.markdown("### Prediction records")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True,
    )

    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download prediction results",
        data=csv_data,
        file_name="air_quality_predictions.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"download_batch_{signature[:12]}",
    )

    st.divider()

    st.button(
        "Process another CSV",
        type="secondary",
        use_container_width=True,
        key=f"another_batch_{upload_version}",
        on_click=_start_new_upload,
    )
