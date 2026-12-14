
import math

import pandas as pd
import streamlit as st

from ui.constants import (
    FEATURES,
    LABEL_COLUMN,
    CONFIDENCE_COLUMN,
    CATEGORY_BY_LOWER,
    CATEGORIES,
    NEUTRAL,
)
from ui.components.common import html, notice


try:
    from src.models.predict import predict
    IMPORT_ERROR = None
except Exception as exc:
    predict = None
    IMPORT_ERROR = exc


def widget_key(column: str) -> str:
    return "in_" + column.replace(".", "").lower()


def clear_form() -> None:
    """Reset input values through a Streamlit button callback."""
    for column in FEATURES:
        st.session_state[widget_key(column)] = None

    st.session_state["result"] = None


def to_percent(value) -> float | None:
    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        if 0 <= number <= 1:
            number *= 100

        return max(0.0, min(number, 100.0))

    except (TypeError, ValueError):
        return None


def read_inputs() -> tuple[dict, list[str]]:
    values = {}
    missing = []

    for column in FEATURES:
        value = st.session_state.get(widget_key(column))

        if value is None:
            missing.append(column)
            continue

        try:
            number = float(value)
        except (TypeError, ValueError):
            missing.append(column)
            continue

        if not math.isfinite(number) or number < 0:
            missing.append(column)
            continue

        values[column] = number

    return values, missing


def run_prediction() -> None:
    if IMPORT_ERROR is not None:
        st.error(
            f"Could not load the prediction module: {IMPORT_ERROR}"
        )
        return

    values, missing = read_inputs()

    if missing:
        st.session_state["result"] = None
        st.error(
            "Please enter valid, non-negative values for all nine pollutants."
        )
        return

    try:
        input_data = pd.DataFrame(
            [values],
            columns=list(FEATURES.keys()),
        )

        output = predict(input_data)

        if output is None or len(output) == 0:
            raise ValueError(
                "The prediction function returned no result."
            )

        row = output.iloc[0]

        category = row.get(LABEL_COLUMN)
        confidence = to_percent(row.get(CONFIDENCE_COLUMN))

        if pd.isna(category):
            raise ValueError(
                "The model did not return a predicted category."
            )

        category = CATEGORY_BY_LOWER.get(
            str(category).strip().lower()
        )

        if category is None:
            raise ValueError(
                f"Unknown predicted category: {row.get(LABEL_COLUMN)}"
            )

        st.session_state["result"] = {
            "category": category,
            "confidence": confidence,
            "inputs": values,
        }

    except Exception as exc:
        st.session_state["result"] = None
        st.error(
            f"Prediction could not be generated: {exc}"
        )


def input_form() -> None:
    html(
        """
        <div class="panel-title">Pollutant measurements</div>
        <div class="panel-subtitle">
            Enter the concentration of each pollutant.
            All nine values are required.
        </div>
        """
    )

    with st.form("manual_prediction_form"):
        columns = st.columns(2)

        for index, (feature, description) in enumerate(
            FEATURES.items()
        ):
            with columns[index % 2]:
                st.number_input(
                    feature,
                    min_value=0.0,
                    value=None,
                    step=0.1,
                    format="%.2f",
                    key=widget_key(feature),
                    help=description,
                    placeholder="Enter value",
                )

        st.markdown(
            "<div style='height:8px'></div>",
            unsafe_allow_html=True,
        )

        submitted = st.form_submit_button(
            "Generate prediction",
            type="primary",
            use_container_width=True,
        )

        if submitted:
            run_prediction()

    # The callback runs before Streamlit recreates the input widgets.
    st.button(
        "Clear measurements",
        key="clear_manual_form",
        use_container_width=True,
        on_click=clear_form,
    )


def result_pane() -> None:
    result = st.session_state.get("result")

    if not result:
        html(
            """
            <div class="result-card">
                <div class="result-label">Prediction result</div>
                <div style="font-size:1.35rem;font-weight:700;
                            color:#234C3B;margin:1rem 0 .5rem">
                    Your result will appear here
                </div>
                <div class="result-description">
                    Enter all nine pollutant measurements and select
                    <b>Generate prediction</b> to see the model's classification.
                </div>
            </div>
            """
        )
        return

    category = result["category"]
    confidence = result["confidence"]

    color, ink, short_description, health_message = (
        CATEGORIES.get(category, NEUTRAL)
    )

    html(
        f"""
        <div class="result-card">
            <div class="result-label">Predicted AQI category</div>
            <div class="result-category" style="color:{color}">
                {category}
            </div>
            <div class="result-description">
                {short_description}
            </div>
            <hr style="border:0;border-top:1px solid #E4E9E3;
                       margin:1.1rem 0">
            <div class="result-label">Health interpretation</div>
            <div class="result-description" style="margin-top:.5rem">
                {health_message}
            </div>
        </div>
        """
    )

    if confidence is not None:
        html(
            f"""
            <div class="panel" style="margin-top:1rem">
                <div class="result-label">
                    Model prediction confidence
                </div>
                <div class="confidence-value">
                    {confidence:.1f}%
                </div>
                <div class="confidence-track">
                    <div class="confidence-fill"
                         style="width:{confidence}%;background:{color}">
                    </div>
                </div>
                <div class="result-description">
                    This is the model's confidence score, not a guarantee
                    that the prediction is correct.
                </div>
            </div>
            """
        )

    notice(
        "warning",
        "Important",
        "This result is a model-based classification, not a direct "
        "measurement of the official AQI. It should not replace information "
        "from an official air-quality monitoring service.",
    )
