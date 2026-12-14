
import streamlit as st

from ui.components.common import html, page_head, category_scale, notice
from ui.components.manual_prediction import input_form, result_pane
from ui.components.batch_prediction import render_batch_prediction


def page_home() -> None:
    page_head(
        "Air Quality Classification",
        "Evaluate air pollution measurements using a trained machine learning "
        "model. Generate individual predictions or analyse an entire CSV dataset."
    )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    input_column, result_column = st.columns(
        [1.55, 1],
        gap="large",
    )

    with input_column:
        with st.container(border=True):
            html(
                """
                <div class="panel-title">Individual prediction</div>
                <div class="panel-subtitle">
                    Enter pollutant measurements to classify a single observation.
                </div>
                """
            )
            input_form()

    with result_column:
        with st.container(border=True):
            html(
                """
                <div class="panel-title">Prediction output</div>
                <div class="panel-subtitle">
                    The model's predicted category and its interpretation.
                </div>
                """
            )
            result_pane()

    render_batch_prediction()

    active_category = (
        st.session_state.get("result") or {}
    ).get("category")

    html('<hr class="rule">')
    html(
        """
        <div class="section-title">Understanding AQI categories</div>
        <div class="section-copy">
            The model classifies air quality into six categories, ranging
            from Good to Severe.
        </div>
        """
    )

    html(category_scale(active_category))

    notice(
        "info",
        "About these predictions",
        "The system predicts an AQI category from pollutant measurements. "
        "It does not calculate an official numerical AQI value."
    )
