
import streamlit as st

from ui.constants import FEATURES, MODEL_SPEC
from ui.components.common import html, page_head, category_scale, notice


def page_about() -> None:
    page_head(
        "About the Project",
        "An overview of the machine learning system, its input features, "
        "classification approach and model configuration."
    )

    st.markdown("### Project overview")

    st.write(
        "The Machine Learning-Based Air Quality Classification System "
        "uses pollutant measurements to predict an air-quality category. "
        "It provides an interface for individual predictions as well as "
        "batch classification from uploaded CSV datasets."
    )

    st.write(
        "The project uses a trained Random Forest classifier. The model "
        "was selected through model comparison and evaluation, then saved "
        "as a final frozen model for use in the application."
    )

    st.markdown("---")
    st.markdown("### Input features")

    st.write(
        "The classifier uses nine pollutant measurements as input:"
    )

    feature_columns = st.columns(2)

    for index, (feature, description) in enumerate(FEATURES.items()):
        with feature_columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{feature}**")
                st.caption(description)

    st.markdown("---")
    st.markdown("### Model configuration")

    model_columns = st.columns(2)

    for index, (label, value) in enumerate(MODEL_SPEC):
        with model_columns[index % 2]:
            with st.container(border=True):
                st.caption(label)
                st.markdown(f"**{value}**")

    st.markdown("---")
    st.markdown("### AQI classification categories")

    html(category_scale())

    st.markdown("---")
    st.markdown("### Dataset and scope")

    st.write(
        "The model was developed using historical air-quality observations "
        "from multiple cities in India. Its predictions should therefore "
        "be interpreted within the context of the training data and the "
        "features used during model development."
    )

    st.write(
        "The application is a classification system. It predicts one of "
        "the six AQI categories rather than calculating a numerical AQI "
        "from the pollutant measurements."
    )

    notice(
        "warning",
        "Limitations",
        "Model predictions depend on the quality, coverage and distribution "
        "of the input measurements. The model has not been established as "
        "a universal air-quality standard or validated for every city and "
        "environment. Use official monitoring sources for real-world "
        "health and safety decisions."
    )
