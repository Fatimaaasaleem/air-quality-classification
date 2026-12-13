"""Machine Learning-Based Air Quality Classification System - Streamlit UI.

Run from the project root:  streamlit run app.py
Predictions come from the existing `predict(data)` in src/models/predict.py.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from src.models.predict import predict
except Exception as exc:  # surfaced in the UI when a prediction is requested
    predict, IMPORT_ERROR = None, exc

st.set_page_config(
    page_title="Air Quality Classification",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="auto",
)

# =============================================================================
# DATA
# =============================================================================

# Column names and order must match what predict() expects.
FEATURES = {
    "PM2.5": "Fine particles up to 2.5 micrometres across. They reach deep into the lungs.",
    "PM10": "Inhalable particles up to 10 micrometres across, such as dust and pollen.",
    "NO2": "Nitrogen dioxide. A gas from vehicles and power plants that irritates the airways.",
    "NOx": "Combined nitrogen oxides measured together.",
    "NH3": "Ammonia. Released mainly by agriculture, livestock and waste.",
    "CO": "Carbon monoxide. A colourless gas from incomplete burning of fuel.",
    "SO2": "Sulphur dioxide. Produced by burning coal and oil.",
    "O3": "Ground-level ozone. Forms when sunlight reacts with other pollutants.",
    "Benzene": "A volatile organic compound from fuel combustion and industry.",
}
LABEL_COLUMN = "Predicted AQI Category"
CONFIDENCE_COLUMN = "Prediction Confidence"

# Units are shown only once confirmed against the dataset, e.g. {"CO": "..."}.
UNITS: dict[str, str] = {}

# name -> (accent, text colour, short description, result explanation)
CATEGORIES = {
    "Good": ("#3E8E5A", "#2F7347", "Little or no health risk.",
             "Air quality is good. Outdoor activity is fine for everyone."),
    "Satisfactory": ("#8DB255", "#5F8426", "Minor discomfort for very sensitive people.",
                     "Air quality is acceptable. Unusually sensitive people may notice minor breathing discomfort."),
    "Moderate": ("#D9A520", "#8F6A00", "Discomfort for people with lung or heart conditions.",
                 "People with asthma or heart disease, children and older adults should limit prolonged outdoor exertion."),
    "Poor": ("#E07B2E", "#B35A16", "Breathing discomfort for most people on prolonged exposure.",
             "Prolonged exposure can cause breathing discomfort for most people. Reduce time spent outdoors."),
    "Very Poor": ("#C9482F", "#A8351F", "Respiratory illness likely on prolonged exposure.",
                  "Prolonged exposure may cause respiratory illness. Avoid outdoor exertion."),
    "Severe": ("#8B1E22", "#8B1E22", "Affects healthy people and seriously harms those with existing conditions.",
               "Air quality is hazardous. Stay indoors where possible and avoid outdoor exertion."),
}
NEUTRAL = ("#6E8B7D", "#3F5F52", "", "")
CATEGORY_BY_LOWER = {name.lower(): name for name in CATEGORIES}

MODEL_SPEC = [
    ("Algorithm", "Random Forest classifier"),
    ("Estimators", "200"),
    ("Maximum depth", "10"),
    ("Minimum samples per leaf", "5"),
    ("Minimum samples split", "10"),
    ("Maximum features", "sqrt"),
    ("Class weighting", "balanced"),
    ("Random state", "42"),
]

# =============================================================================
# STYLES
# =============================================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --forest: #1B3A33;
  --forest-2: #24483F;
  --green: #2F6F5E;
  --green-dark: #255A4C;
  --sage: #8FA998;
  --sage-soft: #E7EDE6;
  --bg: #F6F4EE;
  --paper: #FFFFFF;
  --ink: #22282A;
  --muted: #6B7378;
  --line: #E1E0D8;
  --radius: 8px;
}

html, body, [class*="st-"], .stApp, button, input { font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, Arial, sans-serif; }
.material-symbols-rounded, [data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }

/* ---------- Shell ---------- */
.stApp { background: var(--bg); color: var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
[data-testid="stExpandSidebarButton"] { color: var(--ink); }
.block-container { max-width: 1120px; padding: 2.2rem 2.5rem 4rem; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 1.6rem !important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background: var(--forest); width: 240px !important; min-width: 240px !important; }
section[data-testid="stSidebar"] > div { background: var(--forest); }
[data-testid="stSidebarHeader"] { display: none; }
[data-testid="stSidebarContent"] { padding: 0; }
[data-testid="stSidebarUserContent"] { padding: 1.7rem 1rem 1rem; }
[data-testid="stSidebarCollapseButton"] button { color: #A9BDB3; }

.brand { display: flex; align-items: center; gap: .75rem; padding: 0 .6rem 1.8rem; }
.brand-mark { width: 34px; height: 34px; border-radius: 9px; display: grid; place-items: center; background: var(--forest-2); }
.brand-name { color: #F2F5F0; font-weight: 600; font-size: .98rem; line-height: 1.2; }
.brand-sub { color: #94AAA0; font-size: .72rem; margin-top: .1rem; }

[class*="st-key-nav_"] { margin-bottom: -.5rem; }
[class*="st-key-nav_"] button {
  width: 100%; justify-content: flex-start; gap: .3rem; min-height: 0; padding: .6rem .85rem;
  background: transparent; border: 0; border-radius: 7px; color: #B7C8BF; box-shadow: none;
}
[class*="st-key-nav_"] button > div { justify-content: flex-start; width: 100%; }
[class*="st-key-nav_"] button p { font-size: .9rem; font-weight: 500; }
[class*="st-key-nav_"] button:hover { background: rgba(255, 255, 255, .06); color: #FFFFFF; }
[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] { background: var(--forest-2); color: #FFFFFF; box-shadow: inset 3px 0 0 var(--sage); }
[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] p { font-weight: 600; }
[class*="st-key-nav_"] button:focus-visible { outline: 2px solid var(--sage); outline-offset: 2px; }

/* ---------- Typography ---------- */
.kicker { display: flex; align-items: center; gap: .6rem; color: var(--green); font-size: .8rem; font-weight: 600; letter-spacing: .01em; }
.kicker::before { content: ""; width: 18px; height: 2px; background: var(--sage); }
.page-title { font-size: 1.9rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.2; color: var(--ink); margin: .5rem 0 .5rem; }
[data-testid="stMarkdownContainer"] .page-lead { color: var(--muted); font-size: 1rem; line-height: 1.6; max-width: 62ch; margin: 0; }
.h2 { font-size: 1.1rem; font-weight: 600; letter-spacing: -.005em; color: var(--ink); }
.caption { color: var(--muted); font-size: .86rem; }

.flow { display: flex; flex-wrap: wrap; gap: .5rem 1.6rem; margin-top: 1.2rem; color: var(--muted); font-size: .86rem; }
.flow b { display: inline-grid; place-items: center; width: 1.35rem; height: 1.35rem; margin-right: .5rem; border-radius: 50%; background: var(--sage-soft); color: var(--green); font-size: .72rem; font-weight: 600; }
.rule { border: 0; border-top: 1px solid var(--line); margin: 0; }

/* ---------- Form ---------- */
[data-testid="stForm"] { background: var(--paper); border: 1px solid var(--line); border-radius: 10px; padding: 1.6rem 1.7rem 1.7rem; gap: 1.1rem; }
.form-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
.req { color: var(--muted); font-size: .8rem; }

[data-testid="stNumberInput"] label p { font-size: .82rem; font-weight: 600; color: var(--ink); }
[data-testid="stNumberInputContainer"] { border-radius: var(--radius); background: #FFFFFF; border: 1px solid #D6D5CC; overflow: hidden; transition: border-color .15s ease, box-shadow .15s ease; }
[data-testid="stNumberInputContainer"]:hover { border-color: var(--sage); }
[data-testid="stNumberInputContainer"]:focus-within { border-color: var(--green); box-shadow: 0 0 0 3px rgba(47, 111, 94, .16); }
[data-testid="stNumberInputContainer"] input { background: transparent; color: var(--ink); font-weight: 500; }
[data-testid="stNumberInputContainer"] input::placeholder { color: #A5ABA9; opacity: 1; }
[data-testid="stNumberInputContainer"] > div { background: transparent; }
[data-testid="stNumberInput"] button { color: var(--muted); background: transparent; }

.st-key-predict_btn button { width: 100%; min-height: 2.75rem; border: 0; border-radius: var(--radius); background: var(--green); color: #FFFFFF; transition: background .15s ease; }
.st-key-predict_btn button p { font-size: .92rem; font-weight: 600; color: #FFFFFF; }
.st-key-predict_btn button:hover { background: var(--green-dark); color: #FFFFFF; border: 0; }
.st-key-predict_btn button:focus-visible { outline: 3px solid rgba(47, 111, 94, .35); outline-offset: 2px; }
.st-key-clear_btn button { width: 100%; min-height: 2.75rem; border-radius: var(--radius); background: transparent; border: 1px solid #D6D5CC; color: var(--ink); transition: border-color .15s ease, background .15s ease; }
.st-key-clear_btn button p { font-size: .9rem; font-weight: 500; }
.st-key-clear_btn button:hover { border-color: var(--green); background: var(--sage-soft); color: var(--green-dark); }

.notice { border-left: 3px solid; border-radius: 4px; padding: .7rem 1rem; font-size: .9rem; line-height: 1.5; }
.notice b { display: block; font-weight: 600; }
.notice.warn { background: #FBF3DF; border-color: #D9A520; color: #6E5200; }
.notice.err { background: #FBEAE6; border-color: #C9482F; color: #7C2616; }

/* ---------- Result pane ---------- */
.pane { border-radius: 10px; padding: 1.6rem 1.7rem; }
.pane.empty { border: 1px dashed #C7CDC4; color: var(--muted); }
.pane.empty .h2 { color: var(--ink); margin-bottom: .5rem; }
[data-testid="stMarkdownContainer"] .pane.empty p { font-size: .92rem; line-height: 1.6; margin: 0; }
.pane.result { --c: #6E8B7D; --ink2: #3F5F52; background: color-mix(in srgb, var(--c) 9%, #FFFFFF); border: 1px solid color-mix(in srgb, var(--c) 30%, #FFFFFF); border-left: 4px solid var(--c); }
.pane-label { color: var(--muted); font-size: .8rem; font-weight: 500; }
.cat { color: var(--ink2); font-size: 2.3rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.15; margin: .25rem 0 1rem; }
.mini { display: flex; gap: 3px; align-items: flex-end; height: 14px; }
.mini i { flex: 1; border-radius: 2px; height: 6px; opacity: .28; }
.mini i.on { height: 14px; opacity: 1; }
.mini-lab { display: flex; justify-content: space-between; color: var(--muted); font-size: .7rem; margin-top: .35rem; }
[data-testid="stMarkdownContainer"] .msg { color: #3B4448; font-size: .94rem; line-height: 1.6; margin: 1.1rem 0 0; }
.conf { margin-top: 1.3rem; padding-top: 1.1rem; border-top: 1px solid color-mix(in srgb, var(--c) 25%, #FFFFFF); }
.conf-row { display: flex; justify-content: space-between; align-items: baseline; font-size: .82rem; color: var(--muted); font-weight: 500; }
.conf-row b { color: var(--ink); font-size: 1.15rem; font-weight: 700; }
.bar { height: 6px; border-radius: 99px; background: rgba(34, 40, 42, .09); margin-top: .5rem; overflow: hidden; }
.bar i { display: block; height: 100%; background: var(--c); border-radius: 99px; }
[data-testid="stMarkdownContainer"] .fine { color: var(--muted); font-size: .78rem; line-height: 1.5; margin: .7rem 0 0; }

/* ---------- Category scale ---------- */
.scale { display: grid; grid-template-columns: repeat(6, 1fr); gap: 0 1.1rem; }
.scale > div { --c: #6E8B7D; --ink2: #3F5F52; border-top: 4px solid var(--c); padding: .8rem .2rem 0; }
.scale > div.on { background: color-mix(in srgb, var(--c) 10%, transparent); padding-left: .6rem; padding-right: .6rem; margin: 0 -.4rem; }
.scale b { display: block; color: var(--ink2); font-size: .95rem; font-weight: 600; }
.scale span { display: block; color: var(--muted); font-size: .82rem; line-height: 1.5; margin-top: .25rem; }
.row .scale { grid-template-columns: repeat(3, 1fr); gap: 1.4rem 1.4rem; }
@media (max-width: 1000px) { .scale { grid-template-columns: repeat(3, 1fr); gap: 1.4rem 1.1rem; } }
@media (max-width: 560px) { .scale { grid-template-columns: repeat(2, 1fr); } }

/* ---------- About ---------- */
.rows { margin-top: .4rem; }
.row { display: grid; grid-template-columns: 200px 1fr; gap: 1.5rem; padding: 1.7rem 0; border-top: 1px solid var(--line); }
.row .h2 { margin-top: .05rem; }
[data-testid="stMarkdownContainer"] .row p { color: #3B4448; font-size: .96rem; line-height: 1.7; margin: 0 0 .7rem; max-width: 68ch; }
[data-testid="stMarkdownContainer"] .row p:last-child { margin-bottom: 0; }
[data-testid="stMarkdownContainer"] .spec { border-collapse: collapse; width: 100%; max-width: 460px; border: 0; }
[data-testid="stMarkdownContainer"] .spec td { padding: .5rem 0; border: 0; border-bottom: 1px solid var(--line); background: transparent; font-size: .92rem; }
[data-testid="stMarkdownContainer"] .spec tr:last-child td { border-bottom: 0; }
[data-testid="stMarkdownContainer"] .spec tr { background: transparent; }
.spec td:first-child { color: var(--muted); }
.spec td:last-child { color: var(--ink); font-weight: 500; text-align: right; }
.feats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem 1.6rem; }
.feats div { border-top: 1px solid var(--line); padding-top: .6rem; }
.feats b { color: var(--green); font-size: .92rem; font-weight: 600; }
.feats span { display: block; color: var(--muted); font-size: .84rem; line-height: 1.5; margin-top: .2rem; }
@media (max-width: 900px) { .row { grid-template-columns: 1fr; gap: .6rem; } .feats { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 560px) { .feats { grid-template-columns: 1fr; } }

/* ---------- Layout ---------- */
@media (max-width: 1100px) {
  .st-key-layout > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex: 1 1 100%; min-width: 100%; }
}
@media (max-width: 640px) { .block-container { padding: 1.4rem 1rem 3rem; } .page-title { font-size: 1.55rem; } .cat { font-size: 1.9rem; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

LOGO = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#B9D1C2" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
    '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>'
)


def html(markup: str) -> None:
    st.markdown("\n".join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


# =============================================================================
# STATE AND PREDICTION
# =============================================================================

def widget_key(column: str) -> str:
    return "in_" + column.replace(".", "").lower()


def init_state() -> None:
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("result", None)
    # Keep typed values alive while another page is shown.
    for column in FEATURES:
        key = widget_key(column)
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def go(page: str) -> None:
    st.session_state.page = page


def clear_form() -> None:
    for column in FEATURES:
        st.session_state[widget_key(column)] = None
    st.session_state.result = None


def to_percent(value) -> float | None:
    """Confidence as a percentage. Accepts a probability (0-1) or a percentage (0-100).

    With six classes the top probability is never below 1/6, so the two scales do not overlap.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    if number <= 1:
        return number * 100
    return number if number <= 100 else None


def read_inputs() -> tuple[dict[str, float] | None, str | None]:
    values, missing, invalid = {}, [], []
    for column in FEATURES:
        raw = st.session_state.get(widget_key(column))
        if raw is None:
            missing.append(column)
        elif not math.isfinite(raw) or raw < 0:
            invalid.append(column)
        else:
            values[column] = float(raw)
    problems = []
    if missing:
        problems.append("Enter a value for " + ", ".join(missing) + ".")
    if invalid:
        problems.append("Values must be zero or greater: " + ", ".join(invalid) + ".")
    return (None, " ".join(problems)) if problems else (values, None)


def run_prediction(values: dict[str, float]) -> dict:
    if predict is None:
        raise RuntimeError(f"src/models/predict.py could not be imported ({IMPORT_ERROR}).")
    frame = pd.DataFrame([values], columns=list(FEATURES))
    row = predict(frame).iloc[0]
    label = str(row[LABEL_COLUMN]).strip()
    return {
        "category": CATEGORY_BY_LOWER.get(label.lower(), label),
        "confidence": to_percent(row[CONFIDENCE_COLUMN]),
    }


def notice(kind: str, title: str, body: str) -> None:
    html(f'<div class="notice {kind}"><b>{title}</b>{body}</div>')


# =============================================================================
# COMPONENTS
# =============================================================================

def sidebar() -> None:
    with st.sidebar:
        html(
            f"""
            <div class="brand"><div class="brand-mark">{LOGO}</div>
            <div><div class="brand-name">Air Quality</div><div class="brand-sub">Classification System</div></div></div>
            """
        )
        for page, label, icon in (("Home", "Home", ":material/home:"), ("About", "About the Project", ":material/info:")):
            st.button(
                label, key=f"nav_{page.lower()}", icon=icon, width="stretch", on_click=go, args=(page,),
                type="primary" if st.session_state.page == page else "secondary",
            )


def page_head(title: str, lead: str, extra: str = "") -> None:
    html(
        f"""
        <div><div class="kicker">Machine Learning-Based Prediction System</div>
        <div role="heading" aria-level="1" class="page-title">{title}</div>
        <p class="page-lead">{lead}</p>{extra}</div>
        """
    )


def category_scale(active: str | None = None) -> str:
    items = "".join(
        f'<div class="{"on" if name == active else ""}" style="--c:{c};--ink2:{ink}"><b>{name}</b><span>{desc}</span></div>'
        for name, (c, ink, desc, _) in CATEGORIES.items()
    )
    return f'<div class="scale">{items}</div>'


def input_form() -> None:
    with st.form("measurements", border=False):
        html(
            """
            <div class="form-head"><div role="heading" aria-level="2" class="h2">Pollutant measurements</div>
            <span class="req">All nine fields are required</span></div>
            """
        )
        columns = list(FEATURES)
        for start in range(0, len(columns), 3):
            for cell, column in zip(st.columns(3), columns[start:start + 3]):
                unit = UNITS.get(column)
                cell.number_input(
                    f"{column} ({unit})" if unit else column,
                    key=widget_key(column), value=None, step=0.1, format="%.2f",
                    placeholder="Enter value", help=FEATURES[column],
                )
        predict_col, clear_col, _ = st.columns([1.5, 1, 1.5])
        submitted = predict_col.form_submit_button("Predict Air Quality", key="predict_btn", type="primary", width="stretch")
        clear_col.form_submit_button("Clear", key="clear_btn", on_click=clear_form, width="stretch")

        if submitted:
            values, error = read_inputs()
            if error:
                st.session_state.result = None
                notice("warn", "Check your measurements", error)
                return
            try:
                st.session_state.result = run_prediction(values)
            except Exception as exc:  # keep the app running and show what went wrong
                st.session_state.result = None
                notice("err", "Prediction failed", f"{type(exc).__name__}: {exc}")


def result_pane() -> None:
    result = st.session_state.result
    if not result:
        html(
            """
            <div class="pane empty"><div role="heading" aria-level="2" class="h2">Prediction</div>
            <p>Enter all nine measurements and select Predict Air Quality. The predicted category and the model's confidence will appear here.</p></div>
            """
        )
        return

    accent, ink, _, message = CATEGORIES.get(result["category"], NEUTRAL)
    segments = "".join(
        f'<i class="{"on" if name == result["category"] else ""}" style="background:{c}"></i>'
        for name, (c, *_rest) in CATEGORIES.items()
    )
    message_html = f'<p class="msg">{message}</p>' if message else ""
    confidence = result["confidence"]
    confidence_html = ""
    if confidence is not None:
        confidence_html = (
            f'<div class="conf"><div class="conf-row"><span>Prediction confidence</span><b>{confidence:.1f}%</b></div>'
            f'<div class="bar"><i style="width:{confidence:.1f}%"></i></div>'
            "<p class=\"fine\">Confidence is the model's estimated probability for this category. "
            "It does not guarantee the prediction is correct.</p></div>"
        )
    html(
        f"""
        <div class="pane result" style="--c:{accent};--ink2:{ink}">
        <div class="pane-label">Predicted AQI category</div>
        <div class="cat">{result["category"]}</div>
        <div class="mini">{segments}</div>
        <div class="mini-lab"><span>Good</span><span>Severe</span></div>
        {message_html}{confidence_html}
        </div>
        """
    )


# =============================================================================
# PAGES
# =============================================================================

def page_home() -> None:
    page_head(
        "Air Quality Classification",
        "Enter pollutant measurements to receive a predicted AQI category from a trained Random Forest model.",
        '<div class="flow"><span><b>1</b>Enter nine measurements</span><span><b>2</b>Run the model</span>'
        "<span><b>3</b>Read the predicted category</span></div>",
    )
    with st.container(key="layout"):
        form_col, result_col = st.columns([1.65, 1], gap="large")
        with form_col:
            input_form()
        with result_col:
            result_pane()

    active = (st.session_state.result or {}).get("category")
    html('<hr class="rule">')
    html(
        """
        <div><div role="heading" aria-level="2" class="h2">AQI categories</div>
        <div class="caption" style="margin-top:.25rem">The six categories the model can predict, from least to most severe.</div></div>
        """
    )
    html(category_scale(active))


def page_about() -> None:
    page_head(
        "About the Project",
        "The project, its data, and the model behind the predictions.",
    )
    spec = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in MODEL_SPEC)
    feats = "".join(f"<div><b>{name}</b><span>{desc}</span></div>" for name, desc in FEATURES.items())
    html(
        f"""
        <div class="rows">
        <div class="row"><div role="heading" aria-level="2" class="h2">Project overview</div>
        <div><p><b>Project:</b> Machine Learning-Based Air Quality Classification System</p>
        <p><b>Objective:</b> To develop and evaluate a machine-learning model capable of classifying air quality into six AQI categories using pollutant measurements.</p>
        <p>In this application, a user enters nine measurements and the trained model returns a predicted AQI category with its confidence. It predicts a category only and does not calculate a numerical AQI value.</p></div></div>
        <div class="row"><div role="heading" aria-level="2" class="h2">Dataset</div>
        <div><p>The model was trained on historical air-quality observations from multiple Indian cities, labelled with one of six AQI categories.</p>
        <p>It has not been validated on air-quality data from other countries, so predictions for other regions should be treated with caution.</p></div></div>
        <div class="row"><div role="heading" aria-level="2" class="h2">Machine learning approach</div>
        <div><p>A Random Forest classifier predicts one of the six AQI categories from nine pollutant features chosen through feature selection. A saved imputer prepares the inputs before they reach the model.</p>
        <p>Balanced class weighting compensates for categories that occur less often in the data.</p></div></div>
        <div class="row"><div role="heading" aria-level="2" class="h2">Model information</div>
        <div><table class="spec">{spec}</table></div></div>
        <div class="row"><div role="heading" aria-level="2" class="h2">Input features</div>
        <div class="feats">{feats}</div></div>
        <div class="row"><div role="heading" aria-level="2" class="h2">AQI categories</div>{category_scale()}</div>
        </div>
        """
    )


def main() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    init_state()
    sidebar()
    if st.session_state.page == "About":
        page_about()
    else:
        page_home()


main()