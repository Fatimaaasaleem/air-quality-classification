
from __future__ import annotations

import math
import streamlit as st

from src.models.predict import predict

st.set_page_config(
    page_title="Air Quality Classification System",
    page_icon=":material/air:",
    layout="wide",
    initial_sidebar_state="auto",
)

# =============================================================================
# CONFIGURATION
# =============================================================================

FEATURES = {
    "pm25": ("PM2.5", "Fine particles up to 2.5 micrometres across."),
    "pm10": ("PM10", "Inhalable particles up to 10 micrometres across."),
    "no2": ("NO2", "Nitrogen dioxide."),
    "nox": ("NOx", "Combined nitrogen oxides."),
    "nh3": ("NH3", "Ammonia."),
    "co": ("CO", "Carbon monoxide."),
    "so2": ("SO2", "Sulphur dioxide."),
    "o3": ("O3", "Ground-level ozone."),
    "benzene": ("Benzene", "A volatile organic compound."),
}

UNITS = {}

GROUPS = [
    ("Particulate matter", "Airborne solid and liquid particles.", ["pm25", "pm10"]),
    ("Nitrogen compounds", "Gases formed mainly by combustion and agriculture.", ["no2", "nox", "nh3"]),
    ("Other pollutants", "Additional gases and organic compounds.", ["co", "so2", "o3", "benzene"]),
]

CATEGORIES = {
    "Good": (
        "#2E9E5B", "#1E7F46",
        "Air quality is satisfactory and poses little or no health risk.",
        "Air quality is good. Outdoor activity is fine for everyone.",
    ),
    "Satisfactory": (
        "#8CC63F", "#5E8F1A",
        "Acceptable air quality. Very sensitive people may notice minor discomfort.",
        "Air quality is acceptable. Unusually sensitive people may notice minor breathing discomfort.",
    ),
    "Moderate": (
        "#F2C200", "#9A7400",
        "People with lung or heart conditions, children and older adults may feel discomfort.",
        "Sensitive groups should limit prolonged outdoor exertion.",
    ),
    "Poor": (
        "#F28C28", "#C2620A",
        "Most people may feel breathing discomfort after prolonged exposure.",
        "Prolonged exposure can cause breathing discomfort. Reduce time spent outdoors.",
    ),
    "Very Poor": (
        "#E0443E", "#C0312B",
        "Prolonged exposure can lead to respiratory illness in the general population.",
        "Prolonged exposure may cause respiratory illness. Avoid outdoor exertion.",
    ),
    "Severe": (
        "#8E1B1B", "#8E1B1B",
        "Affects healthy people and seriously harms those with existing conditions.",
        "Air quality is hazardous. Stay indoors where possible and avoid outdoor exertion.",
    ),
}

FEATURE_KEYS = list(FEATURES)
WIDGET_PREFIX = "in_"


# =============================================================================
# MODEL INTEGRATION
# =============================================================================

def predict_air_quality(values: dict[str, float]) -> dict:
    """Connect the UI inputs to the frozen nine-feature prediction pipeline."""

    column_mapping = {
        "pm25": "PM2.5",
        "pm10": "PM10",
        "no2": "NO2",
        "nox": "NOx",
        "nh3": "NH3",
        "co": "CO",
        "so2": "SO2",
        "o3": "O3",
        "benzene": "Benzene",
    }

    input_data = {
        column_mapping[key]: values[key]
        for key in FEATURE_KEYS
    }

    import pandas as pd

    df = pd.DataFrame(
        [input_data],
        columns=[
            "PM2.5", "PM10", "NO2", "NOx",
            "NH3", "CO", "SO2", "O3", "Benzene",
        ],
    )

    output = predict(df)

    category = str(output.iloc[0]["Predicted AQI Category"])
    confidence = float(output.iloc[0]["Prediction Confidence"])

    return {
        "category": category,
        "confidence": confidence,
    }


# =============================================================================
# STYLES
# =============================================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --navy: #101C2C;
  --navy-2: #17263A;
  --bg: #F4F7FA;
  --card: #FFFFFF;
  --teal: #16A6A1;
  --teal-dark: #108582;
  --teal-soft: #DDF4F1;
  --ink: #172B40;
  --muted: #718096;
  --line: #E3EAF0;
  --shadow: 0 1px 2px rgba(23,43,64,.04), 0 4px 14px rgba(23,43,64,.05);
}

html, body, [class*="st-"], .stApp, button, input {
  font-family: 'Inter', sans-serif;
}

.stApp { background: var(--bg); color: var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="stDecoration"], #MainMenu, footer {
  display: none !important;
}

.block-container {
  max-width: 1180px;
  padding: 2.4rem 2.4rem 4.5rem;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 { color: var(--ink); }

[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
  gap: 1.5rem !important;
}

/* Sidebar */

section[data-testid="stSidebar"] {
  background: var(--navy);
  width: 252px !important;
  min-width: 252px !important;
}

section[data-testid="stSidebar"] > div { background: var(--navy); }
[data-testid="stSidebarHeader"] { display: none; }
[data-testid="stSidebarContent"] { padding: 0; }
[data-testid="stSidebarUserContent"] { padding: 1.6rem 1rem 1rem; }

.brand {
  display: flex;
  align-items: center;
  gap: .7rem;
  padding: .2rem .5rem 1.6rem;
}

.brand-mark {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  display: grid;
  place-items: center;
  background: rgba(22,166,161,.14);
  border: 1px solid rgba(22,166,161,.35);
}

.brand-name {
  color: white;
  font-weight: 800;
  font-size: .95rem;
  letter-spacing: .1em;
}

.brand-sub {
  color: #7F93A9;
  font-size: .56rem;
  letter-spacing: .1em;
  margin-top: .3rem;
}

[class*="st-key-nav_"] { margin-bottom: -.55rem; }

[class*="st-key-nav_"] button {
  width: 100%;
  justify-content: flex-start;
  background: transparent;
  border: 1px solid transparent;
  border-radius: 10px;
  padding: .62rem .85rem;
  color: #A9B8C9;
}

[class*="st-key-nav_"] button:hover {
  background: rgba(255,255,255,.05);
  color: white;
}

[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] {
  background: rgba(22,166,161,.16);
  color: #4FD8D2;
  border-color: rgba(22,166,161,.28);
}

.side-card {
  position: fixed;
  left: 1rem;
  bottom: 1.2rem;
  width: 220px;
  background: var(--navy-2);
  border: 1px solid rgba(255,255,255,.06);
  border-radius: 14px;
  padding: .95rem 1rem;
}

.side-card b { color: white; font-size: .84rem; }
.side-card span { color: #7F93A9; font-size: .76rem; display: block; }
.side-card i {
  display: block;
  width: 26px;
  height: 3px;
  background: var(--teal);
  margin-bottom: .65rem;
}

@media (max-height: 560px) {
  .side-card { display: none; }
}

/* Hero */

.hero {
  position: relative;
  overflow: hidden;
  border-radius: 16px;
  background: var(--teal-soft);
  border: 1px solid #C6E9E5;
  padding: 3.1rem 3rem;
  min-height: 250px;
}

.hero-text { position: relative; z-index: 1; max-width: 520px; }

.eyebrow {
  color: var(--teal-dark);
  font-size: .72rem;
  font-weight: 700;
  letter-spacing: .16em;
}

.hero h1 {
  font-size: 2.9rem;
  font-weight: 800;
  line-height: 1.08;
  color: var(--ink);
  margin: .75rem 0 1rem;
}

.hero p {
  color: #3F566B;
  font-size: 1.05rem;
  line-height: 1.6;
}

.hero-art {
  position: absolute;
  right: -10px;
  top: 0;
  height: 100%;
  width: 58%;
}

@media (max-width: 900px) {
  .hero { padding: 2.2rem 1.6rem; }
  .hero-art { opacity: .35; width: 100%; }
}

/* Information cards */

.info-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
}

.info-card {
  background: white;
  border: 1px solid var(--line);
  border-radius: 14px;
  box-shadow: var(--shadow);
  padding: 1.15rem 1.3rem;
}

.info-card .t {
  color: var(--muted);
  font-size: .68rem;
  font-weight: 700;
  letter-spacing: .14em;
}

.info-card .v {
  color: var(--ink);
  font-size: 1.5rem;
  font-weight: 700;
  margin: .35rem 0 .15rem;
}

.info-card .d { color: var(--muted); font-size: .86rem; }

/* Input panel */

.st-key-input_panel {
  background: white;
  border: 1px solid var(--line);
  border-radius: 16px;
  box-shadow: var(--shadow);
  padding: 2rem;
  gap: 1rem;
}

.panel-title {
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--ink);
}

.panel-desc {
  color: var(--muted);
  font-size: .95rem;
}

.grp {
  display: flex;
  align-items: baseline;
  gap: .75rem;
  flex-wrap: wrap;
}

.grp b { font-size: .95rem; color: var(--ink); }
.grp span { color: var(--muted); font-size: .84rem; }

.grp-div {
  border: 0;
  border-top: 1px solid var(--line);
}

[data-testid="stNumberInput"] label p {
  font-size: .84rem;
  font-weight: 600;
  color: var(--ink);
}

[data-testid="stNumberInputContainer"] {
  border-radius: 10px;
  background: white;
  border: 1px solid #D5DEE8;
}

[data-testid="stNumberInputContainer"]:focus-within {
  border-color: var(--teal);
  box-shadow: 0 0 0 3px rgba(22,166,161,.16);
}

/* Buttons */

.st-key-predict_btn { margin-top: .7rem; }

.st-key-predict_btn button {
  width: 100%;
  min-height: 3.3rem;
  border-radius: 12px;
  border: 0;
  background: var(--teal);
  color: white;
  box-shadow: 0 6px 16px rgba(22,166,161,.28);
}

.st-key-predict_btn button:hover {
  background: var(--teal-dark);
  color: white;
}

.st-key-reset_btn button {
  border-radius: 10px;
  background: white;
  border: 1px solid var(--line);
  color: var(--ink);
}

/* Notices */

.notice {
  border-radius: 12px;
  padding: .9rem 1.1rem;
  font-size: .92rem;
  line-height: 1.5;
  border: 1px solid;
}

.notice b { display: block; margin-bottom: .15rem; }

.notice.err {
  background: #FDF1F1;
  border-color: #F3C9C7;
  color: #8A2A26;
}

.notice.warn {
  background: #FFF8E6;
  border-color: #F1DFA6;
  color: #7A5B00;
}

.notice.info {
  background: #EEF6FB;
  border-color: #CFE3F0;
  color: #25506E;
}

/* Result */

.result {
  --c: #16A6A1;
  --ink2: #108582;
  position: relative;
  overflow: hidden;
  background: white;
  border: 1px solid var(--line);
  border-radius: 16px;
  box-shadow: var(--shadow);
  padding: 2rem 2.2rem 2rem 2.6rem;
}

.result::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 8px;
  background: var(--c);
}

.result .kicker {
  color: var(--muted);
  font-size: .72rem;
  font-weight: 700;
  letter-spacing: .16em;
}

.result .lbl { color: var(--muted); margin-top: .9rem; }

.result .cat {
  color: var(--ink2);
  font-size: 3.3rem;
  font-weight: 800;
  margin: .15rem 0 1.1rem;
  text-transform: uppercase;
}

.result .msg {
  color: #3F566B;
  font-size: 1.02rem;
  line-height: 1.6;
  margin-top: 1.1rem;
}

.conf { max-width: 460px; }

.conf-row {
  display: flex;
  justify-content: space-between;
  font-size: .86rem;
  color: var(--muted);
  margin-bottom: .45rem;
}

.conf-row b { color: var(--ink); font-size: 1.05rem; }

.bar {
  height: 10px;
  border-radius: 99px;
  background: #EAF0F5;
  overflow: hidden;
}

.bar > i {
  display: block;
  height: 100%;
  border-radius: 99px;
  background: var(--c);
}

/* Category cards */

.sec-head { margin: 1.4rem 0 0; }

.sec-head h2 {
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--ink);
}

.sec-head p { color: var(--muted); font-size: .95rem; }

.cat-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
}

.cat-card {
  --c: #16A6A1;
  --ink2: #108582;
  background: white;
  border: 1px solid var(--line);
  border-radius: 14px;
  box-shadow: var(--shadow);
  padding: 1.25rem 1.3rem;
  position: relative;
  overflow: hidden;
}

.cat-card::before {
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  top: 0;
  height: 5px;
  background: var(--c);
}

.cat-card.on { border-color: var(--c); }

.cat-card h3 {
  font-size: 1.1rem;
  color: var(--ink2);
  margin-top: .35rem;
}

.cat-card p {
  color: var(--muted);
  font-size: .9rem;
  line-height: 1.55;
}

/* About page */

.card {
  background: white;
  border: 1px solid var(--line);
  border-radius: 16px;
  box-shadow: var(--shadow);
  padding: 1.8rem 2rem;
}

.card h2 { font-size: 1.25rem; margin-bottom: .6rem; }

.card p {
  color: #3F566B;
  font-size: 1rem;
  line-height: 1.7;
}

.page-title {
  font-size: 2.1rem;
  font-weight: 800;
  color: var(--ink);
  margin: .45rem 0 .5rem;
}

.page-lead { color: var(--muted); font-size: 1.02rem; }

.kv-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1rem;
}

.kv {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: .95rem 1.1rem;
}

.kv .k { color: var(--muted); font-size: .68rem; font-weight: 700; }
.kv .v { color: var(--ink); font-size: .98rem; font-weight: 600; }

.steps {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1.6rem;
}

.step {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 1.3rem;
}

.step .n {
  display: inline-grid;
  place-items: center;
  width: 2.2rem;
  height: 2.2rem;
  border-radius: 50%;
  background: var(--teal);
  color: white;
  font-weight: 700;
}

.step h3 { font-size: .8rem; margin: .85rem 0 .35rem; }
.step p { color: var(--muted); font-size: .93rem; }

.feat-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: .8rem 1.2rem;
}

.feat {
  display: flex;
  gap: .9rem;
  padding: .85rem 1rem;
  border: 1px solid var(--line);
  border-radius: 12px;
}

.feat b { min-width: 4.6rem; color: var(--teal-dark); }
.feat span { color: #3F566B; font-size: .9rem; }

.stack { display: flex; flex-direction: column; gap: 1.25rem; margin-top: 1.5rem; }

@media (max-width: 980px) {
  .cat-grid { grid-template-columns: repeat(2, 1fr); }
}

@media (max-width: 760px) {
  .info-grid, .steps, .feat-grid { grid-template-columns: 1fr; }
  .kv-grid { grid-template-columns: repeat(2, 1fr); }
  .result .cat { font-size: 2.4rem; }
}

@media (max-width: 640px) {
  .block-container { padding: 1.4rem 1rem 3rem; }
  .page-title { font-size: 1.7rem; }
}
"""


# =============================================================================
# HTML HELPERS
# =============================================================================

def html(markup: str) -> None:
    cleaned = "\n".join(
        line.strip()
        for line in markup.splitlines()
        if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


LOGO_SVG = """
<svg width="22" height="22" viewBox="0 0 24 24"
fill="none" stroke="#16A6A1" stroke-width="2"
stroke-linecap="round" stroke-linejoin="round">
<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/>
<path d="M9.6 4.6A2 2 0 1 1 11 8H2"/>
<path d="M12.6 19.4A2 2 0 1 0 14 16H2"/>
</svg>
"""

HERO_ART = """
<svg class="hero-art" viewBox="0 0 520 260"
preserveAspectRatio="xMaxYMid slice" fill="none">
<g stroke="#16A6A1" stroke-linecap="round" opacity=".4">
<path d="M0 70 C90 30 150 110 250 70 S420 20 520 60" stroke-width="2"/>
<path d="M0 110 C100 70 160 150 270 110 S430 62 520 100" stroke-width="2.5"/>
<path d="M0 150 C110 110 170 190 290 150 S440 104 520 140" stroke-width="3"/>
<path d="M0 190 C100 156 180 224 300 188 S450 146 520 180" stroke-width="2"/>
</g>
<g fill="#16A6A1" opacity=".4">
<circle cx="330" cy="62" r="5"/>
<circle cx="392" cy="96" r="3"/>
<circle cx="448" cy="58" r="7"/>
<circle cx="372" cy="150" r="4"/>
<circle cx="470" cy="136" r="3"/>
<circle cx="426" cy="188" r="6"/>
</g>
</svg>
"""


# =============================================================================
# STATE
# =============================================================================

def init_state() -> None:
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("result", None)


def go(page: str) -> None:
    st.session_state.page = page


def reset_form() -> None:
    for key in FEATURE_KEYS:
        st.session_state[WIDGET_PREFIX + key] = None
    st.session_state.result = None


def snapshot() -> tuple:
    return tuple(
        st.session_state.get(WIDGET_PREFIX + key)
        for key in FEATURE_KEYS
    )


def is_valid_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def label_for(key: str) -> str:
    name = FEATURES[key][0]
    unit = UNITS.get(key)
    return f"{name} ({unit})" if unit else name


# =============================================================================
# SIDEBAR
# =============================================================================

def sidebar() -> None:
    with st.sidebar:
        html(
            f"""
            <div class="brand">
                <div class="brand-mark">{LOGO_SVG}</div>
                <div>
                    <div class="brand-name">AIR QUALITY</div>
                    <div class="brand-sub">CLASSIFICATION SYSTEM</div>
                </div>
            </div>
            """
        )

        for page, icon in (
            ("Home", ":material/home:"),
            ("About", ":material/info:"),
        ):
            st.button(
                page,
                key=f"nav_{page.lower()}",
                icon=icon,
                type="primary" if st.session_state.page == page else "secondary",
                width="stretch",
                on_click=go,
                args=(page,),
            )

        html(
            """
            <div class="side-card">
                <i></i>
                <b>Machine Learning Powered</b>
                <span>Air Quality Prediction</span>
            </div>
            """
        )


# =============================================================================
# UI COMPONENTS
# =============================================================================

def section_head(title: str, sub: str = "") -> None:
    sub_html = f"<p>{sub}</p>" if sub else ""
    html(f'<div class="sec-head"><h2>{title}</h2>{sub_html}</div>')


def hero() -> None:
    html(
        f"""
        <div class="hero">
            {HERO_ART}
            <div class="hero-text">
                <div class="eyebrow">AIR QUALITY INTELLIGENCE</div>
                <h1>Understand the air around you.</h1>
                <p>Enter atmospheric pollutant measurements and use machine learning to classify air quality.</p>
            </div>
        </div>
        """
    )


def info_cards() -> None:
    cards = [
        ("MODEL", "Random Forest", "Machine learning classification"),
        ("INPUT FEATURES", "9", "Atmospheric pollutant measurements"),
        ("PREDICTION", "Real-time", "Instant classification results"),
    ]

    inner = "".join(
        f"""
        <div class="info-card">
            <div class="t">{title}</div>
            <div class="v">{value}</div>
            <div class="d">{description}</div>
        </div>
        """
        for title, value, description in cards
    )

    html(f'<div class="info-grid">{inner}</div>')


def notice(kind: str, title: str, body: str) -> None:
    html(
        f'<div class="notice {kind}">'
        f'<b>{title}</b>{body}</div>'
    )


def collect_and_validate() -> tuple[dict | None, str | None]:
    values = {}
    missing = []
    invalid = []

    for key in FEATURE_KEYS:
        raw = st.session_state.get(WIDGET_PREFIX + key)
        name = FEATURES[key][0]

        if raw is None:
            missing.append(name)
        elif not is_valid_number(raw):
            invalid.append(name)
        else:
            values[key] = float(raw)

    problems = []

    if missing:
        problems.append("Enter a value for: " + ", ".join(missing) + ".")

    if invalid:
        problems.append(
            "Values must be zero or greater for: "
            + ", ".join(invalid) + "."
        )

    if problems:
        return None, " ".join(problems)

    return values, None


# =============================================================================
# INPUT PANEL
# =============================================================================

def input_panel() -> None:
    with st.container(key="input_panel"):
        html(
            """
            <div>
                <h2 class="panel-title">Pollutant Measurements</h2>
                <p class="panel-desc">
                    Provide the measured pollutant concentrations
                    to generate an air-quality prediction.
                </p>
            </div>
            """
        )

        for group_index, (title, description, keys) in enumerate(GROUPS):
            if group_index:
                html('<hr class="grp-div">')

            html(
                f'<div class="grp"><b>{title}</b>'
                f'<span>{description}</span></div>'
            )

            cols = st.columns(4)

            for col, key in zip(cols, keys):
                with col:
                    st.number_input(
                        label_for(key),
                        key=WIDGET_PREFIX + key,
                        value=None,
                        step=0.1,
                        format="%.2f",
                        placeholder="0.00",
                        help=FEATURES[key][1],
                    )

        clicked = st.button(
            "PREDICT AIR QUALITY",
            key="predict_btn",
            type="primary",
            width="stretch",
        )

        live_bad = [
            FEATURES[key][0]
            for key in FEATURE_KEYS
            if (
                st.session_state.get(WIDGET_PREFIX + key) is not None
                and not is_valid_number(
                    st.session_state.get(WIDGET_PREFIX + key)
                )
            )
        ]

        if clicked:
            values, error = collect_and_validate()

            if error:
                st.session_state.result = None
                notice("warn", "Check your measurements", error)

            else:
                try:
                    output = predict_air_quality(values)

                    category = output.get("category")
                    confidence = output.get("confidence")

                    if category not in CATEGORIES:
                        raise ValueError(
                            f"Unrecognised predicted category: {category!r}"
                        )

                    if confidence is not None:
                        if not (
                            isinstance(confidence, (int, float))
                            and math.isfinite(confidence)
                            and 0 <= confidence <= 1
                        ):
                            confidence = None

                    st.session_state.result = {
                        "category": category,
                        "confidence": confidence,
                        "inputs": snapshot(),
                    }

                except Exception as exc:
                    st.session_state.result = None
                    notice(
                        "err",
                        "Prediction failed",
                        f"{type(exc).__name__}: {exc}",
                    )

        elif live_bad:
            notice(
                "warn",
                "Invalid measurement",
                "Values must be zero or greater: "
                + ", ".join(live_bad)
                + ".",
            )


# =============================================================================
# RESULT PANEL
# =============================================================================

def get_result() -> dict | None:
    result = st.session_state.get("result")

    if result and result.get("inputs") != snapshot():
        st.session_state.result = None
        return None

    return result


def result_panel() -> None:
    result = get_result()

    if not result:
        return

    accent, ink, _, message = CATEGORIES[result["category"]]
    confidence = result["confidence"]

    confidence_html = ""

    if confidence is not None:
        percentage = confidence * 100

        confidence_html = (
            '<div class="conf">'
            '<div class="conf-row">'
            '<span>Prediction confidence</span>'
            f'<b>{percentage:.1f}%</b>'
            '</div>'
            '<div class="bar">'
            f'<i style="width:{percentage:.1f}%"></i>'
            '</div>'
            '</div>'
        )

    html(
        f"""
        <div class="result" style="--c:{accent};--ink2:{ink}">
            <div class="kicker">YOUR PREDICTION</div>
            <div class="lbl">Predicted Air Quality Category</div>
            <div class="cat">{result["category"]}</div>
            {confidence_html}
            <p class="msg">{message}</p>
        </div>
        """
    )

    st.button(
        "Make Another Prediction",
        key="reset_btn",
        icon=":material/refresh:",
        on_click=reset_form,
    )


# =============================================================================
# CATEGORY REFERENCE
# =============================================================================

def category_reference() -> None:
    section_head(
        "Understanding Air Quality Categories",
        "The six categories the model can predict, from least to most severe.",
    )

    result = get_result()
    active = result["category"] if result else None

    cards = "".join(
        f"""
        <div class="cat-card{' on' if name == active else ''}"
             style="--c:{color};--ink2:{ink}">
            <h3>{name}</h3>
            <p>{description}</p>
        </div>
        """
        for name, (color, ink, description, _) in CATEGORIES.items()
    )

    html(f'<div class="cat-grid">{cards}</div>')


# =============================================================================
# PAGES
# =============================================================================

def page_home() -> None:
    hero()
    info_cards()
    input_panel()
    result_panel()
    category_reference()


def page_about() -> None:
    html(
        """
        <div class="eyebrow">ABOUT THE PROJECT</div>
        <h1 class="page-title">
            Machine learning for air-quality classification
        </h1>
        <p class="page-lead">
            A university internship project that predicts an air-quality
            category from pollutant measurements.
        </p>
        """
    )

    steps = [
        ("01", "INPUT", "User enters nine pollutant measurements."),
        ("02", "PROCESSING", "The saved median imputer prepares the input."),
        ("03", "PREDICTION", "The trained Random Forest predicts the AQI category."),
    ]

    steps_html = "".join(
        f"""
        <div class="step">
            <span class="n">{number}</span>
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """
        for number, title, description in steps
    )

    model_info = [
        ("ALGORITHM", "Random Forest Classifier"),
        ("TASK", "Multi-class classification"),
        ("INPUT", "Nine pollutant features"),
        ("OUTPUT", "Predicted AQI category"),
    ]

    kv_html = "".join(
        f"""
        <div class="kv">
            <div class="k">{key}</div>
            <div class="v">{value}</div>
        </div>
        """
        for key, value in model_info
    )

    features_html = "".join(
        f"""
        <div class="feat">
            <b>{name}</b>
            <span>{description}</span>
        </div>
        """
        for name, description in FEATURES.values()
    )

    html(
        f"""
        <div class="stack">

            <div class="card">
                <h2>Project Overview</h2>
                <p>
                    This application uses machine learning to classify
                    air quality based on nine pollutant measurements.
                    The trained model returns the corresponding
                    air-quality category.
                </p>
            </div>

            <div class="card">
                <h2>Project Objective</h2>
                <p>
                    The project investigates machine learning-based
                    air-quality classification and its ability to
                    generalize across geographical locations and
                    time periods.
                </p>
            </div>

            <div class="card">
                <h2>Model Information</h2>
                <div class="kv-grid">{kv_html}</div>
            </div>

            <div class="card">
                <h2>How It Works</h2>
                <div class="steps">{steps_html}</div>
            </div>

            <div class="card">
                <h2>Input Features</h2>
                <div class="feat-grid">{features_html}</div>
            </div>

        </div>
        """
    )


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    st.markdown(
        f"<style>{CSS}</style>",
        unsafe_allow_html=True,
    )

    init_state()
    sidebar()

    if st.session_state.page == "About":
        page_about()
    else:
        page_home()


main()
