
import streamlit as st


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --forest: #234C3B;
    --forest-dark: #193B2E;
    --sage: #B9D1C2;
    --sage-light: #E8F0E9;
    --paper: #FFFFFF;
    --cream: #F6F7F2;
    --ink: #25332D;
    --muted: #738078;
    --line: #E4E9E3;
    --green: #3E8E5A;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--cream);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: var(--forest-dark);
    border-right: none;
}

[data-testid="stSidebar"] * {
    color: #F2F6F2;
}

/* Sidebar navigation */
[data-testid="stSidebar"] [data-testid="stButton"] button {
    border: 1px solid transparent;
    border-radius: 10px;
    text-align: left;
    justify-content: flex-start;
    min-height: 45px;
    font-weight: 600;
    transition: all .18s ease;
}

[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg, #3C7255, #315D49);
    border-color: #648B71;
    color: white;
    box-shadow: 0 3px 10px rgba(0, 0, 0, .16);
}

[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {
    background: rgba(255, 255, 255, .035);
    color: #E2ECE5;
}

[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    background: #416F54;
    border-color: #72947B;
    transform: translateX(2px);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 4px 30px;
}

.brand-mark {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: #315D49;
    display: flex;
    align-items: center;
    justify-content: center;
}

.brand-name {
    color: white;
    font-size: 1.05rem;
    font-weight: 800;
}

.brand-sub {
    color: #B9CDBF;
    font-size: .72rem;
    margin-top: 3px;
}

.main .block-container {
    max-width: 1450px;
    padding-top: 2.3rem;
    padding-bottom: 4rem;
}

.kicker {
    color: #63816D;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
    margin-bottom: .55rem;
}

.page-title {
    color: var(--forest-dark);
    font-size: clamp(1.8rem, 3vw, 2.5rem);
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -.045em;
}

.page-lead {
    color: var(--muted);
    font-size: .96rem;
    line-height: 1.65;
    max-width: 760px;
    margin-top: .65rem;
    margin-bottom: 1.8rem;
}

.section-title {
    color: var(--forest-dark);
    font-size: 1.1rem;
    font-weight: 700;
    margin: .2rem 0 .35rem;
}

.section-copy {
    color: var(--muted);
    font-size: .85rem;
    line-height: 1.6;
    margin-bottom: 1rem;
}

.panel {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 1.35rem;
    box-shadow: 0 3px 14px rgba(30, 60, 43, .035);
}

.panel-title {
    color: var(--forest-dark);
    font-size: 1rem;
    font-weight: 700;
    margin-bottom: .3rem;
}

.panel-subtitle {
    color: var(--muted);
    font-size: .8rem;
    line-height: 1.5;
    margin-bottom: 1rem;
}

.stTextInput label, .stNumberInput label, .stSelectbox label,
.stFileUploader label {
    color: var(--ink);
    font-weight: 600;
    font-size: .82rem;
}

.stNumberInput input {
    border-radius: 8px;
}

/* Global buttons */
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
    padding: .45rem 1.15rem;
    transition:
        background .18s ease,
        border-color .18s ease,
        box-shadow .18s ease,
        transform .18s ease;
}

/* Primary buttons */
.stButton button[kind="primary"],
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #315F46, #234C3B);
    color: #FFFFFF;
    border: 1px solid #234C3B;
    box-shadow: 0 3px 8px rgba(35, 76, 59, .18);
}

.stButton button[kind="primary"]:hover,
.stDownloadButton button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(135deg, #427A57, #315F46);
    color: #FFFFFF;
    border-color: #427A57;
    box-shadow: 0 5px 13px rgba(35, 76, 59, .24);
    transform: translateY(-2px);
}

/* Secondary buttons */
.stButton button[kind="secondary"] {
    background: #EDF3EE;
    color: var(--forest-dark);
    border: 1px solid #C9D9CC;
    box-shadow: 0 2px 5px rgba(35, 76, 59, .05);
}

.stButton button[kind="secondary"]:hover {
    background: #DDEAE0;
    color: var(--forest-dark);
    border-color: #9DBBA5;
    box-shadow: 0 4px 9px rgba(35, 76, 59, .10);
    transform: translateY(-1px);
}

/* Click feedback */
.stButton button:active,
.stDownloadButton button:active,
[data-testid="stFormSubmitButton"] button:active {
    transform: translateY(1px);
    box-shadow: 0 1px 3px rgba(35, 76, 59, .12);
}

/* Keyboard accessibility */
.stButton button:focus-visible,
.stDownloadButton button:focus-visible,
[data-testid="stFormSubmitButton"] button:focus-visible {
    outline: 3px solid #A8CDB0;
    outline-offset: 3px;
}

.result-card {
    background: white;
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 1.4rem;
    min-height: 210px;
}

.result-label {
    color: var(--muted);
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
}

.result-category {
    font-size: 2rem;
    font-weight: 800;
    margin: .55rem 0;
    letter-spacing: -.04em;
}

.result-description {
    color: #58665E;
    font-size: .86rem;
    line-height: 1.6;
}

.confidence-value {
    color: var(--forest-dark);
    font-size: 1.45rem;
    font-weight: 800;
}

.confidence-track {
    background: #E9EEE9;
    height: 9px;
    border-radius: 99px;
    overflow: hidden;
    margin: .55rem 0;
}

.confidence-fill {
    height: 100%;
    border-radius: 99px;
}

.notice {
    border-radius: 10px;
    padding: .9rem 1rem;
    margin: .8rem 0;
    font-size: .83rem;
    line-height: 1.55;
}

.notice b {
    display: block;
    margin-bottom: .2rem;
}

.notice.info {
    background: #EDF3EF;
    border: 1px solid #D6E4D9;
    color: #345442;
}

.notice.warning {
    background: #FFF5E5;
    border: 1px solid #F0DEB8;
    color: #775B20;
}

.notice.error {
    background: #FCEDEC;
    border: 1px solid #F0D1CE;
    color: #8A3932;
}

.scale {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: .55rem;
    margin: 1rem 0;
}

.scale > div {
    background: white;
    border: 1px solid var(--line);
    border-top: 4px solid var(--c);
    border-radius: 9px;
    padding: .7rem .6rem;
    opacity: .75;
}

.scale > div.on {
    border-color: var(--c);
    background: #F8FAF7;
    opacity: 1;
    box-shadow: 0 2px 10px rgba(30, 60, 43, .08);
}

.scale b {
    display: block;
    color: var(--ink2);
    font-size: .78rem;
    margin-bottom: .3rem;
}

.scale span {
    display: block;
    color: var(--muted);
    font-size: .68rem;
    line-height: 1.4;
}

.rule {
    border: none;
    border-top: 1px solid var(--line);
    margin: 2rem 0 1.4rem;
}

.metric-card {
    background: white;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 1rem;
}

.metric-label {
    color: var(--muted);
    font-size: .73rem;
    font-weight: 600;
}

.metric-value {
    color: var(--forest-dark);
    font-size: 1.55rem;
    font-weight: 800;
    margin-top: .25rem;
}

.assessment {
    border: 1px solid var(--line);
    border-left: 4px solid var(--assessment-color);
    background: var(--paper);
    border-radius: 10px;
    padding: 1.4rem 1.5rem;
    margin: .8rem 0 1rem;
}

.assessment-kicker {
    color: var(--muted);
    font-size: .8rem;
    font-weight: 600;
}

.assessment-category {
    color: var(--assessment-color);
    font-size: 1.8rem;
    font-weight: 700;
    margin: .2rem 0 .5rem;
}

.assessment-copy {
    color: #3B4448;
    font-size: .92rem;
    line-height: 1.6;
}

.dist-row {
    display: grid;
    grid-template-columns: 110px 1fr 88px;
    gap: .8rem;
    align-items: center;
    margin: .65rem 0;
}

.dist-name {
    font-size: .84rem;
    font-weight: 600;
}

.dist-track {
    height: 9px;
    background: #ECEDE8;
    border-radius: 99px;
    overflow: hidden;
}

.dist-fill {
    height: 100%;
    border-radius: 99px;
}

.dist-value {
    text-align: right;
    color: var(--muted);
    font-size: .8rem;
    font-variant-numeric: tabular-nums;
}

@media (max-width: 900px) {
    .scale {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
}

@media (max-width: 640px) {
    .main .block-container {
        padding: 1.2rem 1rem 3rem;
    }

    .scale {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .dist-row {
        grid-template-columns: 85px 1fr 65px;
        gap: .4rem;
    }

    .assessment {
        padding: 1rem;
    }
}
"""


def apply_styles() -> None:
    st.markdown(
        f"<style>{CSS}</style>",
        unsafe_allow_html=True,
    )
