
"""Machine Learning-Based Air Quality Classification System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui.styles import apply_styles
from ui.pages.home import page_home
from ui.pages.about import page_about


def init_state() -> None:
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("result", None)


def go(page: str) -> None:
    st.session_state.page = page


def sidebar() -> None:
    logo = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="#B9D1C2" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
        '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>'
    )

    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand">
                <div class="brand-mark">{logo}</div>
                <div>
                    <div class="brand-name">Air Quality</div>
                    <div class="brand-sub">Classification System</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for page, label, icon in (
            ("Home", "Home", ":material/home:"),
            ("About", "About the Project", ":material/info:"),
        ):
            st.button(
                label,
                key=f"nav_{page.lower()}",
                icon=icon,
                width="stretch",
                on_click=go,
                args=(page,),
                type=(
                    "primary"
                    if st.session_state.page == page
                    else "secondary"
                ),
            )


def main() -> None:
    st.set_page_config(
        page_title="Air Quality Classification",
        page_icon=":material/eco:",
        layout="wide",
        initial_sidebar_state="auto",
    )

    apply_styles()
    init_state()
    sidebar()

    if st.session_state.page == "About":
        page_about()
    else:
        page_home()


if __name__ == "__main__":
    main()
