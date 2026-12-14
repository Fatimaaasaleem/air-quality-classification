
import streamlit as st

from ui.constants import CATEGORIES


def html(markup: str) -> None:
    cleaned = "\n".join(
        line.strip()
        for line in markup.splitlines()
        if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


def page_head(title: str, lead: str, extra: str = "") -> None:
    html(
        f"""
        <div>
            <div class="kicker">Machine Learning-Based Prediction System</div>
            <div role="heading" aria-level="1" class="page-title">{title}</div>
            <p class="page-lead">{lead}</p>
            {extra}
        </div>
        """
    )


def category_scale(active: str | None = None) -> str:
    items = ""

    for name, (color, ink, description, _) in CATEGORIES.items():
        selected = "on" if name == active else ""

        items += (
            f'<div class="{selected}" '
            f'style="--c:{color};--ink2:{ink}">'
            f"<b>{name}</b>"
            f"<span>{description}</span>"
            "</div>"
        )

    return f'<div class="scale">{items}</div>'


def notice(kind: str, title: str, body: str) -> None:
    html(
        f'<div class="notice {kind}">'
        f"<b>{title}</b>{body}"
        "</div>"
    )


def section_heading(title: str, description: str = "") -> None:
    html(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-copy">{description}</div>'
    )
