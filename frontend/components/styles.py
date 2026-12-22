"""Green-and-white agricultural CSS theme for the Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

AGRICULTURAL_CSS = """
<style>
    .stApp {
        background-color: #F7FAF7;
        color: #1B3A1E;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #D5E8D6;
    }

    .agri-hero {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 65%, #43A047 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(27, 94, 32, 0.12);
    }

    .agri-hero h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.4rem 0;
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.25;
    }

    .agri-hero p {
        color: #E8F5E9;
        margin: 0;
        font-size: 0.98rem;
        line-height: 1.45;
    }

    .agri-card {
        background-color: #FFFFFF;
        border: 1px solid #D5E8D6;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 6px rgba(27, 94, 32, 0.04);
    }

    .agri-card h3, .agri-card h4 {
        color: #1B5E20;
        margin-top: 0;
        margin-bottom: 0.4rem;
    }

    .status-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.15rem 0;
    }

    .status-pill--ok {
        background-color: #E8F5E9;
        color: #1B5E20;
        border: 1px solid #A5D6A7;
    }

    .status-pill--warn {
        background-color: #FFF8E1;
        color: #8D6E00;
        border: 1px solid #FFE082;
    }

    .status-pill--err {
        background-color: #FFEBEE;
        color: #B71C1C;
        border: 1px solid #EF9A9A;
    }

    .citation-card {
        background-color: #FFFFFF;
        border-left: 4px solid #2E7D32;
        border-top: 1px solid #DCEBDC;
        border-right: 1px solid #DCEBDC;
        border-bottom: 1px solid #DCEBDC;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }

    .answer-box {
        background-color: #FFFFFF;
        border: 1px solid #A5D6A7;
        border-left: 5px solid #1B5E20;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        line-height: 1.6;
    }

    @media (max-width: 768px) {
        .agri-hero h1 {
            font-size: 1.35rem;
        }
        .agri-hero {
            padding: 1.1rem 1.15rem;
        }
    }
</style>
"""


def inject_theme() -> None:
    """Inject custom green-and-white agricultural CSS."""
    st.markdown(AGRICULTURAL_CSS, unsafe_allow_html=True)


def status_pill(label: str, state: str) -> str:
    """Return HTML badge string where state is ``ok``, ``warn``, or ``err``."""
    css_class = {
        "ok": "status-pill--ok",
        "warn": "status-pill--warn",
        "err": "status-pill--err",
    }.get(state, "status-pill--warn")
    return f'<span class="status-pill {css_class}">{label}</span>'
