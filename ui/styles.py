"""Dark dashboard styling and small reusable UI pieces."""
from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(135deg, #1B2336 0%, #141A28 60%, #0F2A33 100%);
       border: 1px solid #2A3142; border-radius: 16px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;}
.hero h1 {margin: 0 0 .3rem 0; font-size: 1.9rem;}
.hero p {margin: 0; color: #AEB6C8;}
.kpi {background: #161B26; border: 1px solid #2A3142; border-radius: 14px; padding: .9rem 1.1rem;}
.kpi .label {color: #8E98AE; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;}
.kpi .value {font-size: 1.75rem; font-weight: 700; color: #E6EAF2;}
.kpi .hint {color: #6F7A92; font-size: .75rem;}
.note {border-left: 4px solid #22D3EE; background: #141A28; padding: .7rem 1rem; border-radius: 6px; color: #C9D1E3;}
.warn {border-left: 4px solid #F59E0B; background: #1F1A10; padding: .7rem 1rem; border-radius: 6px; color: #F3D9A4;}
.result {background: #161B26; border: 1px solid #2A3142; border-radius: 16px; padding: 1.2rem 1.4rem; text-align:center;}
.result .big {font-size: 2.2rem; font-weight: 800; color: #22D3EE;}
.badge {display:inline-block; padding: .1rem .55rem; border-radius: 999px; background:#22304A; color:#9CC4FF; font-size:.75rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def kpi(label: str, value, hint: str = "") -> None:
    st.markdown(
        f'<div class="kpi"><div class="label">{html.escape(str(label))}</div>'
        f'<div class="value">{html.escape(str(value))}</div>'
        f'<div class="hint">{html.escape(str(hint))}</div></div>', unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    css = "warn" if warn else "note"
    st.markdown(f'<div class="{css}">{html.escape(text)}</div>', unsafe_allow_html=True)


def show_fig(fig) -> None:
    """Display a matplotlib figure and free its memory."""
    import matplotlib.pyplot as plt
    st.pyplot(fig)
    plt.close(fig)
