import base64
import html
import os
import tempfile
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from deribit_analyzer import (
    calculate_max_pain,
    estimate_net_gex_regime,
    get_btc_index_price,
    get_options_chain,
)

# ---------------------------------------------------------------------------
# Page Config & Assets
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BANNER_PATH = os.path.join(BASE_DIR, "assets", "banner.jpg")
SEAL_BADGE_PATH = os.path.join(BASE_DIR, "assets", "seal_badge.jpg")

st.set_page_config(
    page_title="BTC 24h Liquidity & Options Radar",
    page_icon=SEAL_BADGE_PATH if os.path.exists(SEAL_BADGE_PATH) else "📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Helpers & Cached Loaders
# ---------------------------------------------------------------------------
def render_html(markup: str) -> None:
    """Render HTML safely without accidental Markdown code-block indentation."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_asset_b64(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@st.cache_data(ttl=30, show_spinner=False)
def fetch_market_data():
    """Cache live spot & options chain briefly so Y-axis tweaks feel instant."""
    spot = get_btc_index_price()
    df_options = get_options_chain()
    return spot, df_options


# ---------------------------------------------------------------------------
# Institutional Dark Terminal CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://googleapis.com');

:root {
    --bg: #0A0D12;
    --surface: #11161F;
    --surface-2: #161D28;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.15);
    --text: #F1F5F9;
    --text-muted: #94A3B8;
    --text-dim: #5B6678;
    --bull: #10B981;
    --bull-bg: rgba(16, 185, 129, 0.10);
    --bear: #EF4444;
    --bear-bg: rgba(239, 68, 68, 0.10);
    --amber: #F59E0B;
    --amber-bg: rgba(245, 158, 11, 0.10);
    --spot: #38BDF8;
    --spot-bg: rgba(56, 189, 248, 0.10);
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
}

html, body, [class*="css"], .stApp {
    font-family: var(--font-sans);
    background-color: var(--bg);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.2rem !important;
}

div[data-testid="stToolbar"] {
    opacity: 0.45;
    transition: opacity 0.15s ease;
}
div[data-testid="stToolbar"]:hover {
    opacity: 1;
}

.block-container {
    max-width: 1260px !important;
    padding-top: 1.1rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 1.4rem !important;
    padding-right: 1.4rem !important;
}

footer, #MainMenu { visibility: hidden; }
a.header-anchor { display: none !important; }

/* Hero Cover Banner */
.hero-banner {
    position: relative;
    width: 100%;
    height: 240px;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid var(--border-strong);
    background-color: #0E131D;
    background-size: auto 115%;
    background-repeat: no-repeat;
    background-position: right 32%;
    margin-bottom: 1.15rem;
    transition: height 0.25s ease;
}

.hero-banner.compact {
    height: 175px;
    margin-bottom: 0.95rem;
}

.hero-scrim {
    position: absolute;
    inset: 0;
    background:
        linear-gradient(90deg, rgba(10, 13, 18, 1.0) 0%, rgba(10, 13, 18, 0.96) 44%, rgba(10, 13, 18, 0.72) 64%, rgba(10, 13, 18, 0.25) 100%),
        linear-gradient(180deg, rgba(10, 13, 18, 0.05) 0%, rgba(10, 13, 18, 0.55) 100%);
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    padding: 1.45rem 1.7rem;
}

.hero-banner.compact .hero-scrim {
    padding: 1.05rem 1.45rem;
}

.hero-eyebrow {
    font-family: var(--font-mono);
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--amber);
    margin-bottom: 0.35rem;
}

.hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 0.35rem 0;
    line-height: 1.15;
}

.hero-banner.compact .hero-title {
    font-size: 1.35rem;
}

.hero-sub {
    font-size: 0.86rem;
    color: var(--text-muted);
    max-width: 680px;
    line-height: 1.45;
    margin: 0 0 0.75rem 0;
}

.hero-banner.compact .hero-sub {
    display: none;
}

.hero-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.meta-chip {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-muted);
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.20rem 0.55rem;
}

/* Radio & Input Controls */
div[data-testid="stRadio"] label {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 7px !important;
    padding: 0.25rem 0.65rem !important;
}
div[data-testid="stRadio"] label:has(input:checked) {
    background: #1C2432 !important;
    border-color: var(--border-strong) !important;
}
div[data-testid="stRadio"] label p {
    font-family: var(--font-mono) !important;
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    color: var(--text-muted) !important;
}
div[data-testid="stRadio"] label:has(input:checked) p {
    color: var(--text) !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}

/* Section Labels */
.section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.5rem;
    margin: 0.35rem 0 0.65rem 0;
}
.section-label {
    font-family: var(--font-mono);
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--text-muted);
}
.section-hint {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-dim);
}

/* Cards & Metrics */
.panel-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 1.05rem 1.15rem;
    margin-bottom: 0.85rem;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-bottom: 0.9rem;
}
@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}

.kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 0.9rem 1.05rem;
}
.kpi-title {
    font-family: var(--font-mono);
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-dim);
    margin-bottom: 0.3rem;
}
.kpi-val {
    font-family: var(--font-mono);
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--text);
}
.kpi-sub {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    margin-top: 0.25rem;
    color: var(--text-muted);
}

/* Signal Verdict Banner */
.verdict-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-left-width: 4px;
    border-radius: 11px;
    padding: 1.05rem 1.25rem;
    margin: 0.65rem 0 1.0rem 0;
}
.verdict-title {
    font-family: var(--font-mono);
    font-size: 0.92rem;
    font-weight: 700;
    margin: 0 0 0.25rem 0;
}
.verdict-desc {
    font-size: 0.83rem;
    color: var(--text-muted);
    margin: 0;
    line-height: 1.45;
}

/* Gauges & Distance Bars */
.gauge-wrap { margin-top: 0.45rem; }
.gauge-track {
    position: relative;
    height: 6px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    overflow: hidden;
}
.gauge-center {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: rgba(255, 255, 255, 0.35);
}
.gauge-fill {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 4px;
}
.gauge-scale {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.62rem;
    color: var(--text-dim);
    margin-top: 0.2rem;
}

.dist-track {
    width: 100%;
    height: 5px;
    background: rgba(255, 255, 255, 0.07);
    border-radius: 3px;
    margin: 0.35rem 0 0.55rem 0;
    overflow: hidden;
}
.dist-fill {
    height: 100%;
    border-radius: 3px;
}

/* Onboarding Steps Grid */
.steps-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.85rem;
    margin: 0.75rem 0 1.05rem 0;
}
@media (max-width: 850px) {
    .steps-grid { grid-template-columns: 1fr; }
}
.step-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 0.95rem 1.05rem;
}
.step-num {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--amber);
    letter-spacing: 0.08em;
    margin-bottom: 0.35rem;
}
.step-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text);
    margin: 0 0 0.25rem 0;
}
.step-desc {
    font-size: 0.80rem;
    color: var(--text-muted);
    line-height: 1.45;
    margin: 0;
}

/* Confluence Matrix Table */
.matrix-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.81rem;
}
.matrix-table th {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-dim);
    text-align: left;

             

        
          
