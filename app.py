import base64
import html
import os
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

from deribit_analyzer import (
    calculate_max_pain,
    estimate_net_gex_regime,
    get_btc_index_price,
    get_options_chain,
)

# ---------------------------------------------------------------------------
# Paths & Page Config
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BANNER_PATH = os.path.join(BASE_DIR, "assets", "banner.jpg")
SEAL_BADGE_PATH = os.path.join(BASE_DIR, "assets", "seal_badge.jpg")
COINGLASS_BTC_URL = "https://www.coinglass.com/LiquidationHeatMap/BTC"

st.set_page_config(
    page_title="BTC 24h Liquidity & Options Radar",
    page_icon=SEAL_BADGE_PATH if os.path.exists(SEAL_BADGE_PATH) else "🦭",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Helpers & Cached Data Loaders (origin/main logic preserved intact)
# ---------------------------------------------------------------------------
def render_html(markup: str) -> None:
    """Render HTML cleanly without accidental Markdown code-block indentation."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_img_b64(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@st.cache_data(ttl=30, show_spinner=False)
def load_live_market():
    return get_btc_index_price(), get_options_chain()


@st.cache_data(ttl=60, show_spinner=False)
def get_session_and_rvol(symbol: str = "BTCUSDT") -> dict:
    """Preserved verbatim from origin/main (Kraken 1h OHLC RVOL + session weight)."""
    now_utc = datetime.now(timezone.utc)
    weekday, hour, minute = now_utc.weekday(), now_utc.hour, now_utc.minute
    is_weekend = (weekday == 5) or (weekday == 6 and hour < 22)
    if is_weekend:
        session, session_weight = "Weekend (Low Liquidity)", 0.55
    elif 13 <= hour < 21:
        session, session_weight = "NY / CME Session (High Liquidity)", 1.25
    elif 8 <= hour < 13:
        session, session_weight = "London Session (Moderate)", 1.0
    else:
        session, session_weight = "Asia / Off-Hours (Range-Prone)", 0.8

    url = "https://" + "api." + "kraken" + ".com/0/public/OHLC"
    params = {"pair": "XBTUSD", "interval": 60}
    try:
        res = requests.get(url, params=params, timeout=5).json()["result"]["XXBTZUSD"]
        projected_vol = float(res[-1][6]) / max(minute / 60.0, 0.15)
        same_hour_vols = [
            float(res[i][6]) for i in range(len(res) - 25, max(len(res) - 337, -1), -24)
        ]
        avg_vol = sum(same_hour_vols) / len(same_hour_vols)
        rvol = round(projected_vol / avg_vol, 2) if avg_vol > 0 else 1.0
    except Exception:
        rvol = 1.0

    conviction_factor = round(min(max(session_weight * (rvol ** 0.5), 0.35), 1.45), 2)
    return {
        "session": session,
        "rvol": rvol,
        "conviction_factor": conviction_factor,
        "is_weekend": is_weekend,
    }


def fmt_expiry_label(exp_str: str) -> str:
    try:
        if exp_str.isdigit() and len(exp_str) == 6:
            return datetime.strptime(exp_str, "%y%m%d").strftime("%d %b %Y")
        return datetime.strptime(exp_str, "%d%b%y").strftime("%d %b %Y")
    except Exception:
        return str(exp_str)


def compute_hours_to_expiry(exp_str: str, now_utc: datetime) -> float:
    """Hours until 08:00 UTC on selected_exp; falls back to next 08:00 UTC."""
    try:
        if exp_str.isdigit() and len(exp_str) == 6:
            exp_dt = datetime.strptime(exp_str, "%y%m%d")
        else:
            exp_dt = datetime.strptime(exp_str, "%d%b%y")
        exp_utc = exp_dt.replace(hour=8, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
        hours = (exp_utc - now_utc).total_seconds() / 3600.0
        if hours > 0:
            return hours
    except Exception:
        pass
    next_expiry_utc = now_utc.replace(hour=8, minute=0, second=0, microsecond=0)
    if now_utc >= next_expiry_utc:
        next_expiry_utc += timedelta(days=1)
    return (next_expiry_utc - now_utc).total_seconds() / 3600.0


def build_scenario_items(
    spot,
    mp_daily,
    hours_to_expiry,
    adj_imb,
    gex_score,
    near_top,
    near_bot,
    top_wall,
    bot_wall,
    top_call_strike,
    top_put_strike,
    ctx,
):
    """Same scenario logic as origin/main build_practical_summary, returned as structured cards."""
    items = []

    if ctx["is_weekend"] or ctx["rvol"] < 0.75:
        liq = (
            f"<strong>{html.escape(ctx['session'])} · RVOL {ctx['rvol']:.2f}x</strong> — "
            "Low institutional volume; sharp moves tend to be short liquidity sweeps without follow-through."
        )
        liq_cls = "txt-amber"
    elif ctx["rvol"] >= 1.2:
        liq = (
            f"<strong>{html.escape(ctx['session'])} · RVOL {ctx['rvol']:.2f}x</strong> — "
            "Above-average volume; strong fuel available to target deeper liquidity pools."
        )
        liq_cls = "txt-bull"
    else:
        liq = (
            f"<strong>{html.escape(ctx['session'])} · RVOL {ctx['rvol']:.2f}x</strong> — "
            "Standard liquidity; key technical levels and nearby walls are likely to be respected."
        )
        liq_cls = "txt-spot"
    items.append(("Liquidity Context", liq_cls, liq))

    mp_dist = (mp_daily - spot) / spot
    if adj_imb <= -0.06 and near_bot:
        mag = (
            f"Adjusted bearish pull (<code>{adj_imb:+.2f}</code>). Nearest magnet sits below at "
            f"<strong>${near_bot:,.0f}</strong> (<code>{(near_bot - spot)/spot:+.2%}</code>), aligned with "
            f"<strong>Max Pain at ${mp_daily:,.0f}</strong> ({mp_dist:+.2%}, {hours_to_expiry:.1f}h)."
        )
        mag_cls = "txt-bear"
    elif adj_imb >= 0.06 and near_top:
        mag = (
            f"Adjusted bullish pull (<code>{adj_imb:+.2f}</code>). Nearest magnet sits above at "
            f"<strong>${near_top:,.0f}</strong> (<code>{(near_top - spot)/spot:+.2%}</code>), while "
            f"<strong>Max Pain sits at ${mp_daily:,.0f}</strong> ({mp_dist:+.2%})."
        )
        mag_cls = "txt-bull"
    else:
        mag = (
            f"Directional balance (<code>{adj_imb:+.2f}</code>). No strong liquidation skew; "
            f"<strong>Max Pain at ${mp_daily:,.0f}</strong> ({mp_dist:+.2%}) acts as the primary anchor."
        )
        mag_cls = "txt-spot"
    items.append(("Immediate Magnet", mag_cls, mag))

    conf = []
    if bot_wall and top_put_strike and abs(bot_wall - top_put_strike) / spot <= 0.008:
        conf.append(
            f"Strong support at <strong>${bot_wall:,.0f}</strong> "
            f"(confluence with Put OI wall at ${top_put_strike:,.0f})"
        )
    elif bot_wall:
        conf.append(f"Major downside wall at <strong>${bot_wall:,.0f}</strong>")
    if top_wall and top_call_strike and abs(top_wall - top_call_strike) / spot <= 0.008:
        conf.append(
            f"Strong resistance at <strong>${top_wall:,.0f}</strong> "
            f"(confluence with Call OI wall at ${top_call_strike:,.0f})"
        )
    elif top_wall:
        conf.append(f"Major upside wall at <strong>${top_wall:,.0f}</strong>")
    walls_txt = " &middot; ".join(conf) if conf else "No dominant wall detected inside the calibrated bounds."
    items.append(("Key Walls & Confluence", "txt-amber", walls_txt))

    if gex_score >= 0:
        r_low = f"${near_bot:,.0f}" if near_bot else f"${mp_daily:,.0f}"
        r_high = f"${near_top:,.0f}" if near_top else f"${spot * 1.015:,.0f}"
        plan = (
            f"<strong>Positive Gamma (+GEX)</strong> dampens breakouts. Avoid chasing fast candles; "
            f"favor mean-reversion bounces within <strong>{r_low} – {r_high}</strong>."
        )
        plan_cls = "txt-amber"
    else:
        plan = (
            "<strong>Negative Gamma (-GEX)</strong> amplifies volatility. If price breaks nearby targets "
            "with volume, dealer hedging accelerates the move toward Major Walls."
        )
        plan_cls = "txt-bear"
    items.append(("Suggested Plan", plan_cls, plan))

    return items


# ---------------------------------------------------------------------------
# Dark Institutional Terminal CSS + Seamless 64-bit Seal Hero Banner
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --bg: #0A0D12;
    --surface: #11161E;
    --surface-elev: #161C26;
    --well: #0D1117;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.14);
    --text: #EEF2F6;
    --text-muted: #8B96A8;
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
div[data-testid="stToolbar"] { opacity: 0.45; }
div[data-testid="stToolbar"]:hover { opacity: 1; }
footer, #MainMenu { visibility: hidden; }
a.header-anchor { display: none !important; }

.block-container {
    max-width: 1260px !important;
    padding: 1.1rem 1.4rem 2.4rem 1.4rem !important;
}

/* Seamless 64-bit Seal Hero Banner */
.hero-banner {
    position: relative;
    width: 100%;
    height: 315px;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid var(--border);
    background-color: #0A0D12;
    margin-bottom: 1.0rem;
}
.hero-banner.compact {
    height: 190px;
    margin-bottom: 0.85rem;
}
.hero-art {
    position: absolute;
    top: 0;
    right: 0;
    height: 100%;
    width: auto;
    max-width: 72%;
    object-fit: cover;
    object-position: right center;
    pointer-events: none;
    user-select: none;
    -webkit-mask-image: linear-gradient(to right, transparent 0%, rgba(0,0,0,0.35) 14%, rgba(0,0,0,0.85) 28%, black 42%, black 100%);
    mask-image: linear-gradient(to right, transparent 0%, rgba(0,0,0,0.35) 14%, rgba(0,0,0,0.85) 28%, black 42%, black 100%);
}
.hero-banner.compact .hero-art {
    height: 122%;
    top: -11%;
    -webkit-mask-image: linear-gradient(to right, transparent 0%, rgba(0,0,0,0.40) 16%, black 38%, black 100%);
    mask-image: linear-gradient(to right, transparent 0%, rgba(0,0,0,0.40) 16%, black 38%, black 100%);
}
.hero-scrim {
    position: relative;
    z-index: 2;
    height: 100%;
    box-sizing: border-box;
    background:
        linear-gradient(90deg, rgba(10,13,18,0.88) 0%, rgba(10,13,18,0.45) 38%, rgba(10,13,18,0.0) 56%),
        linear-gradient(180deg, rgba(10,13,18,0.0) 0%, rgba(10,13,18,0.0) 68%, rgba(10,13,18,0.46) 100%);
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    padding: 1.4rem 1.7rem;
}
.hero-banner.compact .hero-scrim { padding: 1.0rem 1.4rem; }
.hero-eyebrow {
    font-family: var(--font-mono);
    font-size: 0.70rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--amber);
    margin-bottom: 0.34rem;
    font-weight: 600;
}
.hero-title {
    font-size: 1.82rem;
    font-weight: 700;
    line-height: 1.14;
    letter-spacing: -0.025em;
    color: #F4F7FA;
    margin: 0;
}
.hero-banner.compact .hero-title { font-size: 1.38rem; }
.hero-sub {
    font-size: 0.88rem;
    line-height: 1.45;
    color: #C2CBD8;
    max-width: 530px;
    margin: 0.4rem 0 0 0;
}
.hero-banner.compact .hero-sub { font-size: 0.80rem; margin-top: 0.24rem; }
.hero-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.72rem;
}
.hero-banner.compact .hero-meta-row { margin-top: 0.42rem; }
.meta-chip {
    font-family: var(--font-mono);
    font-size: 0.67rem;
    font-weight: 500;
    color: #CBD5E1;
    background: rgba(10, 13, 18, 0.76);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 6px;
    padding: 0.22rem 0.55rem;
    backdrop-filter: blur(6px);
}

/* Quick-Access CoinGlass Bar */
.source-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 0.68rem 0.95rem;
    margin-bottom: 0.75rem;
}
.source-info {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.80rem;
    color: #CBD5E1;
}
.source-tag {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--amber);
    background: var(--amber-bg);
    border-radius: 5px;
    padding: 0.18rem 0.48rem;
}
.source-hint {
    font-family: var(--font-mono);
    font-size: 0.70rem;
    color: var(--text-muted);
}
.coinglass-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    font-family: var(--font-mono);
    font-size: 0.73rem;
    font-weight: 600;
    text-decoration: none !important;
    color: #06130E !important;
    background: var(--bull);
    border-radius: 7px;
    padding: 0.42rem 0.85rem;
    transition: opacity 0.15s ease, transform 0.12s ease;
    white-space: nowrap;
}
.coinglass-btn:hover { opacity: 0.90; transform: translateY(-1px); }

/* Uploader & Controls */
div[data-testid="stFileUploader"] {
    background: var(--surface);
    border: 1px dashed rgba(255, 255, 255, 0.16);
    border-radius: 12px;
    padding: 0.7rem 1rem 0.8rem 1rem;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
div[data-testid="stFileUploader"]:hover {
    border-color: rgba(56, 189, 248, 0.45);
    background: var(--surface-elev);
}
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
    padding: 0.45rem 0.4rem !important;
}
div[data-testid="stFileUploader"] label p,
div[data-testid="stNumberInput"] label p,
div[data-testid="stSelectbox"] label p {
    font-family: var(--font-mono) !important;
    font-size: 0.69rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted) !important;
}
div[data-testid="stFileUploaderDropzone"] button {
    background: #1B2330 !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text) !important;
    border-radius: 7px !important;
    font-size: 0.80rem !important;
    font-weight: 500 !important;
}
div[data-testid="stNumberInput"] input {
    background: var(--well) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.90rem !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums;
}
div[data-testid="stSelectbox"] > div > div {
    background: var(--well) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.84rem !important;
}

/* Segmented Radio */
div[data-testid="stRadio"] > div {
    display: flex;
    flex-direction: row !important;
    gap: 0.3rem;
    background: var(--well);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.2rem;
    width: fit-content;
}
div[data-testid="stRadio"] label {
    border-radius: 6px;
    padding: 0.26rem 0.68rem !important;
    margin: 0 !important;
}
div[data-testid="stRadio"] label:has(input:checked) { background: #1C2432 !important; }
div[data-testid="stRadio"] label p {
    font-family: var(--font-mono) !important;
    font-size: 0.71rem !important;
    color: var(--text-muted) !important;
}
div[data-testid="stRadio"] label:has(input:checked) p { color: var(--text) !important; }

/* Section Headers */
.section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.5rem;
    margin: 0.15rem 0 0.6rem 0;
}
.section-label {
    font-family: var(--font-mono);
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--text-muted);
}
.section-hint {
    font-family: var(--font-mono);
    font-size: 0.67rem;
    color: var(--text-dim);
}

/* Verdict Banner */
.verdict-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.9rem;
    border-radius: 11px;
    padding: 0.95rem 1.2rem;
    border: 1px solid var(--border);
    border-left-width: 3px;
    margin: 0.8rem 0 0.9rem 0;
}
.verdict-card.bull { background: linear-gradient(90deg, rgba(16,185,129,0.11) 0%, rgba(17,22,30,0.96) 55%); border-left-color: var(--bull); }
.verdict-card.bear { background: linear-gradient(90deg, rgba(239,68,68,0.11) 0%, rgba(17,22,30,0.96) 55%); border-left-color: var(--bear); }
.verdict-card.amber { background: linear-gradient(90deg, rgba(245,158,11,0.11) 0%, rgba(17,22,30,0.96) 55%); border-left-color: var(--amber); }
.verdict-card.neutral { background: linear-gradient(90deg, rgba(56,189,248,0.10) 0%, rgba(17,22,30,0.96) 55%); border-left-color: var(--spot); }
.verdict-kicker { font-family: var(--font-mono); font-size: 0.65rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 600; margin-bottom: 0.18rem; }
.verdict-title { font-size: 1.06rem; font-weight: 700; letter-spacing: -0.015em; color: var(--text); margin: 0; }
.verdict-desc { font-size: 0.83rem; color: #B4BECE; margin: 0.2rem 0 0 0; line-height: 1.4; }
.verdict-pills { display: flex; gap: 0.42rem; flex-wrap: wrap; }
.v-pill {
    font-family: var(--font-mono);
    font-size: 0.71rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    background: var(--well);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 0.32rem 0.62rem;
    color: var(--text);
}

/* KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.72rem;
    margin-bottom: 0.95rem;
}
@media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 0.9rem 1.02rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 110px;
}
.kpi-top { display: flex; align-items: center; justify-content: space-between; gap: 0.35rem; }
.kpi-label { font-family: var(--font-mono); font-size: 0.66rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); }
.kpi-tag { font-family: var(--font-mono); font-size: 0.63rem; color: var(--text-dim); }
.kpi-val { font-family: var(--font-mono); font-size: 1.34rem; font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -0.025em; color: var(--text); margin: 0.32rem 0 0.2rem 0; }
.kpi-sub { font-family: var(--font-mono); font-size: 0.70rem; font-variant-numeric: tabular-nums; color: var(--text-muted); }

.txt-bull { color: var(--bull); }
.txt-bear { color: var(--bear); }
.txt-amber { color: var(--amber); }
.txt-spot { color: var(--spot); }

/* Gauges & Distance Bars */
.gauge-wrap { margin-top: 0.35rem; }
.gauge-track { position: relative; height: 6px; background: #1C2330; border-radius: 99px; overflow: hidden; }
.gauge-center { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: rgba(255,255,255,0.25); z-index: 2; }
.gauge-fill { position: absolute; top: 0; bottom: 0; border-radius: 99px; }
.gauge-scale { display: flex; justify-content: space-between; font-family: var(--font-mono); font-size: 0.61rem; color: var(--text-dim); margin-top: 0.2rem; }
.dist-track { height: 4px; width: 100%; background: #1A212E; border-radius: 99px; overflow: hidden; margin: 0.1rem 0 0.28rem 0; }
.dist-fill { height: 100%; border-radius: 99px; }

/* Panels & Scenario Grid */
.panel-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.95rem 1.08rem;
    margin-bottom: 0.82rem;
}
.scenario-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.68rem;
}
@media (max-width: 820px) { .scenario-grid { grid-template-columns: 1fr; } }
.scenario-item {
    background: var(--well);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 0.72rem 0.85rem;
}
.scenario-kicker {
    font-family: var(--font-mono);
    font-size: 0.64rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    margin-bottom: 0.28rem;
}
.scenario-body {
    font-size: 0.80rem;
    color: #CBD5E1;
    line-height: 1.45;
    margin: 0;
}
.scenario-body code {
    font-family: var(--font-mono);
    font-size: 0.73rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.04rem 0.3rem;
    color: var(--text);
}

/* Calibration Status Bar */
.calib-summary {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    background: var(--well);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.48rem 0.75rem;
    min-height: 40px;
    box-sizing: border-box;
    font-family: var(--font-mono);
    font-size: 0.69rem;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
}

/* Targets */
.target-group { padding: 0.58rem 0; }
.target-group + .target-group { border-top: 1px solid var(--border); }
.target-head { display: flex; align-items: center; justify-content: space-between; font-family: var(--font-mono); font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.4rem; }
.target-row { display: flex; align-items: center; justify-content: space-between; gap: 0.55rem; padding: 0.28rem 0; }
.target-name { font-size: 0.79rem; color: var(--text-muted); }
.target-price-wrap { display: flex; align-items: baseline; gap: 0.48rem; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.target-price { font-size: 0.90rem; font-weight: 600; color: var(--text); }
.target-pct { font-size: 0.71rem; font-weight: 500; min-width: 56px; text-align: right; }

/* Image & Legend */
div[data-testid="stImage"] img { border-radius: 10px !important; border: 1px solid var(--border) !important; }
.legend-row { display: flex; flex-wrap: wrap; gap: 0.8rem; margin-top: 0.52rem; font-family: var(--font-mono); font-size: 0.67rem; color: var(--text-muted); }
.legend-item { display: inline-flex; align-items: center; gap: 0.34rem; }
.legend-swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }

/* Code Log */
div[data-testid="stCode"] pre {
    background: var(--well) !important;
    border: 1px solid var(--border) !important;
    border-radius: 9px !important;
    font-family: var(--font-mono) !important;
    font-size: 0.69rem !important;
    color: #CBD5E1 !important;
    padding: 0.76rem 0.92rem !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
}

/* Landing Guide & Matrix */
.steps-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.72rem;
    margin: 0.95rem 0 0.92rem 0;
}
@media (max-width: 820px) { .steps-grid { grid-template-columns: 1fr; } }
.step-card { background: var(--surface); border: 1px solid var(--border); border-radius: 11px; padding: 0.92rem 1.02rem; }
.step-num { font-family: var(--font-mono); font-size: 0.67rem; font-weight: 600; color: var(--amber); letter-spacing: 0.08em; margin-bottom: 0.32rem; }
.step-title { font-size: 0.90rem; font-weight: 600; color: var(--text); margin: 0 0 0.24rem 0; }
.step-desc { font-size: 0.79rem; color: var(--text-muted); line-height: 1.45; margin: 0; }

.matrix-table { width: 100%; border-collapse: collapse; font-size: 0.80rem; }
.matrix-table th {
    font-family: var(--font-mono);
    font-size: 0.67rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-dim);
    text-align: left;
    padding: 0.52rem 0.68rem;
    border: none;
    border-bottom: 1px solid var(--border-strong);
}
.matrix-table td {
    padding: 0.58rem 0.68rem;
    border: none;
    border-bottom: 1px solid var(--border);
    color: #CBD5E1;
    vertical-align: top;
}
.matrix-table tr:last-child td { border-bottom: none; }
.matrix-table td code {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    background: var(--well);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.06rem 0.34rem;
    color: var(--text);
}
.badge-sm { display: inline-block; font-family: var(--font-mono); font-size: 0.67rem; font-weight: 600; border-radius: 5px; padding: 0.13rem 0.42rem; }
.badge-bull { color: var(--bull); background: var(--bull-bg); }
.badge-bear { color: var(--bear); background: var(--bear-bg); }
.badge-amber { color: var(--amber); background: var(--amber-bg); }
.badge-spot { color: var(--spot); background: var(--spot-bg); }

/* Footer + Seal Badge */
.app-footer {
    margin-top: 1.35rem;
    padding-top: 0.82rem;
    border-top: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    font-size: 0.72rem;
    color: var(--text-dim);
}
.footer-brand { display: inline-flex; align-items: center; gap: 0.55rem; }
.seal-avatar {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    object-fit: cover;
    border: 1px solid rgba(245, 158, 11, 0.38);
    flex-shrink: 0;
}
</style>
"""
render_html(CUSTOM_CSS)


# ---------------------------------------------------------------------------
# Visualization Builders (zero extra pip dependencies)
# ---------------------------------------------------------------------------
def price_to_y(price: float, price_top: float, price_bottom: float, height: int) -> int:
    frac = (price_top - price) / (price_top - price_bottom)
    return int(round(frac * (height - 1)))


def draw_dashed_line(img, y: int, x0: int, x1: int, color, thickness=1, dash=8, gap=6):
    x = x0
    while x < x1:
        end_x = min(x + dash, x1)
        cv2.line(img, (x, y), (end_x, y), color, thickness, cv2.LINE_AA)
        x += dash + gap


def render_annotated_heatmap(
    img_bgr: np.ndarray,
    price_top: float,
    price_bottom: float,
    spot: float,
    mp_daily: float,
    near_top,
    near_bot,
    top_wall,
    bot_wall,
    top_call_strike,
    top_put_strike,
    intensity_profile: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Draw liquidity levels, Max Pain, OI wall confluence, ±6% zone, and CV profile strip."""
    h, w, _ = img_bgr.shape
    chart_end_x = int(w * 0.88)
    slice_start_x = int(chart_end_x * 0.65)

    scale = 900.0 / w if w < 900 else 1.0
    canvas_w = int(round(w * scale))
    canvas_h = int(round(h * scale))
    base = cv2.resize(img_bgr, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
    chart_end_s = int(round(chart_end_x * scale))
    slice_start_s = int(round(slice_start_x * scale))

    # Translucent ±6% band across the analyzed 35% recent slice
    y_plus6 = max(0, min(canvas_h - 1, price_to_y(spot * 1.06, price_top, price_bottom, canvas_h)))
    y_minus6 = max(0, min(canvas_h - 1, price_to_y(spot * 0.94, price_top, price_bottom, canvas_h)))
    if y_minus6 > y_plus6:
        overlay = base.copy()
        cv2.rectangle(overlay, (slice_start_s, y_plus6), (chart_end_s, y_minus6), (248, 189, 56), -1)
        cv2.addWeighted(overlay, 0.05, base, 0.95, 0, base)
        for yy in range(0, canvas_h, 14):
            cv2.line(base, (slice_start_s, yy), (slice_start_s, min(yy + 7, canvas_h - 1)), (160, 175, 195), 1, cv2.LINE_AA)

    COL_SPOT = (248, 189, 56)     # #38BDF8
    COL_MP = (11, 158, 245)       # #F59E0B
    COL_BULL = (129, 185, 16)     # #10B981
    COL_BEAR = (68, 68, 239)      # #EF4444
    COL_WALL_UP = (120, 155, 80)
    COL_WALL_DN = (95, 95, 180)
    COL_CALL = (165, 225, 110)
    COL_PUT = (145, 130, 245)

    markers = [
        {"price": spot, "label": f"SPOT ${spot:,.0f}", "color": COL_SPOT, "style": "solid"},
        {"price": mp_daily, "label": f"MAX PAIN ${mp_daily:,.0f}", "color": COL_MP, "style": "dashed"},
    ]
    if near_top is not None:
        markers.append({"price": near_top, "label": f"NEAR UP ${near_top:,.0f}", "color": COL_BULL, "style": "solid"})
    if near_bot is not None:
        markers.append({"price": near_bot, "label": f"NEAR DN ${near_bot:,.0f}", "color": COL_BEAR, "style": "solid"})
    if top_wall is not None and (near_top is None or abs(top_wall - near_top) / spot > 0.008):
        markers.append({"price": top_wall, "label": f"WALL UP ${top_wall:,.0f}", "color": COL_WALL_UP, "style": "dotted"})
    if bot_wall is not None and (near_bot is None or abs(bot_wall - near_bot) / spot > 0.008):
        markers.append({"price": bot_wall, "label": f"WALL DN ${bot_wall:,.0f}", "color": COL_WALL_DN, "style": "dotted"})
    if top_call_strike is not None and all(abs(top_call_strike - m["price"]) / spot > 0.007 for m in markers):
        markers.append({"price": top_call_strike, "label": f"CALL OI ${top_call_strike:,.0f}", "color": COL_CALL, "style": "dotted"})
    if top_put_strike is not None and all(abs(top_put_strike - m["price"]) / spot > 0.007 for m in markers):
        markers.append({"price": top_put_strike, "label": f"PUT OI ${top_put_strike:,.0f}", "color": COL_PUT, "style": "dotted"})

    visible = []
    for m in markers:
        if price_bottom <= m["price"] <= price_top:
            y = price_to_y(m["price"], price_top, price_bottom, canvas_h)
            m["y"] = y
            if m["style"] == "solid":
                cv2.line(base, (0, y), (chart_end_s, y), (10, 13, 18), 4, cv2.LINE_AA)
                cv2.line(base, (0, y), (chart_end_s, y), m["color"], 2, cv2.LINE_AA)
            elif m["style"] == "dashed":
                draw_dashed_line(base, y, 0, chart_end_s, (10, 13, 18), 4, dash=10, gap=6)
                draw_dashed_line(base, y, 0, chart_end_s, m["color"], 2, dash=10, gap=6)
            else:
                draw_dashed_line(base, y, 0, chart_end_s, (10, 13, 18), 3, dash=4, gap=5)
                draw_dashed_line(base, y, 0, chart_end_s, m["color"], 1, dash=4, gap=5)
            visible.append(m)

    # Vertical label collision avoidance
    visible.sort(key=lambda x: x["y"])
    min_gap = 26
    placed = []
    for m in visible:
        ly = max(16, min(canvas_h - 16, m["y"]))
        for py in placed:
            if abs(ly - py) < min_gap:
                ly = py + min_gap
        ly = min(canvas_h - 16, ly)
        placed.append(ly)
        m["ly"] = ly

    font = cv2.FONT_HERSHEY_SIMPLEX
    for m in visible:
        text = m["label"]
        (tw, th), _ = cv2.getTextSize(text, font, 0.42, 1)
        px2 = chart_end_s - 6
        px1 = px2 - tw - 14
        py1 = m["ly"] - th // 2 - 5
        py2 = m["ly"] + th // 2 + 5
        cv2.rectangle(base, (px1, py1), (px2, py2), (18, 13, 10), -1)
        cv2.rectangle(base, (px1, py1), (px2, py2), (65, 58, 48), 1, cv2.LINE_AA)
        cv2.rectangle(base, (px1, py1), (px1 + 3, py2), m["color"], -1)
        cv2.putText(base, text, (px1 + 8, m["ly"] + th // 2 - 1), font, 0.42, (242, 240, 236), 1, cv2.LINE_AA)

    # Right-hand CV Intensity Profile strip
    strip_w = 88
    strip = np.full((canvas_h, strip_w, 3), (23, 17, 13), dtype=np.uint8)
    cv2.line(strip, (0, 0), (0, canvas_h - 1), (45, 38, 30), 1)
    prof = np.interp(
        np.linspace(0, len(intensity_profile) - 1, canvas_h),
        np.arange(len(intensity_profile)),
        intensity_profile,
    )
    p_min, p_max = float(np.min(prof)), float(np.max(prof))
    denom = (p_max - p_min) if (p_max - p_min) > 1e-6 else 1.0
    norm = (prof - p_min) / denom
    thresh_norm = max(0.0, min(1.0, (threshold - p_min) / denom))
    tx = int(8 + thresh_norm * (strip_w - 18))

    spot_y = price_to_y(spot, price_top, price_bottom, canvas_h)
    for yy in range(26, canvas_h, 2):
        bx = int(8 + norm[yy] * (strip_w - 18))
        bar_col = (COL_BULL if yy < spot_y else COL_BEAR) if prof[yy] >= threshold else (72, 62, 52)
        cv2.line(strip, (8, yy), (bx, yy), bar_col, 1)
    for yy in range(26, canvas_h, 10):
        cv2.line(strip, (tx, yy), (tx, min(yy + 5, canvas_h - 1)), (160, 175, 195), 1)
    cv2.putText(strip, "CV PROFILE", (10, 16), font, 0.34, (175, 165, 150), 1, cv2.LINE_AA)

    combined = np.hstack([base, strip])
    return cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)


def build_oi_svg(sub_oi: pd.DataFrame, spot: float, mp_daily: float) -> str:
    """Crisp inline SVG Call vs Put Open Interest distribution around Spot (±10%)."""
    if sub_oi.empty:
        return "<div style='color:#5B6678;font-size:0.8rem;padding:1rem 0;'>No open interest rows inside ±10% of spot.</div>"

    pivot = sub_oi.pivot_table(index="strike", columns="type", values="oi", aggfunc="sum", fill_value=0.0)
    for col in ("C", "P"):
        if col not in pivot.columns:
            pivot[col] = 0.0
    pivot = pivot.sort_index()

    if len(pivot) > 18:
        pivot["dist"] = np.abs(pivot.index.to_numpy(dtype=float) - spot)
        pivot = pivot.nsmallest(18, "dist").sort_index().drop(columns=["dist"])

    strikes = pivot.index.tolist()
    calls = pivot["C"].tolist()
    puts = pivot["P"].tolist()
    max_oi = max(max(calls, default=0), max(puts, default=0), 1.0)

    W, H = 440, 214
    pad_l, pad_r, pad_t, pad_b = 34, 10, 22, 34
    plot_w, plot_h = W - pad_l - pad_r, H - pad_t - pad_b
    n = len(strikes)
    slot_w = plot_w / max(n, 1)
    bar_w = max(3.0, min(11.0, slot_w * 0.36))
    base_y = pad_t + plot_h

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;overflow:visible;" xmlns="http://www.w3.org/2000/svg">']
    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = pad_t + plot_h * (1.0 - frac)
        val = max_oi * frac
        lbl = f"{val/1000:.1f}k" if val >= 1000 else f"{val:.0f}"
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{W - pad_r}" y2="{gy:.1f}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#5B6678" font-family="JetBrains Mono, monospace" font-size="8.5">{lbl}</text>')
    parts.append(f'<line x1="{pad_l}" y1="{base_y:.1f}" x2="{W - pad_r}" y2="{base_y:.1f}" stroke="rgba(255,255,255,0.14)" stroke-width="1"/>')

    def strike_to_x(val: float):
        if len(strikes) == 1:
            return pad_l + plot_w / 2
        s_min, s_max = strikes[0], strikes[-1]
        if s_max <= s_min or val < s_min or val > s_max:
            return None
        return pad_l + ((val - s_min) / (s_max - s_min)) * (plot_w - slot_w) + slot_w / 2

    label_step = max(1, (n + 5) // 6)
    for i, s in enumerate(strikes):
        cx = pad_l + i * slot_w + slot_w / 2
        c_h = (calls[i] / max_oi) * plot_h
        p_h = (puts[i] / max_oi) * plot_h
        parts.append(
            f'<rect x="{cx - bar_w - 0.8:.1f}" y="{base_y - c_h:.1f}" width="{bar_w:.1f}" height="{max(c_h, 0.5):.1f}" rx="1.5" fill="#10B981" fill-opacity="0.82">'
            f'<title>Strike ${s:,.0f} · Calls OI: {calls[i]:,.1f}</title></rect>'
        )
        parts.append(
            f'<rect x="{cx + 0.8:.1f}" y="{base_y - p_h:.1f}" width="{bar_w:.1f}" height="{max(p_h, 0.5):.1f}" rx="1.5" fill="#EF4444" fill-opacity="0.82">'
            f'<title>Strike ${s:,.0f} · Puts OI: {puts[i]:,.1f}</title></rect>'
        )
        if i % label_step == 0 or i == n - 1:
            s_lbl = f"{s/1000:.0f}k" if s % 1000 == 0 else f"{s/1000:.1f}k"
            parts.append(f'<text x="{cx:.1f}" y="{base_y + 15}" text-anchor="middle" fill="#8B96A8" font-family="JetBrains Mono, monospace" font-size="8.5">{s_lbl}</text>')

    sx = strike_to_x(spot)
    if sx is not None:
        parts.append(f'<line x1="{sx:.1f}" y1="{pad_t}" x2="{sx:.1f}" y2="{base_y}" stroke="#38BDF8" stroke-width="1.4" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{sx:.1f}" y="{pad_t - 6}" text-anchor="middle" fill="#38BDF8" font-family="JetBrains Mono, monospace" font-size="8" font-weight="600">SPOT</text>')

    mx = strike_to_x(mp_daily)
    if mx is not None:
        mx_lbl_y = pad_t - 6 if (sx is None or abs(mx - sx) > 40) else pad_t - 14
        parts.append(f'<line x1="{mx:.1f}" y1="{pad_t}" x2="{mx:.1f}" y2="{base_y}" stroke="#F59E0B" stroke-width="1.4" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{mx:.1f}" y="{mx_lbl_y}" text-anchor="middle" fill="#F59E0B" font-family="JetBrains Mono, monospace" font-size="8" font-weight="600">MP</text>')

    parts.append(f'<rect x="{pad_l}" y="{H - 10}" width="8" height="4" rx="1" fill="#10B981"/>')
    parts.append(f'<text x="{pad_l + 12}" y="{H - 6}" fill="#8B96A8" font-family="JetBrains Mono, monospace" font-size="8.2">Calls OI</text>')
    parts.append(f'<rect x="{pad_l + 68}" y="{H - 10}" width="8" height="4" rx="1" fill="#EF4444"/>')
    parts.append(f'<text x="{pad_l + 80}" y="{H - 6}" fill="#8B96A8" font-family="JetBrains Mono, monospace" font-size="8.2">Puts OI</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_bidir_gauge(value: float, max_abs: float, pos_color: str, neg_color: str, left_lbl: str, right_lbl: str) -> str:
    clamped = max(-max_abs, min(max_abs, value))
    pct_half = abs(clamped) / max_abs * 50.0
    fill_style = (
        f"left:50%; width:{pct_half:.1f}%; background:{pos_color};"
        if clamped >= 0 else
        f"left:{50.0 - pct_half:.1f}%; width:{pct_half:.1f}%; background:{neg_color};"
    )
    return (
        f'<div class="gauge-wrap">'
        f'<div class="gauge-track"><div class="gauge-center"></div><div class="gauge-fill" style="{fill_style}"></div></div>'
        f'<div class="gauge-scale"><span>{left_lbl}</span><span>0</span><span>{right_lbl}</span></div>'
        f'</div>'
    )


def build_dist_bar(dist_pct: float, color: str, max_pct: float = 0.15) -> str:
    width = max(4.0, min(100.0, (abs(dist_pct) / max_pct) * 100.0))
    return f'<div class="dist-track"><div class="dist-fill" style="width:{width:.1f}%;background:{color};"></div></div>'


# ---------------------------------------------------------------------------
# Hero & Source Bar Renderers
# ---------------------------------------------------------------------------
banner_b64 = get_img_b64(BANNER_PATH)
hero_art_html = f'<img class="hero-art" src="data:image/jpeg;base64,{banner_b64}" alt="64-bit happy seal checking BTC radar" />' if banner_b64 else ""
seal_b64 = get_img_b64(SEAL_BADGE_PATH)
seal_avatar_html = f'<img class="seal-avatar" src="data:image/jpeg;base64,{seal_b64}" alt="Seal mascot" />' if seal_b64 else "🦭"


def render_hero(compact: bool = False):
    cls = "hero-banner compact" if compact else "hero-banner"
    render_html(
        f"""
        <div class="{cls}">
            {hero_art_html}
            <div class="hero-scrim">
                <div class="hero-eyebrow">BTC · Intraday Microstructure Radar</div>
                <h1 class="hero-title">24h Liquidity &amp; Options Confluence</h1>
                <p class="hero-sub">Cross-reference CoinGlass liquidation heatmaps with live 24h Max Pain, Dealer Gamma (GEX), and Kraken session RVOL.</p>
                <div class="hero-meta-row">
                    <span class="meta-chip">OKX / Deribit Options</span>
                    <span class="meta-chip">Kraken RVOL Weighting</span>
                    <span class="meta-chip">OpenCV Proximity Gravity</span>
                </div>
            </div>
        </div>
        """
    )


def render_coinglass_bar(ctx: dict):
    render_html(
        f"""
        <div class="source-bar">
            <div class="source-info">
                <span class="source-tag">Quick Capture</span>
                <span>Need a fresh heatmap? Grab the free <strong>24h</strong> view (<strong>Model 3</strong> or <strong>Model 2</strong> — no account needed).</span>
                <span class="source-hint">({html.escape(ctx['session'])} · RVOL {ctx['rvol']:.2f}x)</span>
            </div>
            <a class="coinglass-btn" href="{COINGLASS_BTC_URL}" target="_blank" rel="noopener noreferrer">
                Open CoinGlass BTC Heatmap &#8599;
            </a>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Main App Flow
# ---------------------------------------------------------------------------
hero_slot = st.empty()
market_ctx = get_session_and_rvol("BTCUSDT")

render_coinglass_bar(market_ctx)

uploaded_file = st.file_uploader(
    "Upload CoinGlass Liquidation Heatmap (24h · Model 3 or Model 2 · PNG / JPG)",
    type=("png", "jpg", "jpeg"),
    help="Open CoinGlass via the button above, select the free 24h view (Model 3 or Model 2), take a screenshot including the right Y-axis, and drop it here.",
)

if uploaded_file is None:
    with hero_slot:
        render_hero(compact=False)

    render_html(
        f"""
        <div class="steps-grid">
            <div class="step-card">
                <div class="step-num">01 / CAPTURE</div>
                <div class="step-title">Open CoinGlass Heatmap</div>
                <p class="step-desc">Use the button above and select the free <strong>24h</strong> chart (<strong>Model 3</strong> for cleaner walls, or <strong>Model 2</strong> 24h — no account required).</p>
            </div>
            <div class="step-card">
                <div class="step-num">02 / CALIBRATE</div>
                <div class="step-title">Match Y-Axis &amp; Expiry</div>
                <p class="step-desc">Enter the chart's visible Top &amp; Bottom prices and pick the target options expiration for Max Pain &amp; OI walls.</p>
            </div>
            <div class="step-card">
                <div class="step-num">03 / SYNTHESIZE</div>
                <div class="step-title">Read Sweep + Pin Confluence</div>
                <p class="step-desc">Inspect <strong>±6% Near Magnets</strong>, <strong>OI Wall confluence</strong>, <strong>GEX</strong>, and <strong>RVOL-adjusted bias</strong>.</p>
            </div>
        </div>

        <div class="panel-card">
            <div class="section-head">
                <span class="section-label">24h Confluence Matrix</span>
                <span class="section-hint">Reference Guide</span>
            </div>
            <table class="matrix-table">
                <thead>
                    <tr>
                        <th>Adjusted Gravity Bias</th>
                        <th>Options Regime (GEX)</th>
                        <th>Expected Intraday Behavior</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><span class="badge-sm badge-bull">Bullish (&ge; +0.06)</span></td>
                        <td><code>Negative (-GEX)</code></td>
                        <td><strong>Upside Sweep:</strong> Nearby short liquidations + dealer buying pressure favor an upside squeeze.</td>
                    </tr>
                    <tr>
                        <td><span class="badge-sm badge-bear">Bearish (&le; -0.06)</span></td>
                        <td><code>Negative (-GEX)</code></td>
                        <td><strong>Downside Sweep:</strong> Nearby long liquidations + dealer selling pressure favor a downside cascade.</td>
                    </tr>
                    <tr>
                        <td><span class="badge-sm badge-amber">Extreme (|bias| &ge; 0.06)</span></td>
                        <td><code>Positive (+GEX)</code></td>
                        <td><strong>Range / Rejection:</strong> Liquidity cluster present, but Positive Gamma dampens breakouts.</td>
                    </tr>
                    <tr>
                        <td><span class="badge-sm badge-spot">Balanced (-0.06 to +0.06)</span></td>
                        <td><code>Neutral / Low Vol</code></td>
                        <td><strong>Mean Reversion / Pin:</strong> Low directional edge; price tends to gravitate toward <strong>Max Pain</strong>.</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <div class="app-footer">
            <span class="footer-brand">{seal_avatar_html}<span>Experimental quantitative research tool · Educational purposes only</span></span>
            <span>Not financial advice · Always validate via forward testing</span>
        </div>
        """
    )
    st.stop()


# ---------------------------------------------------------------------------
# Active Analysis Workspace
# ---------------------------------------------------------------------------
with hero_slot:
    render_hero(compact=True)

try:
    with st.spinner("Fetching live BTC spot, options chain & volume context..."):
        spot, df_options = load_live_market()
except Exception as exc:
    st.error(f"Could not fetch live market data from OKX / Deribit: {exc}")
    st.stop()

if df_options is None or df_options.empty:
    st.error("No active liquid BTC options expirations returned by the API.")
    st.stop()

expiries = df_options.drop_duplicates("expiry")["expiry"].tolist()
now_utc = datetime.now(timezone.utc)

raw_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
if img is None:
    st.error("Could not decode the uploaded image. Please upload a valid PNG or JPG screenshot.")
    st.stop()

render_html(
    f"""
    <div class="section-head" style="margin-top:0.5rem;">
        <span class="section-label">Y-Axis &amp; Expiry Calibration</span>
        <span class="section-hint">File: {html.escape(uploaded_file.name)} · {img.shape[1]}×{img.shape[0]}px</span>
    </div>
    """
)
cal_c1, cal_c2, cal_c3, cal_c4 = st.columns([1, 1, 1.05, 1.15])
with cal_c1:
    price_top = st.number_input("Top Price ($)", value=float(round(spot * 1.15, -2)), step=500.0)
with cal_c2:
    price_bottom = st.number_input("Bottom Price ($)", value=float(round(spot * 0.85, -2)), step=500.0)
with cal_c3:
    selected_exp = st.selectbox("Options Expiration", expiries, index=0)
with cal_c4:
    span_pct = ((price_top - price_bottom) / spot * 100.0) if spot else 0.0
    in_bounds = price_bottom <= spot <= price_top
    b_cls = "txt-bull" if in_bounds else "txt-amber"
    b_txt = "In range" if in_bounds else "Out of range"
    render_html(
        f"""
        <div style="height:28px;"></div>
        <div class="calib-summary">
            <span>Span <strong style="color:#EEF2F6;">{span_pct:.1f}%</strong></span>
            <span>Conv <strong style="color:#38BDF8;">{market_ctx['conviction_factor']:.2f}x</strong></span>
            <span class="{b_cls}">● {b_txt}</span>
        </div>
        """
    )

if price_top <= price_bottom:
    st.error("Top Price must be greater than Bottom Price.")
    st.stop()

# Core calculations (preserved from origin/main)
hours_to_expiry = compute_hours_to_expiry(selected_exp, now_utc)
mp_daily, _ = calculate_max_pain(df_options, selected_exp, spot)
gex_regime, gex_score = estimate_net_gex_regime(df_options, spot)
selected_exp_label = fmt_expiry_label(selected_exp)

height, width, _ = img.shape
chart_crop = img[:, : int(width * 0.88)]
recent_slice = chart_crop[:, int(chart_crop.shape[1] * 0.65) :]
hsv = cv2.cvtColor(recent_slice, cv2.COLOR_BGR2HSV)
if np.median(hsv[:, :, 2]) > 170:
    intensity_profile = np.mean(hsv[:, :, 1], axis=1)
    detected_mode = "Light Heatmap"
else:
    intensity_profile = np.mean(hsv[:, :, 2], axis=1)
    detected_mode = "Dark Heatmap"

prices = np.linspace(price_top, price_bottom, height)
threshold = float(np.percentile(intensity_profile, 82))
hot_indices = np.where(intensity_profile >= threshold)[0]

gravity_above, gravity_below, hot_zones = 0.0, 0.0, []
for idx in hot_indices:
    p = float(prices[idx])
    dist_pct = abs(p - spot) / spot
    if dist_pct < 0.003:
        continue
    raw_weight = float(intensity_profile[idx]) ** 2
    gravity_weight = raw_weight / (dist_pct + 0.01)
    if p > spot:
        gravity_above += gravity_weight
    else:
        gravity_below += gravity_weight
    hot_zones.append((p, raw_weight, gravity_weight, dist_pct))

raw_imb = (gravity_above - gravity_below) / (gravity_above + gravity_below + 1e-6)
imb = round(max(-1.0, min(1.0, raw_imb * market_ctx["conviction_factor"])), 2)

above_zones = [z for z in hot_zones if z[0] > spot]
below_zones = [z for z in hot_zones if z[0] <= spot]
top_wall = max(above_zones, key=lambda x: x[1])[0] if above_zones else None
bot_wall = max(below_zones, key=lambda x: x[1])[0] if below_zones else None
near_above = [z for z in above_zones if z[3] <= 0.06]
near_below = [z for z in below_zones if z[3] <= 0.06]
near_top = max(near_above, key=lambda x: x[2])[0] if near_above else None
near_bot = max(near_below, key=lambda x: x[2])[0] if near_below else None

sub_oi = df_options[
    (df_options["expiry"] == selected_exp)
    & (df_options["strike"] >= spot * 0.90)
    & (df_options["strike"] <= spot * 1.10)
]
top_call_strike = (
    float(sub_oi[sub_oi["type"] == "C"].groupby("strike")["oi"].sum().idxmax())
    if not sub_oi[sub_oi["type"] == "C"].empty else None
)
top_put_strike = (
    float(sub_oi[sub_oi["type"] == "P"].groupby("strike")["oi"].sum().idxmax())
    if not sub_oi[sub_oi["type"] == "P"].empty else None
)

# Verdict Banner (exact origin/main thresholds: ±0.06)
if imb >= 0.06 and gex_score < 0:
    v_cls, v_kicker, v_title = "bull", "CONFLUENCE · HIGH CONVICTION", "BULLISH LIQUIDITY SWEEP"
    v_desc = (
        f"Adjusted pull ({imb:+.2f}) + Negative Gamma + RVOL {market_ctx['rvol']:.2f}x favor upside acceleration toward ${near_top:,.0f}."
        if near_top else
        f"Adjusted pull ({imb:+.2f}) + Negative Gamma + RVOL {market_ctx['rvol']:.2f}x favor upside acceleration."
    )
elif imb <= -0.06 and gex_score < 0:
    v_cls, v_kicker, v_title = "bear", "CONFLUENCE · HIGH CONVICTION", "BEARISH LIQUIDITY SWEEP"
    v_desc = (
        f"Adjusted pull ({imb:+.2f}) + Negative Gamma + RVOL {market_ctx['rvol']:.2f}x favor a downside sweep toward ${near_bot:,.0f}."
        if near_bot else
        f"Adjusted pull ({imb:+.2f}) + Negative Gamma + RVOL {market_ctx['rvol']:.2f}x favor a downside sweep."
    )
elif abs(imb) >= 0.06 and gex_score >= 0:
    v_cls, v_kicker, v_title = "amber", "CONFLUENCE · DAMPENED", "RANGE / REJECTION"
    v_desc = f"Liquidity cluster present ({imb:+.2f}), but Positive Gamma (+GEX) dampens breakouts (RVOL {market_ctx['rvol']:.2f}x)."
else:
    v_cls, v_kicker, v_title = "neutral", "CONFLUENCE · MEAN REVERSION", "BALANCED / RANGE"
    v_desc = f"Low directional edge ({market_ctx['session']} · RVOL {market_ctx['rvol']:.2f}x). Primary anchor: Max Pain at ${mp_daily:,.0f}."

kicker_cls = {"bull": "txt-bull", "bear": "txt-bear", "amber": "txt-amber", "neutral": "txt-spot"}[v_cls]
bias_cls = "txt-bull" if imb >= 0.06 else ("txt-bear" if imb <= -0.06 else "txt-spot")
gex_short = "+GEX" if gex_score >= 0 else "-GEX"
gex_cls = "txt-amber" if gex_score >= 0 else "txt-bear"

render_html(
    f"""
    <div class="verdict-card {v_cls}">
        <div>
            <div class="verdict-kicker {kicker_cls}">{v_kicker}</div>
            <div class="verdict-title">{v_title}</div>
            <p class="verdict-desc">{v_desc}</p>
        </div>
        <div class="verdict-pills">
            <span class="v-pill">ADJ BIAS <span class="{bias_cls}">{imb:+.2f}</span></span>
            <span class="v-pill">RVOL <span class="txt-spot">{market_ctx['rvol']:.2f}x</span></span>
            <span class="v-pill">GEX <span class="{gex_cls}">{gex_short} ({gex_score:+.3f})</span></span>
        </div>
    </div>
    """
)

# 4-Column KPI Strip
mp_delta = mp_daily - spot
mp_delta_pct = (mp_delta / spot) * 100.0
mp_cls = "txt-bull" if mp_delta > 0 else ("txt-bear" if mp_delta < 0 else "txt-spot")
bias_gauge = build_bidir_gauge(imb, 1.0, "#10B981", "#EF4444", "SHORT", "LONG")
gex_gauge = build_bidir_gauge(gex_score, 0.6, "#F59E0B", "#EF4444", "-GEX", "+GEX")
gex_sub = "Range-bound / Dampened" if gex_score >= 0 else "Explosive / Amplified"

render_html(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">BTC Live Spot</span><span class="kpi-tag">RVOL {market_ctx['rvol']:.2f}x</span></div>
            <div class="kpi-val">${spot:,.2f}</div>
            <div class="kpi-sub">{html.escape(market_ctx['session'])}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">Max Pain</span><span class="kpi-tag">{hours_to_expiry:.1f}H TO 08Z</span></div>
            <div class="kpi-val">${mp_daily:,.0f}</div>
            <div class="kpi-sub"><span class="{mp_cls}">{mp_delta:+,.0f} ({mp_delta_pct:+.2f}%)</span> · {selected_exp_label}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">Gravity Bias</span><span class="kpi-tag">RAW {raw_imb:+.2f}</span></div>
            <div class="kpi-val {bias_cls}">{imb:+.2f}</div>
            {bias_gauge}
        </div>
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">Dealer GEX</span><span class="kpi-tag">{gex_short}</span></div>
            <div class="kpi-val {gex_cls}">{gex_score:+.3f}</div>
            <div class="kpi-sub">{gex_sub}</div>
            {gex_gauge}
        </div>
    </div>
    """
)

# Actionable Scenario Readout Card Grid
scenario_items = build_scenario_items(
    spot, mp_daily, hours_to_expiry, imb, gex_score,
    near_top, near_bot, top_wall, bot_wall,
    top_call_strike, top_put_strike, market_ctx,
)
scenario_cards_html = "".join(
    f'<div class="scenario-item"><div class="scenario-kicker {cls}">{title}</div><p class="scenario-body">{body}</p></div>'
    for title, cls, body in scenario_items
)
render_html(
    f"""
    <div class="panel-card">
        <div class="section-head">
            <span class="section-label">Actionable Scenario Readout</span>
            <span class="section-hint">{detected_mode} · Conv {market_ctx['conviction_factor']:.2f}x</span>
        </div>
        <div class="scenario-grid">{scenario_cards_html}</div>
    </div>
    """
)

# Main Visual Split (Heatmap Overlay | Targets & Options OI SVG)
col_left, col_right = st.columns([1.52, 1.0], gap="medium")

with col_left:
    hdr_l, hdr_r = st.columns([1.1, 1.0])
    with hdr_l:
        render_html('<div class="section-head" style="padding-top:0.25rem;"><span class="section-label">Heatmap Liquidity Radar</span></div>')
    with hdr_r:
        view_mode = st.radio(
            "View mode",
            ["Annotated Overlay", "Original Image"],
            horizontal=True,
            label_visibility="collapsed",
        )

    if view_mode == "Annotated Overlay":
        annotated_rgb = render_annotated_heatmap(
            img_bgr=img,
            price_top=price_top,
            price_bottom=price_bottom,
            spot=spot,
            mp_daily=mp_daily,
            near_top=near_top,
            near_bot=near_bot,
            top_wall=top_wall,
            bot_wall=bot_wall,
            top_call_strike=top_call_strike,
            top_put_strike=top_put_strike,
            intensity_profile=intensity_profile,
            threshold=threshold,
        )
        st.image(annotated_rgb, use_container_width=True)
        render_html(
            """
            <div class="legend-row">
                <span class="legend-item"><span class="legend-swatch" style="background:#38BDF8;"></span>Spot</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#F59E0B;"></span>Max Pain</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#10B981;"></span>Near Up (±6%)</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#EF4444;"></span>Near Down (±6%)</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#6EE7B7;"></span>Call/Put OI</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#64748B;"></span>CV 82nd %ile</span>
            </div>
            """
        )
    else:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
        render_html('<div class="legend-row"><span>Original unannotated CoinGlass screenshot</span></div>')

with col_right:
    def target_row_html(label: str, price_val, accent_hex: str, text_cls: str, empty_txt: str) -> str:
        if price_val is None:
            return f'<div class="target-row"><span class="target-name">{label}</span><span class="target-pct" style="color:#5B6678;">{empty_txt}</span></div>'
        pct = (price_val - spot) / spot
        return (
            f'<div class="target-row">'
            f'<span class="target-name">{label}</span>'
            f'<span class="target-price-wrap"><span class="target-price">${price_val:,.0f}</span><span class="target-pct {text_cls}">{pct:+.2%}</span></span>'
            f'</div>'
            f'{build_dist_bar(pct, accent_hex)}'
        )

    render_html(
        f"""
        <div class="panel-card">
            <div class="section-head">
                <span class="section-label">Liquidity Targets &amp; OI Walls</span>
                <span class="section-hint">vs. ${spot:,.0f}</span>
            </div>
            <div class="target-group">
                <div class="target-head"><span class="txt-bull">▲ Upside · Short Liquidations</span></div>
                {target_row_html("Near Magnet (±6%)", near_top, "#10B981", "txt-bull", "None within +6%")}
                {target_row_html("Major Wall", top_wall, "rgba(16,185,129,0.55)", "txt-bull", "None detected")}
                {target_row_html("Top Call OI (±10%)", top_call_strike, "rgba(56,189,248,0.55)", "txt-spot", "No Call OI")}
            </div>
            <div class="target-group">
                <div class="target-head"><span class="txt-bear">▼ Downside · Long Liquidations</span></div>
                {target_row_html("Near Magnet (±6%)", near_bot, "#EF4444", "txt-bear", "None within -6%")}
                {target_row_html("Major Wall", bot_wall, "rgba(239,68,68,0.55)", "txt-bear", "None detected")}
                {target_row_html("Top Put OI (±10%)", top_put_strike, "rgba(245,158,11,0.60)", "txt-amber", "No Put OI")}
            </div>
        </div>
        """
    )

    oi_svg = build_oi_svg(sub_oi, spot, mp_daily)
    c_oi = float(sub_oi[sub_oi["type"] == "C"]["oi"].sum())
    p_oi = float(sub_oi[sub_oi["type"] == "P"]["oi"].sum())
    pcr = (p_oi / c_oi) if c_oi > 0 else 0.0
    render_html(
        f"""
        <div class="panel-card">
            <div class="section-head">
                <span class="section-label">Options OI by Strike (±10%)</span>
                <span class="section-hint">{selected_exp_label} · P/C {pcr:.2f}</span>
            </div>
            {oi_svg}
        </div>
        """
    )

# Daily Log (exact origin/main format)
art_time = datetime.now(timezone(timedelta(hours=-3))).strftime("%Y-%m-%d %H:%M ART")
n_top_str = f"{near_top:.0f}" if near_top else "None"
n_bot_str = f"{near_bot:.0f}" if near_bot else "None"
log_line = (
    f"{art_time} | Spot: {spot:.2f} | MaxPain: {mp_daily:.0f} ({hours_to_expiry:.1f}h) | "
    f"Bias: {imb:+.2f} (raw {raw_imb:+.2f}) | RVOL: {market_ctx['rvol']:.2f}x | "
    f"GEX: {gex_score:+.3f} | NearTop: {n_top_str} | NearBot: {n_bot_str}"
)

render_html(
    """
    <div class="section-head" style="margin-top:0.5rem;">
        <span class="section-label">Daily Log · Backtest Journal</span>
        <span class="section-hint">Hover box to copy</span>
    </div>
    """
)
st.code(log_line, language="text")

render_html(
    f"""
    <div class="app-footer">
        <span class="footer-brand">{seal_avatar_html}<span>Dealer Regime: {html.escape(gex_regime)} · Hot rows: {len(hot_zones)}</span></span>
        <span>Experimental quantitative research tool · Educational purposes only</span>
    </div>
    """
)
