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
    padding: 0.55rem 0.7rem;
border-top: none;
border-left: none;
border-right: none;
border-bottom: 1px solid var(--border-strong);
}
.matrix-table td {
padding: 0.6rem 0.7rem;
border-bottom: 1px solid var(--border);
color: var(--text-muted);
}
.matrix-table tr.active-row {
background: rgba(245, 158, 11, 0.08);
}
.matrix-table tr.active-row td {
color: var(--text);
font-weight: 500;
}
.matrix-table code {
font-family: var(--font-mono);
font-size: 0.73rem;
background: rgba(255, 255, 255, 0.05);
border: 1px solid var(--border);
border-radius: 4px;
padding: 0.08rem 0.35rem;
color: var(--text);
}
.badge-sm {
display: inline-block;
font-family: var(--font-mono);
font-size: 0.68rem;
font-weight: 600;
border-radius: 5px;
padding: 0.14rem 0.44rem;
}
.badge-bull { color: var(--bull); background: var(--bull-bg); }
.badge-bear { color: var(--bear); background: var(--bear-bg); }
.badge-amber { color: var(--amber); background: var(--amber-bg); }
.badge-spot { color: var(--spot); background: var(--spot-bg); }
/* Footer Disclaimer */
.app-footer {
margin-top: 1.4rem;
padding-top: 0.85rem;
border-top: 1px solid var(--border);
display: flex;
align-items: center;
justify-content: space-between;
flex-wrap: wrap;
gap: 0.6rem;
font-size: 0.72rem;
color: var(--text-dim);
}
.footer-brand {
display: inline-flex;
align-items: center;
gap: 0.55rem;
}
.seal-avatar {
width: 30px;
height: 30px;
border-radius: 50%;
object-fit: cover;
border: 1px solid rgba(245, 158, 11, 0.35);
flex-shrink: 0;
}

"""
render_html(CUSTOM_CSS)

---------------------------------------------------------------------------


SVG Charts & Visual Components


---------------------------------------------------------------------------

def build_options_oi_svg(df_options: pd.DataFrame, target_expiry: str, spot: float, mp_daily: float) -> str:
"""Renders a crisp interactive SVG bar chart of Calls vs Puts OI around spot."""
sub = df_options[
(df_options["expiry"] == target_expiry)
& (df_options["strike"] >= spot * 0.88)
& (df_options["strike"] <= spot * 1.12)
].copy()
if sub.empty:
return 'No nearby strike OI data available for SVG chart.'
grouped = sub.pivot_table(index="strike", columns="type", values="oi", aggfunc="sum", fill_value=0.0).sort_index()
strikes = grouped.index.tolist()
calls = grouped["C"].tolist() if "C" in grouped.columns else [0.0] * len(strikes)
puts = grouped["P"].tolist() if "P" in grouped.columns else [0.0] * len(strikes)
n = len(strikes)
max_oi = max(max(calls, default=1.0), max(puts, default=1.0), 1.0)
W, H = 560, 195
pad_l, pad_r, pad_t, pad_b = 16, 16, 24, 32
plot_w = W - pad_l - pad_r
base_y = H - pad_b
plot_h = base_y - pad_t
step_x = plot_w / max(n, 1)
bar_w = max(2.0, min(11.0, step_x * 0.36))
label_step = max(1, n // 7)
def strike_to_x(val: float):
if val < strikes[0] or val > strikes[-1]:
return None
if len(strikes) == 1:
return pad_l + plot_w / 2.0
ratio = (val - strikes[0]) / (strikes[-1] - strikes[0] + 1e-9)
return pad_l + step_x * 0.5 + ratio * (plot_w - step_x)
parts = [f'']
parts.append(f'')
for i, s in enumerate(strikes):
cx = pad_l + step_x * (i + 0.5)
c_h = (calls[i] / max_oi) * plot_h
p_h = (puts[i] / max_oi) * plot_h
parts.append(
f''
f'Strike ${s:,.0f} · Calls OI: {calls[i]:,.1f}'
)
parts.append(
f''
f'Strike ${s:,.0f} · Puts OI: {puts[i]:,.1f}'
)
if i % label_step == 0 or i == n - 1:
s_lbl = f"{s/1000:.0f}k" if s % 1000 == 0 else f"{s/1000:.1f}k"
parts.append(
f'{s_lbl}'
)
sx = strike_to_x(spot)
if sx is not None:
parts.append(f'')
parts.append(f'SPOT')
mx = strike_to_x(mp_daily)
if mx is not None:
mx_lbl_y = pad_t - 6 if (sx is None or abs(mx - sx) > 40) else pad_t - 14
parts.append(f'')
parts.append(f'MP')
parts.append(f'')
parts.append(f'Calls OI')
parts.append(f'')
parts.append(f'Puts OI')
parts.append("")
return "".join(parts)
def build_bidir_gauge(value: float, max_abs: float, pos_color: str, neg_color: str, left_lbl: str, right_lbl: str) -> str:
clamped = max(-max_abs, min(max_abs, value))
pct_half = abs(clamped) / max_abs * 50.0
if clamped >= 0:
fill_style = f"left:50%; width:{pct_half:.1f}%; background:{pos_color};"
else:
fill_style = f"left:{50.0 - pct_half:.1f}%; width:{pct_half:.1f}%; background:{neg_color};"
return (
f''
f''
f'{left_lbl}0{right_lbl}'
f''
)
def build_dist_bar(dist_pct: float, color: str, max_pct: float = 0.15) -> str:
width = max(4.0, min(100.0, (abs(dist_pct) / max_pct) * 100.0))
return f''

---------------------------------------------------------------------------


Hero Cover Header & Footer


---------------------------------------------------------------------------

banner_b64 = load_asset_b64(BANNER_PATH)
banner_bg = f"background-image: url('data:image/jpeg;base64,{banner_b64}');" if banner_b64 else ""
seal_b64 = load_asset_b64(SEAL_BADGE_PATH)
seal_avatar_html = f'' if seal_b64 else ""
def render_hero(compact: bool = False) -> None:
cls = "hero-banner compact" if compact else "hero-banner"
render_html(
f"""


BTC · Intraday Microstructure
24h Liquidity & Options Radar
Combine CoinGlass liquidation heatmap CV analysis with live 24h Max Pain and Gamma Exposure to spot intraday sweeps and dealer hedging pins.
OKX / Deribit Live Feed
OpenCV Proximity Gravity
Daily 08:00 UTC Expiry



"""
)
def render_footer() -> None:
render_html(
f"""

{seal_avatar_html}Experimental quantitative research tool · Educational purposes only
Not financial advice · Always validate via forward testing

"""
)

---------------------------------------------------------------------------


Computer Vision Heatmap Engine


---------------------------------------------------------------------------

def analyze_heatmap_cv(image_bytes: bytes, price_top: float, price_bottom: float, spot: float) -> dict:
with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
tmp.write(image_bytes)
tmp_path = tmp.name
try:
img = cv2.imread(tmp_path)
if img is None:
raise ValueError("Unable to decode uploaded image.")
height, width, _ = img.shape
chart_crop = img[:, : int(width * 0.88)]
recent_slice = chart_crop[:, int(chart_crop.shape[1] * 0.65) :]
hsv = cv2.cvtColor(recent_slice, cv2.COLOR_BGR2HSV)
if np.median(hsv[:, :, 2]) > 170:
intensity_profile = np.mean(hsv[:, :, 1], axis=1)
else:
intensity_profile = np.mean(hsv[:, :, 2], axis=1)
prices = np.linspace(price_top, price_bottom, height)
threshold = np.percentile(intensity_profile, 82)
hot_indices = np.where(intensity_profile >= threshold)[0]
gravity_above = 0.0
gravity_below = 0.0
hot_zones = []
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
total_grav = gravity_above + gravity_below + 1e-6
imb = (gravity_above - gravity_below) / total_grav
above_zones = [z for z in hot_zones if z[0] > spot]
below_zones = [z for z in hot_zones if z[0] <= spot]
top_wall = max(above_zones, key=lambda x: x[1])[0] if above_zones else None
bot_wall = max(below_zones, key=lambda x: x[1])[0] if below_zones else None
near_above = [z for z in above_zones if z[3] <= 0.06]
near_below = [z for z in below_zones if z[3] <= 0.06]
near_top = max(near_above, key=lambda x: x[2])[0] if near_above else None
near_bot = max(near_below, key=lambda x: x[2])[0] if near_below else None
return {
"imb": imb,
"near_top": near_top,
"near_bot": near_bot,
"top_wall": top_wall,
"bot_wall": bot_wall,
}
finally:
if os.path.exists(tmp_path):
os.remove(tmp_path)

---------------------------------------------------------------------------


Main App Flow


---------------------------------------------------------------------------

hero_slot = st.empty()
file_obj = st.file_uploader(
"CoinGlass Liquidation Heatmap (PNG / JPG)",
type=["png", "jpg", "jpeg"],
help="Upload a Model 3 (24h) or Model 2 (12h) CoinGlass liquidation heatmap screenshot.",
)
if file_obj is None:
with hero_slot:
render_hero(compact=False)
render_html(
"""


01 / CAPTURE
Export CoinGlass Heatmap
Use Model 3 (24h) for stable structural ranges or Model 2 (12h) during active New York sessions.
02 / CALIBRATE
Set Y-Axis Top & Bottom
Match the top and bottom price ticks visible on the right axis so pixel rows map accurately to USD levels.
03 / CONFLUENCE
Cross-Check Options GEX
Combine proximity-weighted liquidation magnets with live 24h Max Pain and dealer Gamma regimes.
24h Confluence Matrix
Signal Framework

24h Gravity Bias	Options Regime (GEX)	Expected Intraday Behavior
Bullish (≥ +0.08)
	Negative (-GEX)	Upside Sweep: Nearby short liquidations + dealer buying pressure favor an upside squeeze.
Bearish (≤ -0.08)
	Negative (-GEX)	Downside Sweep: Nearby long liquidations + dealer selling pressure favor a downside cascade.
Extreme (≥ ±0.08)
	Positive (+GEX)	Range / Rejection: Nearby liquidity may be wicked, but dealer hedging absorbs breakouts.
Balanced (-0.08 to +0.08)
	Neutral	Mean Reversion / Pin: Low directional edge; price tends to gravitate toward 24h Max Pain.

---------------------------------------------------------------------------Exportar a Hojas de cálculo
"""
)
render_footer()
else:
with hero_slot:
render_hero(compact=True)
with st.spinner("Fetching live BTC spot & active 24h options chain..."):
spot, df_options = fetch_market_data()
expiries = df_options.drop_duplicates("expiry")["expiry"].tolist()
nearest_exp = expiries[0]
mp_daily, _ = calculate_max_pain(df_options, nearest_exp, spot)
gex_regime, gex_score = estimate_net_gex_regime(df_options, spot)
now_utc = datetime.now(timezone.utc)
next_expiry_utc = now_utc.replace(hour=8, minute=0, second=0, microsecond=0)
if now_utc >= next_expiry_utc:
next_expiry_utc += timedelta(days=1)
hours_to_expiry = (next_expiry_utc - now_utc).total_seconds() / 3600.0
# Top Control Bar: Image Preview + Y-Axis Inputs
left_ctrl, right_ctrl = st.columns([1.35, 1.0], gap="medium")
with left_ctrl:
st.image(file_obj, caption="Uploaded CoinGlass Heatmap", use_container_width=True)
with right_ctrl:
render_html('Y-Axis Price CalibrationUSD Scale')
price_top = st.number_input("Top Price on Chart ($)", value=float(round(spot * 1.15, -2)), step=500.0)
price_bottom = st.number_input("Bottom Price on Chart ($)", value=float(round(spot * 0.85, -2)), step=500.0)
selected_exp = st.selectbox("Options Expiration", expiries, index=0)
if selected_exp != nearest_exp:
mp_daily, _ = calculate_max_pain(df_options, selected_exp, spot)
if price_top <= price_bottom:
st.error("Top Price must be strictly greater than Bottom Price.")
else:
res = analyze_heatmap_cv(file_obj.getvalue(), price_top, price_bottom, spot)
imb = res["imb"]
near_top = res["near_top"]
near_bot = res["near_bot"]
top_wall = res["top_wall"]
bot_wall = res["bot_wall"]
# 1. KPI Summary Strip
mp_delta = mp_daily - spot
mp_delta_str = f"{mp_delta:+,.0f} ({mp_delta/spot:+.2%})"
bias_color = "#10B981" if imb >= 0.08 else ("#EF4444" if imb <= -0.08 else "#94A3B8")
gex_color = "#10B981" if gex_score > 0 else "#F59E0B"
gex_short = "POSITIVE (+GEX)" if gex_score > 0 else "NEGATIVE (-GEX)"
bias_gauge_html = build_bidir_gauge(imb, 0.50, "#10B981", "#EF4444", "Bear", "Bull")
gex_gauge_html = build_bidir_gauge(gex_score, 0.50, "#10B981", "#F59E0B", "-GEX", "+GEX")
render_html(
f"""


BTC Live Spot
${spot:,.2f}
OKX / Coinbase Index


24h Max Pain ({html.escape(selected_exp)})
${mp_daily:,.0f}
{mp_delta_str} · {hours_to_expiry:.1f}h left


Heatmap Gravity Bias
{imb:+.2f}
{bias_gauge_html}


Dealer Gamma Regime
{gex_short}
Score: {gex_score:+.3f} (±5% spot)
{gex_gauge_html}


"""
)
# 2. Signal Verdict Banner
active_regime_idx = 3
if imb >= 0.08 and gex_score < 0:
active_regime_idx = 0
v_border = "#10B981"
v_title = f"BULLISH LIQUIDITY SWEEP ({imb:+.2f} · -GEX)"
target_txt = f"toward ${near_top:,.0f} ({(near_top - spot)/spot:+.2%})" if near_top else "above spot"
v_desc = f"Stronger nearby short liquidations above combined with Negative Gamma dealer hedging favors an upside acceleration {target_txt}."
elif imb <= -0.08 and gex_score < 0:
active_regime_idx = 1
v_border = "#EF4444"
v_title = f"BEARISH LIQUIDITY SWEEP ({imb:+.2f} · -GEX)"
target_txt = f"toward ${near_bot:,.0f} ({(near_bot - spot)/spot:+.2%})" if near_bot else "below spot"
v_desc = f"Stronger nearby long liquidations below combined with Negative Gamma dealer selling favors a downside sweep {target_txt}."
elif abs(imb) >= 0.08 and gex_score >= 0:
active_regime_idx = 2
v_border = "#F59E0B"
v_title = f"RANGE / POTENTIAL REJECTION ({imb:+.2f} · +GEX)"
v_desc = "Directional heatmap cluster detected, but Positive Gamma (+GEX) dealer hedging tends to absorb breakouts and fade extremes."
else:
active_regime_idx = 3
v_border = "#38BDF8"
if hours_to_expiry <= 8.0:
v_title = f"PINNING WINDOW ACTIVE ({hours_to_expiry:.1f}h TO SETTLEMENT)"
v_desc = f"Balanced heatmap liquidity close to 08:00 UTC expiry; price likely gravitates toward 24h Max Pain (${mp_daily:,.0f})."
else:
v_title = f"BALANCED HEATMAP ({imb:+.2f} · LOW DIRECTIONAL EDGE)"
v_desc = f"No strong proximity imbalance above or below. Secondary options anchor sits at ${mp_daily:,.0f} ({hours_to_expiry:.1f}h until settlement)."
render_html(
f"""


{html.escape(v_title)}
{html.escape(v_desc)}
"""
)
# 3. Two-Column Deep Dive: Liquidity Magnets + Options OI SVG Chart
col_mag, col_oi = st.columns([1.0, 1.15], gap="medium")
with col_mag:
up_near_str = f"${near_top:,.0f} ({(near_top - spot)/spot:+.2%})" if near_top else "None within +6%"
up_wall_str = f"${top_wall:,.0f} ({(top_wall - spot)/spot:+.2%})" if top_wall else "None detected"
dn_near_str = f"${near_bot:,.0f} ({(near_bot - spot)/spot:+.2%})" if near_bot else "None within -6%"
dn_wall_str = f"${bot_wall:,.0f} ({(bot_wall - spot)/spot:+.2%})" if bot_wall else "None detected"
up_bar = build_dist_bar((near_top - spot) / spot, "#10B981") if near_top else build_dist_bar(0.0, "#10B981")
dn_bar = build_dist_bar((near_bot - spot) / spot, "#EF4444") if near_bot else build_dist_bar(0.0, "#EF4444")
render_html(
f"""


Intraday Liquidity Magnets
Proximity Weighted



▲ Upside Near Magnet (±6%)
{up_near_str}

{up_bar}

Major Short Wall (Full Chart)
{up_wall_str}




▼ Downside Near Magnet (±6%)
{dn_near_str}

{dn_bar}

Major Long Wall (Full Chart)
{dn_wall_str}



"""
)
with col_oi:
svg_chart = build_options_oi_svg(df_options, selected_exp, spot, mp_daily)
render_html(
f"""


Options Open Interest Distribution
Expiry {html.escape(selected_exp)}

{svg_chart}

"""
)
# 4. Confluence Matrix Reference Table
rows_data = [
("Bullish (≥ +0.08)", "Negative (-GEX)", "Upside Sweep", "badge-bull", "Nearby shorts + dealer buying favor upside squeeze."),
("Bearish (≤ -0.08)", "Negative (-GEX)", "Downside Sweep", "badge-bear", "Nearby longs + dealer selling favor downside sweep."),
("Extreme (≥ ±0.08)", "Positive (+GEX)", "Range / Rejection", "badge-amber", "Dealer hedging absorbs breakouts and fades extremes."),
("Balanced (-0.08 to +0.08)", "Neutral", "Mean Reversion / Pin", "badge-spot", "Low directional edge; watch 24h Max Pain near close."),
]
table_rows_html = ""
for idx_r, (b_txt, g_txt, sig_txt, badge_cls, note_txt) in enumerate(rows_data):
tr_cls = ' class="active-row"' if idx_r == active_regime_idx else ""
table_rows_html += (
f"<tr{tr_cls}>"
f'{b_txt}'
f"{g_txt}"
f"{sig_txt}: {note_txt}"
f""
)
render_html(
f"""


24h Confluence Matrix
Highlighted row = Active Regime
{table_rows_html}

24h Gravity Bias	Options Regime (GEX)	Expected Intraday Behavior

Tabla 2Exportar a Hojas de cálculo
"""
)
# 5. Daily Forward-Testing Log (1-Click Copy)
render_html('Daily Forward-Test LogCopy & paste for weekly backtest')
art_time = datetime.now(timezone(timedelta(hours=-3))).strftime("%Y-%m-%d %H:%M ART")
n_top_str = f"{near_top:.0f}" if near_top else "None"
n_bot_str = f"{near_bot:.0f}" if near_bot else "None"
log_line = (
f"{art_time} | Spot: {spot:.2f} | MaxPain: {mp_daily:.0f} ({hours_to_expiry:.1f}h) | "
f"Bias: {imb:+.2f} | GEX: {gex_score:+.3f} | NearTop: {n_top_str} | NearBot: {n_bot_str}"
)
st.code(log_line, language="text")
render_footer()

---

             

        
          
