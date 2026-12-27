import base64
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

st.set_page_config(
    page_title="BTC 24h Liquidity & Options Radar",
    page_icon="🦭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SEAL_PATH = os.path.join(BASE_DIR, "foca.png")

def get_img_b64(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

seal_b64 = get_img_b64(SEAL_PATH)
seal_img_tag = (
    f'<img src="data:image/png;base64,{seal_b64}" style="height:115px;border-radius:12px;border:1px solid #CBD5E1;object-fit:cover;box-shadow:0 4px 12px rgba(15,23,42,0.08);" />'
    if seal_b64
    else '<div style="font-size:3.2rem;">🦭📱</div>'
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    header[data-testid="stHeader"] { background: transparent !important; }
    footer, #MainMenu { visibility: hidden; }
    .block-container { max-width: 1240px !important; padding-top: 1.4rem !important; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .hero-box {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.2rem;
        background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%);
        border: 1px solid #E2E8F0;
        border-left: 5px solid #F59E0B;
        border-radius: 12px;
        padding: 1.0rem 1.4rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .hero-tag { color: #D97706; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; }
    .hero-h1 { color: #0F172A; font-size: 1.55rem; font-weight: 700; margin: 0.2rem 0; }
    .hero-p { color: #475569; font-size: 0.86rem; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero-box">
        <div>
            <div class="hero-tag">BTC · Intraday Microstructure Radar</div>
            <div class="hero-h1">24h Liquidation Heatmap &amp; Options Confluence</div>
            <p class="hero-p">Cross-reference CoinGlass proximity-weighted liquidity clusters with live 24h Max Pain and Dealer Gamma (GEX).</p>
        </div>
        {seal_img_tag}
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_data(ttl=30, show_spinner=False)
def load_live_market():
    return get_btc_index_price(), get_options_chain()

uploaded_file = st.file_uploader(
    "Upload CoinGlass Liquidation Heatmap (Model 3 24h or Model 2 12h · PNG / JPG)",
    type=("png", "jpg", "jpeg"),
)

if uploaded_file is not None:
    with st.spinner("Fetching live BTC spot & options chain..."):
        spot, df_options = load_live_market()
        expiries = df_options.drop_duplicates("expiry")["expiry"].tolist()

    now_utc = datetime.now(timezone.utc)
    next_expiry_utc = now_utc.replace(hour=8, minute=0, second=0, microsecond=0)
    if now_utc >= next_expiry_utc:
        next_expiry_utc += timedelta(days=1)
    hours_to_expiry = (next_expiry_utc - now_utc).total_seconds() / 3600.0

    col_left, col_right = st.columns((1.05, 1.35), gap="large")

    with col_left:
        st.image(uploaded_file, caption="Uploaded Heatmap", use_container_width=True)
        st.subheader("Y-Axis & Expiry Calibration")
        c1, c2 = st.columns(2)
        price_top = c1.number_input("Top Price ($)", value=float(round(spot * 1.15, -2)), step=500.0)
        price_bottom = c2.number_input("Bottom Price ($)", value=float(round(spot * 0.85, -2)), step=500.0)
        selected_exp = st.selectbox("Options Expiration", expiries, index=0)

    if price_top <= price_bottom:
        st.error("Top Price must be greater than Bottom Price.")
    else:
        mp_daily, _ = calculate_max_pain(df_options, selected_exp, spot)
        gex_regime, gex_score = estimate_net_gex_regime(df_options, spot)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            img = cv2.imread(tmp_path)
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
            hot_zones = list()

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

            imb = (gravity_above - gravity_below) / (gravity_above + gravity_below + 1e-6)
            above_zones = [z for z in hot_zones if z[0] > spot]
            below_zones = [z for z in hot_zones if z[0] <= spot]

            top_wall = max(above_zones, key=lambda x: x[1])[0] if above_zones else None
            bot_wall = max(below_zones, key=lambda x: x[1])[0] if below_zones else None

            near_above = [z for z in above_zones if z[3] <= 0.06]
            near_below = [z for z in below_zones if z[3] <= 0.06]
            near_top = max(near_above, key=lambda x: x[2])[0] if near_above else None
            near_bot = max(near_below, key=lambda x: x[2])[0] if near_below else None

            with col_right:
                m1, m2, m3 = st.columns(3)
                m1.metric("BTC Live Spot", f"${spot:,.2f}")
                m2.metric(f"Max Pain ({hours_to_expiry:.1f}h)", f"${mp_daily:,.0f}", delta=f"{mp_daily - spot:+,.0f}")
                m3.metric("Gravity Bias", f"{imb:+.2f}", delta="Bullish Pull" if imb >= 0.08 else ("Bearish Pull" if imb <= -0.08 else "Balanced"))

                if imb >= 0.08 and gex_score < 0:
                    st.success(f"**BULLISH LIQUIDITY SWEEP (`{imb:+.2f}` · `-GEX`):** Upside acceleration favored toward **${near_top:,.0f}**." if near_top else f"**BULLISH LIQUIDITY SWEEP (`{imb:+.2f}` · `-GEX`).**")
                elif imb <= -0.08 and gex_score < 0:
                    st.error(f"**BEARISH LIQUIDITY SWEEP (`{imb:+.2f}` · `-GEX`):** Downside sweep favored toward **${near_bot:,.0f}**." if near_bot else f"**BEARISH LIQUIDITY SWEEP (`{imb:+.2f}` · `-GEX`).**")
                elif abs(imb) >= 0.08 and gex_score >= 0:
                    st.warning(f"**RANGE / REJECTION (`{imb:+.2f}` · `+GEX`):** Liquidity cluster present, but Positive Gamma dampens breakouts.")
                else:
                    st.info(f"**BALANCED HEATMAP (`{imb:+.2f}`):** Low directional edge. Secondary options anchor: **${mp_daily:,.0f}**.")

                t1, t2 = st.columns(2)
                with t1:
                    st.markdown("**Upside Targets (Shorts)**")
                    st.write(f"• Near (±6%): **${near_top:,.0f}** (`{(near_top - spot)/spot:+.2%}`)" if near_top else "• Near (±6%): None")
                    st.write(f"• Major Wall: **${top_wall:,.0f}** (`{(top_wall - spot)/spot:+.2%}`)" if top_wall else "• Major Wall: None")
                with t2:
                    st.markdown("**Downside Targets (Longs)**")
                    st.write(f"• Near (±6%): **${near_bot:,.0f}** (`{(near_bot - spot)/spot:+.2%}`)" if near_bot else "• Near (±6%): None")
                    st.write(f"• Major Wall: **${bot_wall:,.0f}** (`{(bot_wall - spot)/spot:+.2%}`)" if bot_wall else "• Major Wall: None")

                st.caption(f"**Dealer Regime:** {gex_regime} (`{gex_score:+.3f}`)")

                sub_oi = df_options[
                    (df_options["expiry"] == selected_exp)
                    & (df_options["strike"] >= spot * 0.90)
                    & (df_options["strike"] <= spot * 1.10)
                ]
                if not sub_oi.empty:
                    oi_pivot = sub_oi.pivot_table(index="strike", columns="type", values="oi", aggfunc="sum", fill_value=0.0)
                    oi_pivot = oi_pivot.rename(columns={"C": "Calls OI", "P": "Puts OI"})
                    st.markdown(f"**Options Open Interest around Spot (`{selected_exp}`)**")
                    st.bar_chart(oi_pivot, color=("#10B981", "#EF4444"), height=190)

                art_time = datetime.now(timezone(timedelta(hours=-3))).strftime("%Y-%m-%d %H:%M ART")
                n_top_str = f"{near_top:.0f}" if near_top else "None"
                n_bot_str = f"{near_bot:.0f}" if near_bot else "None"
                log_line = f"{art_time} | Spot: {spot:.2f} | MaxPain: {mp_daily:.0f} ({hours_to_expiry:.1f}h) | Bias: {imb:+.2f} | GEX: {gex_score:+.3f} | NearTop: {n_top_str} | NearBot: {n_bot_str}"
                st.code(log_line, language="text")

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
   
