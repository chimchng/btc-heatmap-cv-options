import streamlit as st
import tempfile
import os
import cv2
import numpy as np
import requests
from datetime import datetime, timezone, timedelta

st.set_page_config(page_title="BTC Heatmap & Liquidity Radar", page_icon="📡", layout="centered")

def fetch_live_spot_and_funding():
    """Fetches BTC spot price and perpetual funding rate quickly with safe fallbacks."""
    headers = {"User-Agent": "Mozilla/5.0"}
    spot = None
    funding_pct = None

    # 1. Spot Price (Coinbase -> OKX fallback)
    try:
        cb_url = "https://coinbase.com" + "/v2/prices/BTC-USD/spot"
        r = requests.get(cb_url, headers=headers, timeout=5).json()
        spot = float(r["data"]["amount"])
    except Exception:
        try:
            okx_spot_url = "https://okx.com" + "/api/v5/market/ticker?instId=BTC-USDT"
            r = requests.get(okx_spot_url, headers=headers, timeout=5).json()
            spot = float(r["data"][0]["last"])
        except Exception:
            spot = 50000.0

    # 2. Live Funding Rate (OKX Perpetual Swap)
    try:
        okx_fr_url = "https://okx.com" + "/api/v5/public/funding-rate?instId=BTC-USDT-SWAP"
        fr = requests.get(okx_fr_url, headers=headers, timeout=5).json()
        if fr.get("data"):
            funding_pct = float(fr["data"][0]["fundingRate"]) * 100.0
    except Exception:
        funding_pct = None

    return spot, funding_pct

st.title("BTC Liquidation Heatmap Radar")
st.markdown("Upload a **CoinGlass Liquidation Heatmap** image and calibrate the Y-axis to measure **proximity-weighted liquidity magnets**.")

uploaded_file = st.file_uploader("Select or drag & drop your heatmap screenshot (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Heatmap", use_container_width=True)

    with st.spinner("Reading heatmap & live market data..."):
        spot, funding_pct = fetch_live_spot_and_funding()

    st.subheader("Y-Axis Price Calibration")
    c_top, c_bot = st.columns(2)
    price_top = c_top.number_input("Top Price on Chart ($)", value=float(round(spot * 1.15, -2)), step=500.0)
    price_bottom = c_bot.number_input("Bottom Price on Chart ($)", value=float(round(spot * 0.85, -2)), step=500.0)

    if price_top <= price_bottom:
        st.error("Top Price must be greater than Bottom Price.")
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            img = cv2.imread(tmp_path)
            height, width, _ = img.shape
            chart_crop = img[:, :int(width * 0.88)]
            # Analyze rightmost 35% of the chart to capture full horizontal liquidity bands
            recent_slice = chart_crop[:, int(chart_crop.shape[1] * 0.65):]

            hsv = cv2.cvtColor(recent_slice, cv2.COLOR_BGR2HSV)
            # Auto-detect Light Mode (Model 3) vs Dark Mode (Model 1/2)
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
                p = prices[idx]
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

            st.divider()
            
            m1, m2, m3 = st.columns(3)
            m1.metric("BTC Spot Price", f"${spot:,.2f}")
            m2.metric("Heatmap Gravity Bias", f"{imb:+.2f}")
            if funding_pct is not None:
                fr_label = "Shorts crowded" if funding_pct < 0 else ("Longs crowded" if funding_pct > 0.015 else "Neutral")
                m3.metric("Live Funding Rate (8h)", f"{funding_pct:+.4f}%", delta=fr_label)
            else:
                m3.metric("Live Funding Rate", "N/A")

            st.subheader("Liquidity Targets (±6%) vs. Major Walls")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Upside (Short Liquidations)**")
                st.write(f"• Near Magnet: **${near_top:,.0f}** (`{(near_top - spot)/spot:+.2%}`)" if near_top else "• Near Magnet: None within +6%")
                st.write(f"• Major Wall: **${top_wall:,.0f}** (`{(top_wall - spot)/spot:+.2%}`)" if top_wall else "• Major Wall: None")

            with c2:
                st.markdown("**Downside (Long Liquidations)**")
                st.write(f"• Near Magnet: **${near_bot:,.0f}** (`{(near_bot - spot)/spot:+.2%}`)" if near_bot else "• Near Magnet: None within -6%")
                st.write(f"• Major Wall: **${bot_wall:,.0f}** (`{(bot_wall - spot)/spot:+.2%}`)" if bot_wall else "• Major Wall: None")

            # Clean Heatmap-first Verdict
            if imb >= 0.08:
                st.success(f"**BULLISH LIQUIDITY PULL (`{imb:+.2f}`):** Stronger nearby short liquidations above — upside sweep favored toward **${near_top:,.0f}**." if near_top else f"**BULLISH LIQUIDITY PULL (`{imb:+.2f}`):** Stronger liquidity concentration above spot.")
            elif imb <= -0.08:
                st.error(f"**BEARISH LIQUIDITY PULL (`{imb:+.2f}`):** Stronger nearby long liquidations below — downside sweep favored toward **${near_bot:,.0f}**." if near_bot else f"**BEARISH LIQUIDITY PULL (`{imb:+.2f}`):** Stronger liquidity concentration below spot.")
            else:
                st.info(f"**BALANCED HEATMAP (`{imb:+.2f}`):** Equal liquidity distribution above and below — expect range-bound action until new leverage builds.")

            st.divider()
            st.subheader("Daily Log (Copy & Paste for Backtest)")
            art_time = datetime.now(timezone(timedelta(hours=-3))).strftime("%Y-%m-%d %H:%M ART")
            n_top_str = f"{near_top:.0f}" if near_top else "None"
            n_bot_str = f"{near_bot:.0f}" if near_bot else "None"
            fr_str = f"{funding_pct:+.4f}%" if funding_pct is not None else "N/A"
            
            log_line = f"{art_time} | Spot: {spot:.2f} | Bias: {imb:+.2f} | FR: {fr_str} | Top: {n_top_str} | Bot: {n_bot_str}"
            st.code(log_line, language="text")

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
