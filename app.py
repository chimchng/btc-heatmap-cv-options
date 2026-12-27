import streamlit as st
import tempfile
import os
import cv2
import numpy as np
from deribit_analyzer import get_btc_index_price, get_options_chain, calculate_max_pain, estimate_net_gex_regime

st.set_page_config(page_title="BTC 24h Liquidity & Options Radar", page_icon="📡", layout="centered")

st.title("BTC 24h Predictor: Heatmap + Daily Options")
st.markdown("Upload a **24h CoinGlass Liquidation Heatmap** image and calibrate the Y-axis to cross-reference intraday liquidity with the **Immediate (24h)** options Max Pain.")

uploaded_file = st.file_uploader("Select or drag & drop your 24h screenshot (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded 24h Heatmap", use_container_width=True)

    with st.spinner("Fetching live BTC spot & 24h options chain..."):
        spot = get_btc_index_price()
        df_options = get_options_chain()
        expiries = df_options.drop_duplicates("expiry")["expiry"].tolist()

    st.subheader("Y-Axis Price Calibration")
    c_top, c_bot = st.columns(2)
    price_top = c_top.number_input("Top Price on Chart ($)", value=float(round(spot * 1.15, -2)), step=500.0)
    price_bottom = c_bot.number_input("Bottom Price on Chart ($)", value=float(round(spot * 0.85, -2)), step=500.0)

    # Strictly Immediate / 24h expiration to match CoinGlass free 24h heatmap
    nearest_exp = expiries[0]
    mp_daily, _ = calculate_max_pain(df_options, nearest_exp, spot)
    gex_regime, gex_score = estimate_net_gex_regime(df_options, spot)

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
            recent_slice = chart_crop[:, int(chart_crop.shape[1] * 0.90):]

            hsv = cv2.cvtColor(recent_slice, cv2.COLOR_BGR2HSV)
            if np.median(hsv[:, :, 2]) > 170:
                intensity_profile = np.mean(hsv[:, :, 1], axis=1)
            else:
                intensity_profile = np.mean(hsv[:, :, 2], axis=1)

            prices = np.linspace(price_top, price_bottom, height)
            threshold = np.percentile(intensity_profile, 88)
            hot_indices = np.where(intensity_profile >= threshold)[0]

            liquidity_above = 0.0
            liquidity_below = 0.0
            hot_zones = []

            for idx in hot_indices:
                p = prices[idx]
                weight = float(intensity_profile[idx]) ** 2
                if p > spot:
                    liquidity_above += weight
                else:
                    liquidity_below += weight
                hot_zones.append((p, weight))

            total_liq = liquidity_above + liquidity_below + 1e-6
            imb = (liquidity_above - liquidity_below) / total_liq

            above_zones = [z for z in hot_zones if z[0] > spot]
            below_zones = [z for z in hot_zones if z[0] <= spot]

            top_magnet = max(above_zones, key=lambda x: x[1])[0] if above_zones else None
            bottom_magnet = max(below_zones, key=lambda x: x[1])[0] if below_zones else None

            st.divider()
            
            # 3 Aligned 24h Metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("BTC Spot Price", f"${spot:,.2f}")
            m2.metric(f"24h Max Pain ({nearest_exp})", f"${mp_daily:,.0f}", delta=f"{mp_daily - spot:+,.0f}")
            m3.metric("24h Heatmap Bias", f"{imb:+.2f}")

            st.subheader("Intraday Liquidity Magnets & Dealer Hedging")
            st.write(f"• **Market Maker Regime (GEX):** {gex_regime} (`{gex_score}`)")
            st.write(f"• **Upper Magnet (Shorts):** `${top_magnet:,.2f}`" if top_magnet else "• **Upper Magnet (Shorts):** None in range")
            st.write(f"• **Lower Magnet (Longs):** `${bottom_magnet:,.2f}`" if bottom_magnet else "• **Lower Magnet (Longs):** None in range")

            if imb > 0.25 and gex_score < 0:
                st.success("**STRONG BULLISH SIGNAL (24h):** Heavy liquidity above + Negative Gamma (probable upside sweep).")
            elif imb < -0.25 and gex_score < 0:
                st.error("**STRONG BEARISH SIGNAL (24h):** Heavy liquidity below + Negative Gamma (probable downside sweep).")
            elif abs(imb) > 0.25 and gex_score > 0:
                st.warning("**RANGE / REJECTION (24h):** Liquidity clustered at extremes, but Positive Gamma will dampen volatility.")
            else:
                st.info(f"**NEUTRAL / RANGE-BOUND (24h):** Balanced heatmap. Intraday pull toward 24h Max Pain (`${mp_daily:,.0f}`).")

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
         
