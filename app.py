import streamlit as st
import tempfile
import os
import cv2
import numpy as np
from deribit_analyzer import get_btc_index_price, get_options_chain, calculate_max_pain, estimate_net_gex_regime

st.set_page_config(page_title="BTC Liquidity & Options Radar", page_icon="📡", layout="centered")

st.title("BTC Predictor: Liquidation Heatmap + Deribit Options")
st.markdown("Upload a **CoinGlass Liquidation Heatmap** image and set the top/bottom price visible on the Y-axis.")

uploaded_file = st.file_uploader("Select or drag & drop your screenshot (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Heatmap", use_container_width=True)

    with st.spinner("Fetching live BTC spot & options chain..."):
        spot = get_btc_index_price()
        df_options = get_options_chain()
        max_pain, expiry = calculate_max_pain(df_options)
        gex_regime, gex_score = estimate_net_gex_regime(df_options, spot)

    # Clean, exact Y-axis scale inputs (pre-filled near live spot, 100% under your control)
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
            # Ignore right 12% (price labels) and look at rightmost 8% of the chart area
            chart_crop = img[:, :int(width * 0.88)]
            recent_slice = chart_crop[:, int(chart_crop.shape[1] * 0.90):]

            hsv = cv2.cvtColor(recent_slice, cv2.COLOR_BGR2HSV)
            # Auto-detect light (Model 3) vs dark (Model 1/2)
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
            col1, col2, col3 = st.columns(3)
            col1.metric("BTC Spot", f"${spot:,.2f}")
            col2.metric(f"Max Pain ({expiry})", f"${max_pain:,.0f}")
            col3.metric("Heatmap Bias", f"{imb:+.2f}")

            st.subheader("Liquidity Magnets & Dealer Hedging")
            st.write(f"• **Market Maker Regime (GEX):** {gex_regime} (`{gex_score}`)")
            st.write(f"• **Upper Magnet (Shorts):** `${top_magnet:,.2f}`" if top_magnet else "• **Upper Magnet (Shorts):** None in range")
            st.write(f"• **Lower Magnet (Longs):** `${bottom_magnet:,.2f}`" if bottom_magnet else "• **Lower Magnet (Longs):** None in range")

            if imb > 0.25 and gex_score < 0:
                st.success("**STRONG BULLISH SIGNAL:** Heavy liquidity above + Negative Gamma (probable upside acceleration).")
            elif imb < -0.25 and gex_score < 0:
                st.error("**STRONG BEARISH SIGNAL:** Heavy liquidity below + Negative Gamma (probable downside cascade).")
            elif abs(imb) > 0.25 and gex_score > 0:
                st.warning("**RANGE / POTENTIAL REJECTION:** Liquidity clustered at extremes, but Positive Gamma will dampen volatility.")
            else:
                st.info(f"**NEUTRAL:** No clear liquidity imbalance. Gravitational pull toward Max Pain (`${max_pain:,.0f}`).")

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
          
