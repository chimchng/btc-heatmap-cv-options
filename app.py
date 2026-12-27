import streamlit as st
import tempfile
import os
import cv2
import numpy as np
from deribit_analyzer import get_btc_index_price, get_options_chain, calculate_max_pain, estimate_net_gex_regime

st.set_page_config(page_title="BTC 24h Liquidity & Options Radar", page_icon="📡", layout="centered")

st.title("BTC 24h Predictor: Heatmap + Daily Options")
st.markdown("Upload a **24h CoinGlass Liquidation Heatmap** image and calibrate the Y-axis to measure **proximity-weighted intraday liquidity** against **24h Options Max Pain**.")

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
            threshold = np.percentile(intensity_profile, 85)
            hot_indices = np.where(intensity_profile >= threshold)[0]

            gravity_above = 0.0
            gravity_below = 0.0
            hot_zones = []

            for idx in hot_indices:
                p = prices[idx]
                dist_pct = abs(p - spot) / spot
                # Ignore tiny noise right on top of current candle (< 0.3%)
                if dist_pct < 0.003:
                    continue
                
                # Proximity-weighted intensity: closer liquidity exerts stronger pull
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

            # Strongest absolute walls vs. Closest intraday magnets (within +/- 6%)
            top_wall = max(above_zones, key=lambda x: x[1])[0] if above_zones else None
            bot_wall = max(below_zones, key=lambda x: x[1])[0] if below_zones else None

            near_above = [z for z in above_zones if z[3] <= 0.06]
            near_below = [z for z in below_zones if z[3] <= 0.06]
            near_top = max(near_above, key=lambda x: x[2])[0] if near_above else None
            near_bot = max(near_below, key=lambda x: x[2])[0] if near_below else None

            st.divider()
            
            m1, m2, m3 = st.columns(3)
            m1.metric("BTC Spot Price", f"${spot:,.2f}")
            m2.metric(f"24h Max Pain ({nearest_exp})", f"${mp_daily:,.0f}", delta=f"{mp_daily - spot:+,.0f}")
            m3.metric("24h Gravity Bias", f"{imb:+.2f}")

            st.subheader("Intraday Targets (±6%) vs. Major Walls")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Upside (Short Liquidations)**")
                if near_top:
                    st.write(f"• Near Magnet: **${near_top:,.0f}** (`{(near_top - spot)/spot:+.2%}`)")
                else:
                    st.write("• Near Magnet: None within +6%")
                if top_wall:
                    st.write(f"• Major Wall: **${top_wall:,.0f}** (`{(top_wall - spot)/spot:+.2%}`)")

            with c2:
                st.markdown("**Downside (Long Liquidations)**")
                if near_bot:
                    st.write(f"• Near Magnet: **${near_bot:,.0f}** (`{(near_bot - spot)/spot:+.2%}`)")
                else:
                    st.write("• Near Magnet: None within -6%")
                if bot_wall:
                    st.write(f"• Major Wall: **${bot_wall:,.0f}** (`{(bot_wall - spot)/spot:+.2%}`)")

            st.write(f"• **Market Maker Regime (GEX):** {gex_regime} (`{gex_score}`)")

            if imb > 0.20 and gex_score < 0:
                st.success("**BULLISH 24H BIAS:** Stronger nearby liquidity above + Negative Gamma (upside sweep favored).")
            elif imb < -0.20 and gex_score < 0:
                st.error("**BEARISH 24H BIAS:** Stronger nearby liquidity below + Negative Gamma (downside sweep favored).")
            elif abs(imb) > 0.20 and gex_score > 0:
                st.warning("**RANGE / REJECTION (24h):** Nearby liquidity present, but Positive Gamma will dampen breakouts.")
            else:
                st.info(f"**NEUTRAL / PINNING (24h):** Balanced nearby liquidity. Price likely pinned near 24h Max Pain (`${mp_daily:,.0f}`).")

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

          
