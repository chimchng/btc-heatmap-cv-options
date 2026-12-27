import streamlit as st
import tempfile
import os
import cv2
import numpy as np
from datetime import datetime, timezone, timedelta
from deribit_analyzer import (
    get_btc_index_price,
    get_live_market_microstructure,
    get_options_chain,
    calculate_max_pain,
    estimate_net_gex_regime
)

st.set_page_config(page_title="BTC Liquidity & Derivatives Radar", page_icon="📡", layout="centered")

st.title("BTC Predictor: Heatmap + Live Derivatives")
st.markdown("Cross-references a **CoinGlass Liquidation Heatmap** with live **Funding Rate, Open Interest, ±2% Order Book Depth, and 24h Options**.")

uploaded_file = st.file_uploader("Select or drag & drop your heatmap screenshot (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Heatmap", use_container_width=True)

    with st.spinner("Fetching live spot, perpetual futures, order book & options chain..."):
        spot = get_btc_index_price()
        micro = get_live_market_microstructure(spot)
        df_options = get_options_chain()
        expiries = df_options.drop_duplicates("expiry")["expiry"].tolist()

    st.subheader("Y-Axis Price Calibration")
    c_top, c_bot = st.columns(2)
    price_top = c_top.number_input("Top Price on Chart ($)", value=float(round(spot * 1.15, -2)), step=500.0)
    price_bottom = c_bot.number_input("Bottom Price on Chart ($)", value=float(round(spot * 0.85, -2)), step=500.0)

    nearest_exp = expiries[0]
    mp_daily, _ = calculate_max_pain(df_options, nearest_exp, spot)
    gex_regime, gex_score = estimate_net_gex_regime(df_options, spot)

    now_utc = datetime.now(timezone.utc)
    next_expiry_utc = now_utc.replace(hour=8, minute=0, second=0, microsecond=0)
    if now_utc >= next_expiry_utc:
        next_expiry_utc += timedelta(days=1)
    hours_to_expiry = (next_expiry_utc - now_utc).total_seconds() / 3600.0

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
            recent_slice = chart_crop[:, int(chart_crop.shape[1] * 0.65):]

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
            
            # Row 1: Core Spot, Heatmap & Options
            m1, m2, m3 = st.columns(3)
            m1.metric("BTC Spot Price", f"${spot:,.2f}")
            m2.metric("Heatmap Gravity Bias", f"{imb:+.2f}")
            m3.metric(f"24h Max Pain ({hours_to_expiry:.1f}h)", f"${mp_daily:,.0f}", delta=f"{mp_daily - spot:+,.0f}")

            # Row 2: Live Perpetuals & Order Book Microstructure
            st.subheader("Live Futures & Order Book Pressure")
            f1, f2, f3 = st.columns(3)
            fr = micro["funding_rate_pct"]
            ob_imb = micro["book_imbalance"]
            oi_btc = micro["open_interest_btc"]

            f1.metric("Funding Rate (8h)", f"{fr:+.4f}%", delta="Shorts crowded" if fr < 0 else ("Longs crowded" if fr > 0.015 else "Neutral"))
            f2.metric("Order Book (±2%)", f"{ob_imb:+.2f}", delta="Bid heavy" if ob_imb > 0.1 else ("Ask heavy" if ob_imb < -0.1 else "Balanced"))
            f3.metric("Perp Open Interest", f"{oi_btc:,.0f} BTC")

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

            st.write(f"• **Market Maker Regime (GEX):** {gex_regime} (`{gex_score}`)")

            # Multi-factor Composite Score combining Heatmap + Order Book + Funding Contrarian Signal
            funding_signal = -1.0 if fr > 0.015 else (1.0 if fr < -0.005 else 0.0)
            composite_score = (0.50 * imb) + (0.30 * ob_imb) + (0.20 * funding_signal)

            st.subheader("Composite Confluence Verdict")
            if composite_score >= 0.12:
                st.success(f"**BULLISH CONFLUENCE (`{composite_score:+.2f}`):** Liquidity pull + Order book / Funding pressure favor upside toward **${near_top:,.0f}**." if near_top else f"**BULLISH CONFLUENCE (`{composite_score:+.2f}`):** Multi-factor pressure favors upside.")
            elif composite_score <= -0.12:
                st.error(f"**BEARISH CONFLUENCE (`{composite_score:+.2f}`):** Liquidity pull + Order book / Funding pressure favor downside toward **${near_bot:,.0f}**." if near_bot else f"**BEARISH CONFLUENCE (`{composite_score:+.2f}`):** Multi-factor pressure favors downside.")
            else:
                st.info(f"**MIXED / NEUTRAL (`{composite_score:+.2f}`):** Heatmap, Order Book, and Funding are conflicting. Wait for alignment or watch 24h Max Pain (**${mp_daily:,.0f}**).")

            st.divider()
            st.subheader("Daily Log (Copy & Paste for Backtest)")
            art_time = datetime.now(timezone(timedelta(hours=-3))).strftime("%Y-%m-%d %H:%M ART")
            n_top_str = f"{near_top:.0f}" if near_top else "None"
            n_bot_str = f"{near_bot:.0f}" if near_bot else "None"
            
            log_line = (
                f"{art_time} | Spot: {spot:.2f} | Score: {composite_score:+.2f} | "
                f"Heat: {imb:+.2f} | OB: {ob_imb:+.2f} | FR: {fr:+.4f}% | "
                f"OI: {oi_btc:.0f} | GEX: {gex_score:+.3f} | Top: {n_top_str} | Bot: {n_bot_str}"
            )
            st.code(log_line, language="text")

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
     
