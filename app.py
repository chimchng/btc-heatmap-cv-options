import streamlit as st
import tempfile
import os
from deribit_analyzer import get_btc_index_price, get_options_chain, calculate_max_pain, estimate_net_gex_regime
from heatmap_cv import analyze_heatmap_auto

st.set_page_config(page_title="BTC Liquidity & Options Radar", layout="centered")

st.title("BTC Predictor: Liquidation Heatmap + Deribit Options")
st.markdown("Upload a cropped screenshot of the **CoinGlass Liquidation Heatmap** (make sure to include the right-hand price axis).")

uploaded_file = st.file_uploader("Select or drag & drop your screenshot (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Heatmap", use_container_width=True)
    
    with st.spinner("Fetching live Deribit options and scanning heatmap with OCR..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            spot = get_btc_index_price()
            df_options = get_options_chain()
            max_pain, expiry = calculate_max_pain(df_options)
            gex_regime, gex_score = estimate_net_gex_regime(df_options, spot)

            cv_data = analyze_heatmap_auto(tmp_path, spot)
            imb = cv_data["imbalance_ratio"]

            st.caption(f"OCR Scale Detected ({cv_data['labels_found']} labels): Top **${cv_data['price_top']:,.0f}** | Bottom **${cv_data['price_bottom']:,.0f}**")
            st.divider()
            
            col1, col2, col3 = st.columns(3)
            col1.metric("BTC Spot (Deribit)", f"${spot:,.2f}")
            col2.metric(f"Max Pain ({expiry})", f"${max_pain:,.0f}")
            col3.metric("Heatmap Bias", f"{imb:+.2f}")

            st.subheader("Liquidity Magnets & Dealer Hedging")
            st.write(f"• **Market Maker Regime (GEX):** {gex_regime} (`{gex_score}`)")
            st.write(f"• **Upper Magnet (Shorts):** `${cv_data['top_magnet']}`")
            st.write(f"• **Lower Magnet (Longs):** `${cv_data['bottom_magnet']}`")

            if imb > 0.25 and gex_score < 0:
                st.success("**STRONG BULLISH SIGNAL:** Heavy liquidity above + Negative Gamma (probable upside acceleration).")
            elif imb < -0.25 and gex_score < 0:
                st.error("**STRONG BEARISH SIGNAL:** Heavy liquidity below + Negative Gamma (probable downside cascade).")
            elif abs(imb) > 0.25 and gex_score > 0:
                st.warning("**RANGE / POTENTIAL REJECTION:** Liquidity clustered at extremes, but Positive Gamma will dampen volatility.")
            else:
                st.info(f"**NEUTRAL:** No clear liquidity imbalance. Gravitational pull toward Max Pain (`${max_pain:,.0f}`).")

        except Exception as e:
            st.error(f"Processing error: {e}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
