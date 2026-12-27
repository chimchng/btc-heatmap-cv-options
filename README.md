# BTC 24h Liquidity & Options Confluence Radar 📡

> [!TIP]
> **🚀 Live Web App:** [Click here to open BTC Heatmap & Options Radar](https://btc-heatmap-cv-options-chim.streamlit.app/)





An open-source quantitative market microstructure tool that combines **Computer Vision (OpenCV)** on 24h CoinGlass Liquidation Heatmaps with **live 24h Options Chain data** (Max Pain & Gamma Exposure) to identify high-probability intraday Bitcoin liquidity sweeps and dealer hedging regimes.

---

##  Market Microstructure Theory Behind the Model

Short-term Bitcoin price action does not move at random; it gravitates toward pools of trapped leverage (**Futures**) and strikes where institutional market makers must neutralize their directional risk (**Options**). This tool models the interaction between those two forces over an aligned **24-hour intraday horizon**:

### 1. The "Liquidity Magnet" Effect (Futures Market)
In perpetual futures markets, thousands of traders operate with `10x–100x` leverage. Every leveraged position carries a forced liquidation price—effectively acting as a hidden market order waiting to be triggered.
* **Why price hunts clusters:** Large participants and market makers require deep counterparty liquidity to fill size without suffering slippage. Bright liquidity bands on a heatmap represent guaranteed pools of executable volume.
* **Proximity-Weighted Gravity Bias:** Inspired by gravitational pull, liquidity located `1%–2%` away from current spot price exerts significantly stronger intraday attraction than distant walls `8%–10%` away. The model weights pixel intensity inversely by percentage distance from spot to isolate realistic **24h Near Magnets (±6%)** from macro **Major Walls**.

### 2. Dealer Delta Hedging & Max Pain (Options Market)
While futures reveal where leveraged retail traders will get liquidated, options reveal how institutional **dealers** (option sellers) are mathematically forced to hedge their books:
* **24h Max Pain (The Anchor):** As daily options approach expiration, dealer hedging flows create a gravitational pull toward the strike price where the maximum dollar value of Calls and Puts expire worthless—often pinning price near equilibrium by settlement.
* **Gamma Exposure Regime (GEX — The Accelerator vs. Dampener):** Measures how aggressively dealers must buy or sell spot BTC as price moves:
  * **Positive Gamma (`+GEX`):** Dealers sell into rallies and buy into dips to stay delta-neutral, **dampening volatility** and keeping price range-bound.
  * **Negative Gamma (`-GEX`):** Dealers are forced to buy into rallies and sell into dips, **amplifying momentum** and fueling rapid liquidity cascades when a heatmap cluster is breached.

### 3. Two-Stage Intraday Synthesis
By aligning a **24h Liquidation Heatmap** with the **Immediate (24h) Options Expiration**, the system evaluates a two-step intraday sequence:
1. **The Sweep:** Proximity-weighted liquidity + Negative Gamma (`-GEX`) identifies which side (`Upside Shorts` vs. `Downside Longs`) offers the path of least resistance for an intraday stop-hunt.
2. **The Pin:** Once nearby liquidity is cleared, diminishing directional pressure allows **24h Max Pain** to pull price back toward balance into the daily close.

---

## 📊 24h Confluence Matrix

| 24h Gravity Bias | Options Regime (GEX) | Expected Intraday Behavior |
| :--- | :--- | :--- |
| **Bullish (`> +0.20`)** | **Negative Gamma (`-GEX`)** | **Upside Sweep:** Nearby short liquidations + dealer buying pressure favor an upside squeeze. |
| **Bearish (`< -0.20`)** | **Negative Gamma (`-GEX`)** | **Downside Sweep:** Nearby long liquidations + dealer selling pressure favor a downside cascade. |
| **Extreme (`> ±0.20`)** | **Positive Gamma (`+GEX`)** | **Range / Rejection:** Nearby liquidity may be wicked, but dealer hedging absorbs breakouts. |
| **Balanced (`-0.20` to `+0.20`)** | **Neutral** | **Mean Reversion / Pin:** Low directional edge; price tends to gravitate toward **24h Max Pain**. |

---

##  How to Use

## 🛠️ How to Use

## 🛠️ How to Use

1. Open the **Liquidation Heatmap** on CoinGlass and choose your setup based on market session:
   * **General / Range Sessions (Asia, Europe, Weekends):** Select **Model 3 (24 hour)** for cleaner, more stable structural liquidity walls with less short-term noise.
   * **Active Intraday / New York Session:** Select **Model 2 (12 hour)** to filter out stale liquidity from the previous day and capture fresh leveraged positions entering during high-volume hours.
2. Export or take a screenshot of the chart and upload it to the web app.
3. Enter the **Top Price** and **Bottom Price** visible on the chart's right-hand Y-axis to calibrate the pixel-to-price scale.
4. Review the **24h Gravity Bias**, **Near Magnets (±6%)**, **24h Max Pain**, and **GEX Regime**.


---

##  Local Installation

```bash
# 1. Clone the repository
git clone https://github.com
cd btc-heatmap-cv-options

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
streamlit run app.py
```

---

## ⚠️ Disclaimer & Forward Testing Notice

This project is an experimental quantitative research tool provided for **educational purposes only**. Static heatmap snapshots do not reflect real-time order cancellations or off-exchange hedging flows. Always validate signals through forward testing and proper risk management—nothing here constitutes financial or investment advice.

