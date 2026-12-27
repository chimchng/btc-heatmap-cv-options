import requests
import pandas as pd

DERIBIT_URL = "https://deribit.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json"
}

def get_btc_index_price():
    """Fetches the current BTC index price from Deribit (with Coinbase fallback)."""
    try:
        resp = requests.get(f"{DERIBIT_URL}/get_index_price?index_name=btc_usd", headers=HEADERS, timeout=10)
        resp.raise_for_status()
        return resp.json()["result"]["index_price"]
    except Exception:
        # Fallback to Coinbase public spot price if cloud IP is geo-restricted by Deribit
        cb = requests.get("https://coinbase.com", timeout=10).json()
        return float(cb["data"]["amount"])

def get_options_chain():
    """Fetches all active BTC options contracts and their open interest."""
    resp = requests.get(f"{DERIBIT_URL}/get_book_summary_by_currency?currency=BTC&kind=option", headers=HEADERS, timeout=10)
    resp.raise_for_status()
    data = []
    for item in resp.json()["result"]:
        parts = item["instrument_name"].split("-")
        if len(parts) == 4:
            data.append({
                "instrument": item["instrument_name"],
                "expiry": parts[1],
                "strike": float(parts[2]),
                "type": parts[3], # 'C' (Call) or 'P' (Put)
                "oi": item["open_interest"]
            })
    return pd.DataFrame(data)

def calculate_max_pain(df, target_expiry=None):
    """Calculates the Max Pain strike price for the highest-OI expiration date."""
    if not target_expiry:
        target_expiry = df.groupby("expiry")["oi"].sum().idxmax()
    
    sub = df[df["expiry"] == target_expiry]
    strikes = sorted(sub["strike"].unique())
    
    min_pain = float("inf")
    max_pain_strike = None
    
    for s in strikes:
        calls = sub[sub["type"] == "C"]
        puts = sub[sub["type"] == "P"]
        
        call_pain = ((s - calls["strike"]).clip(lower=0) * calls["oi"]).sum()
        put_pain = ((puts["strike"] - s).clip(lower=0) * puts["oi"]).sum()
        total_pain = call_pain + put_pain
        
        if total_pain < min_pain:
            min_pain = total_pain
            max_pain_strike = s
            
    return max_pain_strike, target_expiry

def estimate_net_gex_regime(df, spot_price):
    """
    Estimates whether market makers are in Positive Gamma (volatility dampener)
    or Negative Gamma (volatility accelerator) within +/- 5% of spot price.
    """
    near_df = df[(df["strike"] >= spot_price * 0.95) & (df["strike"] <= spot_price * 1.05)].copy()
    call_oi = near_df[near_df["type"] == "C"]["oi"].sum()
    put_oi = near_df[near_df["type"] == "P"]["oi"].sum()
    
    net_gex_score = (call_oi - put_oi) / (call_oi + put_oi + 1e-6)
    regime = "POSITIVE GAMMA (+GEX / Range-bound)" if net_gex_score > 0 else "NEGATIVE GAMMA (-GEX / Explosive)"
    return regime, round(net_gex_score, 3)
