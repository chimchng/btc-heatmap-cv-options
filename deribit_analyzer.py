import requests
import pandas as pd
from datetime import datetime, timezone

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json"
}

def _parse_expiry_date(exp_str):
    """Converts OKX ('261227') or Deribit ('27DEC26') expiry strings to datetime."""
    try:
        if exp_str.isdigit() and len(exp_str) == 6:
            return datetime.strptime(exp_str, "%y%m%d").replace(tzinfo=timezone.utc)
        return datetime.strptime(exp_str, "%d%b%y").replace(tzinfo=timezone.utc)
    except Exception:
        return None

def get_btc_index_price():
    """Fetches current BTC spot price from Deribit, falling back to Coinbase."""
    try:
        host = "https://deribit.com"
        path = "/api/v2/public/get_index_price?index_name=btc_usd"
        resp = requests.get(host + path, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        return float(resp.json()["result"]["index_price"])
    except Exception:
        host = "https://coinbase.com"
        path = "/v2/prices/BTC-USD/spot"
        cb = requests.get(host + path, headers=HEADERS, timeout=8).json()
        return float(cb["data"]["amount"])

def get_options_chain():
    """Fetches active future BTC options OI (filtering out expired contracts)."""
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    data = []

    try:
        host = "https://deribit.com"
        path = "/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"
        resp = requests.get(host + path, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        for item in resp.json()["result"]:
            parts = item["instrument_name"].split("-")
            if len(parts) == 4:
                dt = _parse_expiry_date(parts[1])
                if dt and dt >= today_start:
                    data.append({
                        "instrument": item["instrument_name"],
                        "expiry": parts[1],
                        "expiry_dt": dt,
                        "strike": float(parts[2]),
                        "type": parts[3],
                        "oi": float(item["open_interest"])
                    })
    except Exception:
        host = "https://okx.com"
        path = "/api/v5/public/open-interest?instType=OPTION&uly=BTC-USD"
        resp = requests.get(host + path, headers=HEADERS, timeout=10).json()
        for item in resp.get("data", []):
            parts = item["instId"].split("-")
            if len(parts) == 5:
                dt = _parse_expiry_date(parts[2])
                if dt and dt >= today_start:
                    data.append({
                        "instrument": item["instId"],
                        "expiry": parts[2],
                        "expiry_dt": dt,
                        "strike": float(parts[3]),
                        "type": parts[4],
                        "oi": float(item["oi"])
                    })

    df = pd.DataFrame(data)
    if not df.empty:
        df = df.sort_values("expiry_dt").reset_index(drop=True)
    return df

def calculate_max_pain(df, target_expiry=None):
    """Calculates Max Pain for a specific expiry or the highest-OI active expiry."""
    if df.empty:
        raise ValueError("No active options contracts found.")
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
    """Estimates Positive vs Negative Gamma regime within +/- 5% of spot."""
    near_df = df[(df["strike"] >= spot_price * 0.95) & (df["strike"] <= spot_price * 1.05)].copy()
    call_oi = near_df[near_df["type"] == "C"]["oi"].sum()
    put_oi = near_df[near_df["type"] == "P"]["oi"].sum()
    
    net_gex_score = (call_oi - put_oi) / (call_oi + put_oi + 1e-6)
    regime = "POSITIVE GAMMA (+GEX / Range-bound)" if net_gex_score > 0 else "NEGATIVE GAMMA (-GEX / Explosive)"
    return regime, round(net_gex_score, 3)

      
    
