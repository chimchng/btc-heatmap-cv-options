import requests
import pandas as pd
from datetime import datetime, timezone

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json"
}

def _to_yymmdd(exp_str):
    """Normalizes '261227' or '27DEC26' into integer 261227 for exact chronological comparison."""
    try:
        if exp_str.isdigit() and len(exp_str) == 6:
            return int(exp_str)
        dt = datetime.strptime(exp_str, "%d%b%y")
        return int(dt.strftime("%y%m%d"))
    except Exception:
        return 0

def get_btc_index_price():
    """Fetches current BTC spot price."""
    try:
        host = "https://binance.com"
        path = "/api/v3/ticker/price?symbol=BTCUSDT"
        resp = requests.get(host + path, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        return float(resp.json()["price"])
    except Exception:
        host = "https://coinbase.com"
        path = "/v2/prices/BTC-USD/spot"
        cb = requests.get(host + path, headers=HEADERS, timeout=8).json()
        return float(cb["data"]["amount"])

def get_options_chain():
    """Fetches strictly active (today or future) BTC options Open Interest."""
    today_int = int(datetime.now(timezone.utc).strftime("%y%m%d"))
    data = []

    # 1. Try OKX Public Options API (works reliably on US cloud servers)
    try:
        host = "https://okx.com"
        path = "/api/v5/public/open-interest?instType=OPTION&uly=BTC-USD"
        resp = requests.get(host + path, headers=HEADERS, timeout=10).json()
        for item in resp.get("data", []):
            parts = item["instId"].split("-")
            if len(parts) == 5:
                exp_str = parts[2]
                exp_int = _to_yymmdd(exp_str)
                oi_val = float(item["oi"])
                # Strictly exclude anything before today's YYMMDD and empty strikes
                if exp_int >= today_int and oi_val > 0:
                    data.append({
                        "instrument": item["instId"],
                        "expiry": exp_str,
                        "expiry_int": exp_int,
                        "strike": float(parts[3]),
                        "type": parts[4],
                        "oi": oi_val
                    })
    except Exception:
        data = []

    # 2. Fallback to Deribit if running locally outside US
    if not data:
        host = "https://deribit.com"
        path = "/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"
        resp = requests.get(host + path, headers=HEADERS, timeout=8).json()
        for item in resp.get("result", []):
            parts = item["instrument_name"].split("-")
            if len(parts) == 4:
                exp_str = parts[1]
                exp_int = _to_yymmdd(exp_str)
                oi_val = float(item["open_interest"])
                if exp_int >= today_int and oi_val > 0:
                    data.append({
                        "instrument": item["instrument_name"],
                        "expiry": exp_str,
                        "expiry_int": exp_int,
                        "strike": float(parts[2]),
                        "type": parts[3],
                        "oi": oi_val
                    })

    df = pd.DataFrame(data)
    if not df.empty:
        # Keep only liquid expirations with meaningful open interest
        exp_totals = df.groupby("expiry")["oi"].sum()
        liquid_exps = exp_totals[exp_totals >= 10].index
        df = df[df["expiry"].isin(liquid_exps)]
        df = df.sort_values("expiry_int").reset_index(drop=True)
    return df

def calculate_max_pain(df, target_expiry=None, spot_price=None):
    """Calculates Max Pain within +/- 25% of spot price."""
    if df.empty:
        raise ValueError("No active liquid options expirations found.")
    if not target_expiry:
        target_expiry = df.groupby("expiry")["oi"].sum().idxmax()
    
    sub = df[df["expiry"] == target_expiry].copy()
    if spot_price:
        filtered = sub[(sub["strike"] >= spot_price * 0.75) & (sub["strike"] <= spot_price * 1.25)]
        if not filtered.empty:
            sub = filtered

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
