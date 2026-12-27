import requests
import pandas as pd
from datetime import datetime, timezone

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json"
}

def _parse_expiry_date(exp_str):
    """Converts '261227' or '27DEC26' expiry strings to UTC datetime."""
    try:
        if exp_str.isdigit() and len(exp_str) == 6:
            return datetime.strptime(exp_str, "%y%m%d").replace(tzinfo=timezone.utc)
        return datetime.strptime(exp_str, "%d%b%y").replace(tzinfo=timezone.utc)
    except Exception:
        return None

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
    """
    Fetches active BTC options Open Interest prioritizing Binance Options (eapi)
    so Max Pain matches Binance's options dashboard, with OKX fallback.
    """
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    data = []

    # 1. Try Binance Options Public API (matches Binance Max Pain directly)
    try:
        host = "https://binance.com"
        # Get active expirations from exchangeInfo
        info = requests.get(host + "/eapi/v1/exchangeInfo", headers=HEADERS, timeout=8).json()
        expirations = set()
        for sym in info.get("optionSymbols", []):
            if sym.get("underlying") == "BTCUSDT":
                parts = sym["symbol"].split("-") # Format: BTC-261227-49500-C
                if len(parts) == 4:
                    expirations.add(parts[1])

        for exp in sorted(expirations):
            dt = _parse_expiry_date(exp)
            if dt and dt >= today_start:
                oi_resp = requests.get(f"{host}/eapi/v1/openInterest?underlyingAsset=BTC&expiration={exp}", headers=HEADERS, timeout=8).json()
                if isinstance(oi_resp, list):
                    for item in oi_resp:
                        parts = item["symbol"].split("-")
                        if len(parts) == 4:
                            data.append({
                                "instrument": item["symbol"],
                                "expiry": parts[1],
                                "expiry_dt": dt,
                                "strike": float(parts[2]),
                                "type": parts[3],
                                "oi": float(item["sumOpenInterest"])
                            })
    except Exception:
        data = []

    # 2. Fallback to OKX Options if Binance eapi is geo-blocked on cloud server
    if not data:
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
        # Filter out illiquid ghost expirations (less than 5 total contracts/BTC OI)
        valid_exp = df.groupby("expiry")["oi"].sum()
        valid_exp = valid_exp[valid_exp > 5].index
        df = df[df["expiry"].isin(valid_exp)]
        df = df.sort_values("expiry_dt").reset_index(drop=True)
    return df

def calculate_max_pain(df, target_expiry=None, spot_price=None):
    """
    Calculates true Max Pain around active liquid strikes (+/- 25% of spot)
    so distant illiquid strikes never skew the minimum.
    """
    if df.empty:
        raise ValueError("No liquid active options contracts found.")
    if not target_expiry:
        target_expiry = df.groupby("expiry")["oi"].sum().idxmax()
    
    sub = df[df["expiry"] == target_expiry].copy()
    if spot_price:
        sub = sub[(sub["strike"] >= spot_price * 0.75) & (sub["strike"] <= spot_price * 1.25)]
    
    strikes = sorted(sub["strike"].unique())
    if not strikes:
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
   
