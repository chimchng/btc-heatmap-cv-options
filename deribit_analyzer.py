import requests
import pandas as pd

DERIBIT_URL = "https://deribit.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json"
}

def get_btc_index_price():
    """Fetches the current BTC index price from Deribit public API."""
    resp = requests.get(f"{DERIBIT_URL}/get_index_price?index_name=btc_usd", headers=HEADERS, timeout=10)
    resp.raise_for_status()
    return resp.json()["result"]["index_price"]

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
                "type": parts[3],
                "oi": item["open_interest"]
            })
    return pd.DataFrame(data)
