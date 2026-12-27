import cv2
import numpy as np
from ocr_axis import extract_y_axis_scale

def analyze_heatmap_auto(image_path, current_price):
    """
    Automatically detects Dark Mode (Model 1/2) vs Light Mode (Model 3)
    and isolates only the strongest institutional liquidity walls.
    """
    chart_crop, price_top, price_bottom, labels_found = extract_y_axis_scale(image_path, current_price)

    height, width, _ = chart_crop.shape
    recent_slice = chart_crop[:, int(width * 0.92):]
    
    hsv = cv2.cvtColor(recent_slice, cv2.COLOR_BGR2HSV)
    
    # Detect Light Mode (Model 3) vs Dark Mode (Model 1/2)
    median_brightness = np.median(hsv[:, :, 2])
    if median_brightness > 170:
        intensity_profile = np.mean(hsv[:, :, 1], axis=1)
    else:
        intensity_profile = np.mean(hsv[:, :, 2], axis=1)

    prices = np.linspace(price_top, price_bottom, height)
    
    # Focus ONLY on the top 8% hottest liquidity clusters (ignores medium green noise)
    threshold = np.percentile(intensity_profile, 92)
    hot_indices = np.where(intensity_profile >= threshold)[0]
    
    liquidity_above = 0.0
    liquidity_below = 0.0
    hot_zones = []

    for idx in hot_indices:
        p = prices[idx]
        # Square the intensity so bright yellow walls outweigh moderate green bands
        weight = float(intensity_profile[idx]) ** 2
        if p > current_price:
            liquidity_above += weight
        else:
            liquidity_below += weight
        hot_zones.append((p, weight))

    total_liq = liquidity_above + liquidity_below + 1e-6
    imbalance_ratio = (liquidity_above - liquidity_below) / total_liq
    
    above_zones = [z for z in hot_zones if z[0] > current_price]
    below_zones = [z for z in hot_zones if z[0] <= current_price]
    
    top_magnet = max(above_zones, key=lambda x: x[1])[0] if above_zones else None
    bottom_magnet = max(below_zones, key=lambda x: x[1])[0] if below_zones else None

    return {
        "price_top": price_top,
        "price_bottom": price_bottom,
        "labels_found": labels_found,
        "imbalance_ratio": round(imbalance_ratio, 3),
        "top_magnet": round(top_magnet, 2) if top_magnet else None,
        "bottom_magnet": round(bottom_magnet, 2) if bottom_magnet else None
    }
