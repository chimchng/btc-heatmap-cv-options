import cv2
import numpy as np
from ocr_axis import extract_y_axis_scale

def analyze_heatmap_auto(image_path, current_price):
    """
    Analyzes the rightmost slice (current time) of the heatmap in HSV space
    using Saturation (S) so it works on both light and dark background charts.
    """
    chart_crop, price_top, price_bottom, labels_found = extract_y_axis_scale(image_path)

    height, width, _ = chart_crop.shape
    recent_slice = chart_crop[:, int(width * 0.92):]
    
    # Use Saturation channel (channel 1): white/black backgrounds have ~0 saturation,
    # while yellow/green liquidity bars have high saturation.
    hsv = cv2.cvtColor(recent_slice, cv2.COLOR_BGR2HSV)
    intensity_profile = np.mean(hsv[:, :, 1], axis=1)
    prices = np.linspace(price_top, price_bottom, height)
    
    threshold = np.percentile(intensity_profile, 75)
    hot_indices = np.where(intensity_profile >= threshold)[0]
    
    liquidity_above = 0.0
    liquidity_below = 0.0
    hot_zones = []

    for idx in hot_indices:
        p = prices[idx]
        val = intensity_profile[idx]
        if p > current_price:
            liquidity_above += val
        else:
            liquidity_below += val
        hot_zones.append((p, val))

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
  
 
