import cv2
import pytesseract
import numpy as np
import re

def extract_y_axis_scale(image_path, current_price, axis_width_ratio=0.14):
    """
    Reads price labels from the right Y-axis, strictly filtering out OCR digit errors
    and timestamp artifacts so the chart scale stays physically accurate.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("Could not read the uploaded image.")

    height, width, _ = img.shape
    
    # Ignore top header (8%) and bottom date/time bar (10%)
    top_margin = int(height * 0.08)
    bottom_margin = int(height * 0.90)
    trimmed_img = img[top_margin:bottom_margin, :]
    
    t_height, t_width, _ = trimmed_img.shape
    split_x = int(t_width * (1.0 - axis_width_ratio))
    axis_crop = trimmed_img[:, split_x:]
    chart_crop = trimmed_img[:, :split_x]

    gray = cv2.cvtColor(axis_crop, cv2.COLOR_BGR2GRAY)
    if np.median(gray) < 127:
        gray = cv2.bitwise_not(gray)

    enlarged = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789,.'
    data = pytesseract.image_to_data(thresh, config=custom_config, output_type=pytesseract.Output.DICT)

    # Tighter realistic bounds (+/- 18% around live spot price)
    min_valid_price = current_price * 0.82
    max_valid_price = current_price * 1.18

    detected_points = []
    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])
        if conf > 45 and text:
            clean_text = text.replace(',', '')
            clean_text = re.sub(r'[^\d.]', '', clean_text)
            try:
                price = float(clean_text)
                # Keep only clean axis tick marks (multiples of 100) within +/- 18% of spot
                if min_valid_price < price < max_valid_price and (price % 100 == 0):
                    y_center = (data['top'][i] + data['height'][i] / 2.0) / 3.0
                    detected_points.append((y_center, price))
            except ValueError:
                continue

    if len(detected_points) < 2:
        raise ValueError(f"Only detected {len(detected_points)} valid axis ticks near ${current_price:,.0f}. Try a slightly wider crop.")

    detected_points.sort(key=lambda x: x[0])
    slopes = []
    for i in range(len(detected_points)):
        for j in range(i + 1, len(detected_points)):
            dy = detected_points[j][0] - detected_points[i][0]
            if dy > 20:
                s = (detected_points[j][1] - detected_points[i][1]) / dy
                if s < 0:  # Price must strictly decrease as Y increases downward
                    slopes.append(s)

    if not slopes:
        y_coords = np.array([p[0] for p in detected_points])
        prices = np.array([p[1] for p in detected_points])
        slope, intercept = np.polyfit(y_coords, prices, 1)
    else:
        slope = float(np.median(slopes))
        intercepts = [p[1] - slope * p[0] for p in detected_points]
        intercept = float(np.median(intercepts))

    price_top = intercept
    price_bottom = slope * t_height + intercept

    return chart_crop, round(price_top, 2), round(price_bottom, 2), len(detected_points)

