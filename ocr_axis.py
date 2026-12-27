import cv2
import pytesseract
import numpy as np
import re

def extract_y_axis_scale(image_path, axis_width_ratio=0.14):
    """
    Reads price labels from the right Y-axis (supports both light and dark themes)
    and fits a linear regression to map any Y-pixel to an exact price.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("Could not read the uploaded image.")

    height, width, _ = img.shape
    
    # Ignore top 12% (header) and bottom 10% (date axis) from CoinGlass exports
    top_margin = int(height * 0.12)
    bottom_margin = int(height * 0.90)
    trimmed_img = img[top_margin:bottom_margin, :]
    
    t_height, t_width, _ = trimmed_img.shape
    split_x = int(t_width * (1.0 - axis_width_ratio))
    axis_crop = trimmed_img[:, split_x:]
    chart_crop = trimmed_img[:, :split_x]

    # Preprocessing: grayscale + 3x upscale
    gray = cv2.cvtColor(axis_crop, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    
    # Automatic Otsu thresholding handles both white-background and dark-background charts
    _, thresh = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789,.'
    data = pytesseract.image_to_data(thresh, config=custom_config, output_type=pytesseract.Output.DICT)

    detected_points = []
    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])
        if conf > 35 and text:
            # Remove commas so "49,184" becomes "49184"
            clean_text = text.replace(',', '')
            clean_text = re.sub(r'[^\d.]', '', clean_text)
            try:
                price = float(clean_text)
                if 10000 < price < 500000:
                    y_center = (data['top'][i] + data['height'][i] / 2.0) / 3.0
                    detected_points.append((y_center, price))
            except ValueError:
                continue

    if len(detected_points) < 2:
        raise ValueError(f"Only detected {len(detected_points)} valid price labels on the right axis.")

    y_coords = np.array([p[0] for p in detected_points])
    prices = np.array([p[1] for p in detected_points])
    slope, intercept = np.polyfit(y_coords, prices, 1)
    
    price_top = intercept
    price_bottom = slope * t_height + intercept

    return chart_crop, round(price_top, 2), round(price_bottom, 2), len(detected_points)
