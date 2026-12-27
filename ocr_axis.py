import cv2
import pytesseract
import numpy as np
import re

def extract_y_axis_scale(image_path, axis_width_ratio=0.14):
    """
    Reads price labels from the right Y-axis (last 14% of image width)
    and fits a linear regression to map any Y-pixel to an exact price.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("Could not read the uploaded image.")

    height, width, _ = img.shape
    split_x = int(width * (1.0 - axis_width_ratio))
    axis_crop = img[:, split_x:]
    chart_crop = img[:, :split_x]

    # Preprocessing for Tesseract: grayscale, 3x upscale, and binary thresholding
    gray = cv2.cvtColor(axis_crop, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(enlarged, 120, 255, cv2.THRESH_BINARY)

    # Extract text along with bounding box coordinates
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.,'
    data = pytesseract.image_to_data(thresh, config=custom_config, output_type=pytesseract.Output.DICT)

    detected_points = []
    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])
        if conf > 40 and text:
            clean_text = re.sub(r'[^\d.]', '', text)
            try:
                price = float(clean_text)
                # Filter out noise and non-BTC price numbers
                if 10000 < price < 500000:
                    y_center = (data['top'][i] + data['height'][i] / 2.0) / 3.0
                    detected_points.append((y_center, price))
            except ValueError:
                continue

    if len(detected_points) < 2:
        raise ValueError("Not enough valid price labels detected on the right axis. Please crop closer to the chart.")

    # Fit a linear scale (price = slope * y + intercept) to handle label overlaps cleanly
    y_coords = np.array([p[0] for p in detected_points])
    prices = np.array([p[1] for p in detected_points])
    slope, intercept = np.polyfit(y_coords, prices, 1)
    
    price_top = intercept
    price_bottom = slope * height + intercept

    return chart_crop, round(price_top, 2), round(price_bottom, 2), len(detected_points)
