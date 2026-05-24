import cv2
import numpy as np
from dataclasses import dataclass

TARGET_W = 100
TARGET_H = 100

H_BINS = 12
S_BINS = 4
V_BINS = 4

@dataclass
class FruitFeatures:
    area_ratio: float
    aspect_ratio: float
    solidity: float
    circularity: float
    norm_w: float
    norm_h: float
    edge_density: float
    h_bin0: float
    h_bin1: float
    h_bin2: float
    h_bin3: float
    h_bin4: float
    h_bin5: float
    h_bin6: float
    h_bin7: float
    h_bin8: float
    h_bin9: float
    h_bin10: float
    h_bin11: float
    s_bin0: float
    s_bin1: float
    s_bin2: float
    s_bin3: float
    v_bin0: float
    v_bin1: float
    v_bin2: float
    v_bin3: float


def _detect_bg_type(img_gray: np.ndarray) -> str:
    corners = [
        img_gray[0:10, 0:10],
        img_gray[0:10, -10:],
        img_gray[-10:, 0:10],
        img_gray[-10:, -10:],
    ]
    flat = np.concatenate([c.flatten() for c in corners])
    bg_mean = float(np.mean(flat))
    bg_std = float(np.std(flat))

    if bg_mean > 200 and bg_std < 20:
        return "white"
    elif bg_mean < 80:
        return "dark"
    else:
        return "complex"


def _segment_white(img_bgr: np.ndarray, img_gray: np.ndarray) -> np.ndarray:
    img_filtered = cv2.bilateralFilter(img_gray, d=7, sigmaColor=50, sigmaSpace=50)
    _, mask_gray = cv2.threshold(
        img_filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, mask_sat = cv2.threshold(img_hsv[:, :, 1], 25, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_or(mask_gray, mask_sat)


def _segment_dark(img_bgr: np.ndarray, img_gray: np.ndarray) -> np.ndarray:
    img_filtered = cv2.bilateralFilter(img_gray, d=7, sigmaColor=50, sigmaSpace=50)
    _, mask_gray = cv2.threshold(
        img_filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, mask_sat = cv2.threshold(img_hsv[:, :, 1], 25, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_or(mask_gray, mask_sat)


def _segment_grabcut(img_bgr: np.ndarray) -> np.ndarray | None:
    h, w = img_bgr.shape[:2]
    margin_x = max(int(w * 0.15), 1)
    margin_y = max(int(h * 0.15), 1)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask_gc = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(img_bgr, mask_gc, rect, bgd_model, fgd_model,
                    iterCount=5, mode=cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg_mask = np.where(
        (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    if int(np.sum(fg_mask > 0)) < 500:
        return None

    return fg_mask


def _segment_fruit(img_bgr: np.ndarray, img_gray: np.ndarray,
                   bg_type: str) -> np.ndarray | None:
    if bg_type == "white":
        mask = _segment_white(img_bgr, img_gray)
    elif bg_type == "dark":
        mask = _segment_dark(img_bgr, img_gray)
    else:
        mask = _segment_grabcut(img_bgr)
        if mask is None:
            return None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def extract_features(img_path: str, debug: bool = False) -> FruitFeatures | None:
    img_raw = cv2.imread(img_path)
    if img_raw is None:
        return None

    img_bgr = cv2.resize(img_raw, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    total_pixels = TARGET_W * TARGET_H
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    bg_type = _detect_bg_type(img_gray)
    if debug:
        print(f"[bg_type] {img_path}: {bg_type}")

    mask = _segment_fruit(img_bgr, img_gray, bg_type)
    if mask is None:
        if debug:
            print(f"[rejected] segment failed: {img_path}")
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    if area < 100:
        return None

    hull = cv2.convexHull(largest_contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0

    perimeter = cv2.arcLength(largest_contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

    min_solidity = 0.40 if bg_type == "complex" else 0.50
    if solidity < min_solidity or circularity < 0.08:
        if debug:
            print(f"[rejected] solidity={solidity:.2f} circularity={circularity:.2f}")
        return None

    mask_filled = np.zeros_like(mask)
    cv2.drawContours(mask_filled, [largest_contour], -1, 255, -1)

    rect = cv2.minAreaRect(largest_contour)
    _, (rect_w, rect_h), _ = rect
    rect_w = max(rect_w, 1.0)
    rect_h = max(rect_h, 1.0)

    side_long = max(rect_w, rect_h)
    side_short = min(rect_w, rect_h)

    aspect_ratio = side_long / side_short
    norm_w = side_long / float(TARGET_W)
    norm_h = side_short / float(TARGET_H)
    area_ratio = area / total_pixels

    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    fruit_pixels = mask_filled > 0

    h_pixels = img_hsv[:, :, 0][fruit_pixels]
    s_pixels = img_hsv[:, :, 1][fruit_pixels]
    v_pixels = img_hsv[:, :, 2][fruit_pixels]

    if len(h_pixels) == 0:
        return None

    h_hist, _ = np.histogram(h_pixels, bins=H_BINS, range=(0, 180))
    h_hist = h_hist.astype(float) / len(h_pixels)

    s_hist, _ = np.histogram(s_pixels, bins=S_BINS, range=(0, 255))
    s_hist = s_hist.astype(float) / len(h_pixels)

    v_hist, _ = np.histogram(v_pixels, bins=V_BINS, range=(0, 255))
    v_hist = v_hist.astype(float) / len(h_pixels)

    img_filtered_gray = cv2.bilateralFilter(img_gray, d=7, sigmaColor=50, sigmaSpace=50)
    sobel_x = cv2.Sobel(img_filtered_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_filtered_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    mag_max = sobel_mag.max()
    if mag_max > 0:
        sobel_norm = np.uint8(np.clip((sobel_mag / mag_max) * 255, 0, 255))
    else:
        sobel_norm = np.zeros_like(img_filtered_gray, dtype=np.uint8)

    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner_mask = cv2.erode(mask_filled, kernel_erode, iterations=1)
    inner_area = float(np.sum(inner_mask > 0))

    sobel_roi = cv2.bitwise_and(sobel_norm, sobel_norm, mask=inner_mask)
    edge_count = int(np.sum(sobel_roi > 50))
    edge_density = edge_count / inner_area if inner_area > 0 else 0.0

    return FruitFeatures(
        area_ratio=round(area_ratio, 4),
        aspect_ratio=round(aspect_ratio, 4),
        solidity=round(solidity, 4),
        circularity=round(circularity, 4),
        norm_w=round(norm_w, 4),
        norm_h=round(norm_h, 4),
        edge_density=round(edge_density, 5),
        h_bin0=round(h_hist[0], 4),
        h_bin1=round(h_hist[1], 4),
        h_bin2=round(h_hist[2], 4),
        h_bin3=round(h_hist[3], 4),
        h_bin4=round(h_hist[4], 4),
        h_bin5=round(h_hist[5], 4),
        h_bin6=round(h_hist[6], 4),
        h_bin7=round(h_hist[7], 4),
        h_bin8=round(h_hist[8], 4),
        h_bin9=round(h_hist[9], 4),
        h_bin10=round(h_hist[10], 4),
        h_bin11=round(h_hist[11], 4),
        s_bin0=round(s_hist[0], 4),
        s_bin1=round(s_hist[1], 4),
        s_bin2=round(s_hist[2], 4),
        s_bin3=round(s_hist[3], 4),
        v_bin0=round(v_hist[0], 4),
        v_bin1=round(v_hist[1], 4),
        v_bin2=round(v_hist[2], 4),
        v_bin3=round(v_hist[3], 4),
    )