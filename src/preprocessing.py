
import cv2
import numpy as np
import math
from dataclasses import dataclass
from skimage.feature import graycomatrix, graycoprops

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

    hu0: float
    hu1: float
    hu2: float
    hu3: float
    hu4: float
    hu5: float
    hu6: float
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


def apply_color_constancy(img):
    """Cân bằng ánh sáng bằng CLAHE để chống lóa/chống tối"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def get_hu_moments(contour):
    """Trích xuất 7 thông số hình dáng bất biến (Hu Moments)"""
    moments = cv2.moments(contour)
    hu_moments = cv2.HuMoments(moments).flatten()
    hu_log = []
    for h in hu_moments:
        if h != 0:
            hu_log.append(-1 * math.copysign(1.0, h) * math.log10(abs(h)))
        else:
            hu_log.append(0)
    return hu_log

def get_texture_features(gray_img, mask):
    """Trích xuất 4 thông số bề mặt/vỏ quả (GLCM)"""
    masked_gray = cv2.bitwise_and(gray_img, gray_img, mask=mask)
    glcm = graycomatrix(masked_gray, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    return [contrast, correlation, energy, homogeneity]

def _detect_bg_type(img_gray: np.ndarray) -> str:
    h, w = img_gray.shape
    c_w = max(int(w * 0.05), 5)
    c_h = max(int(h * 0.05), 5)
    corners = [
        img_gray[0:c_h, 0:c_w],
        img_gray[0:c_h, -c_w:],
        img_gray[-c_h:, 0:c_w],
        img_gray[-c_h:, -c_w:],
    ]
    flat = np.concatenate([c.flatten() for c in corners])
    bg_mean = float(np.mean(flat))
    bg_std = float(np.std(flat))

    if bg_mean > 190 and bg_std < 35:
        return "white"
    elif bg_mean < 80:
        return "dark"
    else:
        return "complex"

def _segment_white(img_bgr: np.ndarray, img_gray: np.ndarray) -> np.ndarray:
    img_filtered = cv2.bilateralFilter(img_gray, d=7, sigmaColor=50, sigmaSpace=50)
    _, mask_gray = cv2.threshold(img_filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, mask_sat = cv2.threshold(img_hsv[:, :, 1], 20, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_or(mask_gray, mask_sat)

def _segment_dark(img_bgr: np.ndarray, img_gray: np.ndarray) -> np.ndarray:
    img_filtered = cv2.bilateralFilter(img_gray, d=7, sigmaColor=50, sigmaSpace=50)
    _, mask_gray = cv2.threshold(img_filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, mask_sat = cv2.threshold(img_hsv[:, :, 1], 20, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_or(mask_gray, mask_sat)

def _segment_grabcut(img_bgr: np.ndarray) -> np.ndarray | None:
    h, w = img_bgr.shape[:2]
    border_pixels = []
    border_pixels.append(img_bgr[0:3, :].reshape(-1, 3))
    border_pixels.append(img_bgr[-3:, :].reshape(-1, 3))
    border_pixels.append(img_bgr[:, 0:3].reshape(-1, 3))
    border_pixels.append(img_bgr[:, -3:].reshape(-1, 3))
    border_flat = np.vstack(border_pixels)
    bg_mean_bgr = np.mean(border_flat, axis=0)
    
    dist_map = np.linalg.norm(img_bgr.astype(float) - bg_mean_bgr, axis=2)
    dist_norm = cv2.normalize(dist_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S = img_hsv[:, :, 1]
    
    saliency = cv2.addWeighted(S, 0.5, dist_norm, 0.5, 0)
    saliency = cv2.bilateralFilter(saliency, d=5, sigmaColor=30, sigmaSpace=30)
    
    _, thresh = cv2.threshold(saliency, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    rect = None
    if contours:
        largest_c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_c) > 400:
            x, y, w_box, h_box = cv2.boundingRect(largest_c)
            margin_w = int(w_box * 0.10)
            margin_h = int(h_box * 0.10)
            x_min = max(0, x - margin_w)
            y_min = max(0, y - margin_h)
            x_max = min(w, x + w_box + margin_w)
            y_max = min(h, y + h_box + margin_h)
            if (x_max - x_min) > 10 and (y_max - y_min) > 10:
                rect = (x_min, y_min, x_max - x_min, y_max - y_min)

    if rect is None:
        margin_x = max(int(w * 0.15), 1)
        margin_y = max(int(h * 0.15), 1)
        rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask_gc = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(img_bgr, mask_gc, rect, bgd_model, fgd_model, iterCount=5, mode=cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg_mask = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    if int(np.sum(fg_mask > 0)) < 150:
        return None

    return fg_mask

def _segment_fruit(img_bgr: np.ndarray, img_gray: np.ndarray, bg_type: str) -> np.ndarray:
    mask = None
    if bg_type == "white":
        mask = _segment_white(img_bgr, img_gray)
        if mask is None or np.sum(mask > 0) < 300:
            mask = _segment_grabcut(img_bgr)
    elif bg_type == "dark":
        mask = _segment_dark(img_bgr, img_gray)
        if mask is None or np.sum(mask > 0) < 300:
            mask = _segment_grabcut(img_bgr)
            
    if mask is None:
        mask = _segment_grabcut(img_bgr)

    if mask is None or np.sum(mask > 0) < 150:
        h, w = img_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (int(w * 0.35), int(h * 0.35))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def extract_features(img_path: str, debug: bool = False) -> FruitFeatures | None:
    img_raw = cv2.imread(img_path)
    if img_raw is None:
        return None


    h_orig, w_orig = img_raw.shape[:2]
    max_dim = 300
    if h_orig > w_orig:
        h_proc = max_dim
        w_proc = int(w_orig * (max_dim / h_orig))
    else:
        w_proc = max_dim
        h_proc = int(h_orig * (max_dim / w_orig))

    img_proc = cv2.resize(img_raw, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
    img_gray = cv2.cvtColor(img_proc, cv2.COLOR_BGR2GRAY)

    bg_type = _detect_bg_type(img_gray)
    mask = _segment_fruit(img_proc, img_gray, bg_type)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours = [np.array([[[w_proc//2, h_proc//2]], [[w_proc//2, h_proc//2]]])]

    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    if area < 50:
        h_m, w_m = img_proc.shape[:2]
        largest_contour = np.array([
            [[w_m//4, h_m//4]], [[3*w_m//4, h_m//4]],
            [[3*w_m//4, 3*h_m//4]], [[w_m//4, 3*h_m//4]]
        ])
        area = cv2.contourArea(largest_contour)

    hull = cv2.convexHull(largest_contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0

    perimeter = cv2.arcLength(largest_contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

    solidity = max(0.40, solidity)
    circularity = max(0.05, circularity)

    hu_features = get_hu_moments(largest_contour)

    mask_filled = np.zeros_like(mask)
    cv2.drawContours(mask_filled, [largest_contour], -1, 255, -1)

    rect = cv2.minAreaRect(largest_contour)
    _, (rect_w, rect_h), _ = rect
    rect_w = max(rect_w, 1.0)
    rect_h = max(rect_h, 1.0)

    side_long = max(rect_w, rect_h)
    side_short = min(rect_w, rect_h)

    aspect_ratio = side_long / side_short
    norm_w = side_long / float(w_proc)
    norm_h = side_short / float(h_proc)
    
    total_pixels = w_proc * h_proc
    area_ratio = area / total_pixels

    x_b, y_b, w_b, h_b = cv2.boundingRect(largest_contour)
    crop_fruit = img_proc[y_b:y_b+h_b, x_b:x_b+w_b]
    crop_mask = mask_filled[y_b:y_b+h_b, x_b:x_b+w_b]
    
    crop_clean = np.ones_like(crop_fruit) * 255
    crop_clean[crop_mask > 0] = crop_fruit[crop_mask > 0]
    
    norm_canvas_size = 100
    fruit_target_max = 65
    max_crop_dim = max(w_b, h_b)
    scale_factor = fruit_target_max / float(max_crop_dim)
    
    w_new = max(int(w_b * scale_factor), 1)
    h_new = max(int(h_b * scale_factor), 1)
    
    crop_resized = cv2.resize(crop_clean, (w_new, h_new), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(crop_mask, (w_new, h_new), interpolation=cv2.INTER_NEAREST)
    
    norm_img = np.ones((norm_canvas_size, norm_canvas_size, 3), dtype=np.uint8) * 255
    norm_mask = np.zeros((norm_canvas_size, norm_canvas_size), dtype=np.uint8)
    
    x_offset = (norm_canvas_size - w_new) // 2
    y_offset = (norm_canvas_size - h_new) // 2
    
    norm_img[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = crop_resized
    norm_mask[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = mask_resized

    norm_hsv = cv2.cvtColor(norm_img, cv2.COLOR_BGR2HSV)
    norm_fruit_pixels = norm_mask > 0
    if np.sum(norm_fruit_pixels) == 0:
        norm_fruit_pixels = np.ones_like(norm_mask, dtype=bool)

    h_pixels = norm_hsv[:, :, 0][norm_fruit_pixels]
    s_pixels = norm_hsv[:, :, 1][norm_fruit_pixels]
    v_pixels = norm_hsv[:, :, 2][norm_fruit_pixels]

    h_hist, _ = np.histogram(h_pixels, bins=H_BINS, range=(0, 180))
    h_hist = h_hist.astype(float) / len(h_pixels)

    s_hist, _ = np.histogram(s_pixels, bins=S_BINS, range=(0, 255))
    s_hist = s_hist.astype(float) / len(h_pixels)

    v_hist, _ = np.histogram(v_pixels, bins=V_BINS, range=(0, 255))
    v_hist = v_hist.astype(float) / len(h_pixels)

    norm_gray = cv2.cvtColor(norm_img, cv2.COLOR_BGR2GRAY)
    

    norm_filtered_gray = cv2.bilateralFilter(norm_gray, d=7, sigmaColor=50, sigmaSpace=50)
    sobel_x = cv2.Sobel(norm_filtered_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(norm_filtered_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    mag_max = sobel_mag.max()
    if mag_max > 0:
        sobel_norm = np.uint8(np.clip((sobel_mag / mag_max) * 255, 0, 255))
    else:
        sobel_norm = np.zeros_like(norm_filtered_gray, dtype=np.uint8)

    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner_mask = cv2.erode(norm_mask, kernel_erode, iterations=1)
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
        hu0=round(hu_features[0], 5),
        hu1=round(hu_features[1], 5),
        hu2=round(hu_features[2], 5),
        hu3=round(hu_features[3], 5),
        hu4=round(hu_features[4], 5),
        hu5=round(hu_features[5], 5),
        hu6=round(hu_features[6], 5),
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

def get_segmentation_views(img_path: str) -> dict | None:
    img_raw = cv2.imread(img_path)
    if img_raw is None:
        return None

    h_orig, w_orig = img_raw.shape[:2]
    max_dim = 300
    if h_orig > w_orig:
        h_proc = max_dim
        w_proc = int(w_orig * (max_dim / h_orig))
    else:
        w_proc = max_dim
        h_proc = int(h_orig * (max_dim / w_orig))

    img_proc = cv2.resize(img_raw, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
    img_gray = cv2.cvtColor(img_proc, cv2.COLOR_BGR2GRAY)
    bg_type = _detect_bg_type(img_gray)

    mask = _segment_fruit(img_proc, img_gray, bg_type)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours = [np.array([[[w_proc//2, h_proc//2]], [[w_proc//2, h_proc//2]]])]

    largest_contour = max(contours, key=cv2.contourArea)
    mask_filled = np.zeros_like(mask)
    cv2.drawContours(mask_filled, [largest_contour], -1, 255, -1)

    x_b, y_b, w_b, h_b = cv2.boundingRect(largest_contour)
    crop_fruit = img_proc[y_b:y_b+h_b, x_b:x_b+w_b]
    crop_mask = mask_filled[y_b:y_b+h_b, x_b:x_b+w_b]
    
    crop_clean = np.ones_like(crop_fruit) * 255
    crop_clean[crop_mask > 0] = crop_fruit[crop_mask > 0]
    
    norm_canvas_size = 100
    fruit_target_max = 65
    max_crop_dim = max(w_b, h_b)
    scale_factor = fruit_target_max / float(max_crop_dim)
    
    w_new = max(int(w_b * scale_factor), 1)
    h_new = max(int(h_b * scale_factor), 1)
    
    crop_resized = cv2.resize(crop_clean, (w_new, h_new), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(crop_mask, (w_new, h_new), interpolation=cv2.INTER_NEAREST)
    
    norm_img = np.ones((norm_canvas_size, norm_canvas_size, 3), dtype=np.uint8) * 255
    norm_mask = np.zeros((norm_canvas_size, norm_canvas_size), dtype=np.uint8)
    
    x_offset = (norm_canvas_size - w_new) // 2
    y_offset = (norm_canvas_size - h_new) // 2
    
    norm_img[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = crop_resized
    norm_mask[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = mask_resized

    norm_gray = cv2.cvtColor(norm_img, cv2.COLOR_BGR2GRAY)
    norm_filtered_gray = cv2.bilateralFilter(norm_gray, d=7, sigmaColor=50, sigmaSpace=50)
    sobel_x = cv2.Sobel(norm_filtered_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(norm_filtered_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    mag_max = sobel_mag.max()
    if mag_max > 0:
        sobel_norm = np.uint8(np.clip((sobel_mag / mag_max) * 255, 0, 255))
    else:
        sobel_norm = np.zeros_like(norm_filtered_gray, dtype=np.uint8)

    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner_mask = cv2.erode(norm_mask, kernel_erode, iterations=1)
    sobel_roi = cv2.bitwise_and(sobel_norm, sobel_norm, mask=inner_mask)

    return {
        "img_proc": img_proc,
        "mask": mask_filled,
        "norm_img": norm_img,
        "sobel_roi": sobel_roi,
        "bg_type": bg_type
    }