"""
preprocessing.py
----------------
Pipeline xử lý ảnh trái cây theo thứ tự:
  RGB → HSV → Gaussian Blur → Otsu Mask → Morphology → ROI
  → Extract features: [area_ratio, mean_hue, mean_sat, edge_count]

Dùng cho cả training (batch) lẫn inference (single image).
"""

import cv2
import numpy as np
from dataclasses import dataclass


# ─────────────────────────────────────────────
# Data class chứa kết quả của 1 ảnh
# ─────────────────────────────────────────────
@dataclass
class FruitFeatures:
    area_ratio:  float   # diện tích trái cây / tổng diện tích ảnh
    mean_hue:    float   # Hue trung bình trong vùng trái cây (0–180)
    mean_sat:    float   # Saturation trung bình (0–255)
    mean_val:    float   # Value trung bình (0–255)
    edge_count:  int     # số pixel edge bên trong vùng trái cây (defect proxy)
    contour_w:   int     # bounding box width (px)
    contour_h:   int     # bounding box height (px)


# ─────────────────────────────────────────────
# Hàm chính
# ─────────────────────────────────────────────
def extract_features(img_path: str,
                     debug: bool = False) -> FruitFeatures | None:
    """
    Nhận đường dẫn ảnh, trả về FruitFeatures.
    Trả None nếu không tìm được contour trái cây.

    Parameters
    ----------
    img_path : str  — đường dẫn tới file ảnh
    debug    : bool — nếu True, hiển thị từng bước xử lý
    """

    # ── Bước 0: Load ảnh ─────────────────────
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"[ERROR] Không đọc được ảnh: {img_path}")
        return None

    h, w = img_bgr.shape[:2]
    total_pixels = h * w

    # ── Bước 1: RGB → HSV ────────────────────
    # HSV tách Hue (màu thực) ra khỏi Value (độ sáng)
    # → phân tích độ chín ổn định hơn RGB khi ánh sáng thay đổi
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # ── Bước 2: Gaussian Blur ─────────────────
    # Giảm nhiễu trước khi threshold
    # Kernel 5×5 phù hợp với ảnh 100x100
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)

    # ── Bước 3: Otsu Threshold → tách nền trắng
    # THRESH_BINARY_INV: nền trắng → 0, trái cây → 255
    _, mask = cv2.threshold(
        img_blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # ── Bước 4: Morphological Closing ─────────
    # Lấp các lỗ hổng nhỏ bên trong mask trái cây
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Opening: xóa noise nhỏ bên ngoài
    mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # ── Bước 5: Contour → ROI ─────────────────
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area    = cv2.contourArea(largest)
    if area < 100:          # bỏ nhiễu quá nhỏ
        return None

    x, y, bw, bh = cv2.boundingRect(largest)

    # ── Bước 6: Extract color features ────────
    # Chỉ lấy pixel bên trong vùng trái cây (dùng mask)
    hsv_masked   = cv2.bitwise_and(img_hsv, img_hsv, mask=mask)
    fruit_pixels = mask > 0                   # boolean array

    mean_hue = float(img_hsv[:, :, 0][fruit_pixels].mean())
    mean_sat = float(img_hsv[:, :, 1][fruit_pixels].mean())
    mean_val = float(img_hsv[:, :, 2][fruit_pixels].mean())
    area_ratio = area / total_pixels

    # ── Bước 7: Sobel Edge Detection → defect proxy
    # Chỉ detect edge BÊN TRONG vùng trái cây
    # Edge count cao bất thường = có vết xước / sâu bệnh
    sobel_x  = cv2.Sobel(img_blur, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y  = cv2.Sobel(img_blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)

    # Normalize về 0-255
    sobel_norm = np.uint8(
        np.clip(sobel_mag / sobel_mag.max() * 255, 0, 255)
        if sobel_mag.max() > 0 else sobel_mag
    )

    # Chỉ giữ edge nằm trong mask trái cây
    sobel_roi = cv2.bitwise_and(sobel_norm, sobel_norm, mask=mask)

    # Đếm pixel edge có cường độ đủ mạnh (ngưỡng 30)
    edge_count = int(np.sum(sobel_roi > 30))

    # ── Debug visualization ────────────────────
    if debug:
        _show_debug(img_bgr, mask, sobel_roi, x, y, bw, bh)

    return FruitFeatures(
        area_ratio = round(area_ratio, 4),
        mean_hue   = round(mean_hue,   2),
        mean_sat   = round(mean_sat,   2),
        mean_val   = round(mean_val,   2),
        edge_count = edge_count,
        contour_w  = bw,
        contour_h  = bh,
    )


# ─────────────────────────────────────────────
# Helper: debug visualization
# ─────────────────────────────────────────────
def _show_debug(img_bgr, mask, sobel_roi, x, y, bw, bh):
    """Hiển thị các bước xử lý — chỉ dùng khi debug=True."""
    # Vẽ bounding box lên ảnh gốc
    vis = img_bgr.copy()
    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

    imgs = [
        ("1. Original",   cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)),
        ("2. Mask (Otsu)", mask),
        ("3. Sobel ROI",   sobel_roi),
        ("4. BBox",        cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)),
    ]
    for title, im in imgs:
        cv2.imshow(title, im)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# Quick test — chạy trực tiếp file này để test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Dùng ảnh mẫu nếu có, không thì tạo ảnh giả để test logic
    if len(sys.argv) > 1:
        test_path = sys.argv[1]
    else:
        # Tạo ảnh test giả: hình tròn đỏ trên nền trắng (giống Fruits-360)
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        cv2.circle(test_img, (50, 50), 35, (30, 50, 200), -1)   # BGR: đỏ
        test_path = "/tmp/test_fruit.jpg"
        cv2.imwrite(test_path, test_img)
        print(f"[TEST] Tạo ảnh giả tại: {test_path}")

    features = extract_features(test_path, debug=False)

    if features:
        print("\n=== FEATURES EXTRACTED ===")
        print(f"  area_ratio  : {features.area_ratio}  (kích thước tương đối)")
        print(f"  mean_hue    : {features.mean_hue}°   (màu sắc → độ chín)")
        print(f"  mean_sat    : {features.mean_sat}    (độ bão hòa màu)")
        print(f"  mean_val    : {features.mean_val}    (độ sáng)")
        print(f"  edge_count  : {features.edge_count}  (proxy vết khuyết tật)")
        print(f"  contour_w/h : {features.contour_w}x{features.contour_h} px")
    else:
        print("[FAIL] Không extract được features.")