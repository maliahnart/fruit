"""
utils.py
--------
Hàm predict cho ảnh mới dùng 3 models đã train.

Dùng trong UI:
    from src.utils import predict_single
    result = predict_single("path/to/fruit.jpg")
"""

import os
import sys
import joblib
import numpy as np

sys.path.append(os.path.dirname(__file__))
from preprocessing import extract_features, FruitFeatures

# ── Config ────────────────────────────────────
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from config import MODELS_DIR
except ImportError:
    MODELS_DIR = "models"

FEATURE_COLS = ["area_ratio", "mean_hue", "mean_sat", "mean_val", "edge_count"]

MATURITY_LABELS = {0: "Unripe", 1: "Ripen", 2: "Overripe"}
DEFECTS_LABELS  = {0: "No Defects", 1: "With Defects"}
GRADE_LABELS    = {"A": "Grade A", "B": "Grade B", "C": "Grade C"}
GRADE_COLOR     = {"A": "#2ecc71", "B": "#f39c12", "C": "#e74c3c"}


# ── Load models 1 lần khi import ─────────────
_models = {}

def _load_models():
    global _models
    if _models:
        return  # đã load rồi, không load lại

    required = {
        "maturity": f"{MODELS_DIR}/model_maturity.pkl",
        "defects":  f"{MODELS_DIR}/model_defects.pkl",
        "grade":    f"{MODELS_DIR}/model_grade.pkl",
        "fruittype": f"{MODELS_DIR}/model_fruittype.pkl",
    }

    for name, path in required.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model không tìm thấy: {path}\n"
                f"Chạy 'python src/classifier.py' trước."
            )
        _models[name] = joblib.load(path)


def predict_single(img_path: str) -> dict:
    """
    Nhận đường dẫn ảnh → chạy pipeline → trả về kết quả phân loại.

    Returns
    -------
    dict với các keys:
        success      : bool
        error        : str (nếu success=False)
        features     : dict (area_ratio, mean_hue, mean_sat, mean_val, edge_count)
        size         : str  (SMALL / MEDIUM / LARGE)
        maturity     : str  (Unripe / Ripen / Overripe)
        defects      : str  (No Defects / With Defects)
        grade        : str  (A / B / C)
        grade_label  : str  (Grade A / Grade B / Grade C)
        grade_color  : str  (hex color cho UI)
        confidence   : dict (xác suất từng class cho Grade)
    """
    _load_models()

    # ── Extract features ──────────────────────
    feat = extract_features(img_path, debug=False)
    if feat is None:
        return {
            "success": False,
            "error":   "Không thể extract features — kiểm tra lại ảnh đầu vào."
        }

    # ── Feature vector ────────────────────────
    X = np.array([[
        feat.area_ratio,
        feat.mean_hue,
        feat.mean_sat,
        feat.mean_val,
        feat.edge_count,
    ]])

    # ── Predict ───────────────────────────────
    mat_id    = int(_models["maturity"].predict(X)[0])
    def_id    = int(_models["defects"].predict(X)[0])
    grade     = str(_models["grade"].predict(X)[0])
    fruit_classes = joblib.load(f"{MODELS_DIR}/fruittype_classes.pkl")
    fruit_type    = str(_models["fruittype"].predict(X)[0])

    # Confidence (xác suất) cho Grade
    grade_proba = _models["grade"].predict_proba(X)[0]
    grade_classes = _models["grade"].classes_
    confidence = {
        str(cls): round(float(prob), 3)
        for cls, prob in zip(grade_classes, grade_proba)
    }

    # ── Size từ area_ratio ────────────────────
    if feat.area_ratio >= 0.60:
        size = "LARGE"
    elif feat.area_ratio >= 0.35:
        size = "MEDIUM"
    else:
        size = "SMALL"

    return {
        "success":     True,
        "error":       None,

        # Raw features — dùng để hiển thị trong UI
        "features": {
            "area_ratio":  feat.area_ratio,
            "mean_hue":    feat.mean_hue,
            "mean_sat":    feat.mean_sat,
            "mean_val":    feat.mean_val,
            "edge_count":  feat.edge_count,
            "contour_w":   feat.contour_w,
            "contour_h":   feat.contour_h,
        },

        # Kết quả phân loại
        "size":         size,
        "maturity":     MATURITY_LABELS[mat_id],
        "maturity_id":  mat_id,
        "defects":      DEFECTS_LABELS[def_id],
        "defects_id":   def_id,
        "grade":        grade,
        "grade_label":  GRADE_LABELS[grade],
        "grade_color":  GRADE_COLOR[grade],
        "fruit_type": fruit_type,
        "confidence":   confidence,
    }


def predict_batch(img_paths: list) -> list:
    """Predict nhiều ảnh cùng lúc. Trả về list kết quả."""
    return [predict_single(p) for p in img_paths]


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import cv2
    import tempfile

    print("[TEST] Tạo ảnh giả và predict...")

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.circle(img, (50, 50), 38, (30, 50, 200), -1)

    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(tmp.name, img)
    tmp.close()

    result = predict_single(tmp.name)

    if result["success"]:
        print("\n=== PREDICT RESULT ===")
        print(f"  Size     : {result['size']}")
        print(f"  Maturity : {result['maturity']}")
        print(f"  Defects  : {result['defects']}")
        print(f"  Grade    : {result['grade_label']}")
        print(f"  Confidence: {result['confidence']}")
        print(f"\n  Features:")
        for k, v in result['features'].items():
            print(f"    {k:12s}: {v}")
    else:
        print(f"[ERROR] {result['error']}")

    try:
        os.unlink(tmp.name)
    except PermissionError:
        pass