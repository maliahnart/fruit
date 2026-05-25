import os
import sys
import joblib
import numpy as np

sys.path.append(os.path.dirname(__file__))
from preprocessing import extract_features

try:
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from config import MODELS_DIR
except ImportError:
    MODELS_DIR = "models"

FEATURE_COLS = [
    "area_ratio", "aspect_ratio", "solidity", "circularity",
    "norm_w", "norm_h", "edge_density",
    "hu0", "hu1", "hu2", "hu3", "hu4", "hu5", "hu6",
    "h_bin0", "h_bin1", "h_bin2", "h_bin3", "h_bin4", "h_bin5",
    "h_bin6", "h_bin7", "h_bin8", "h_bin9", "h_bin10", "h_bin11",
    "s_bin0", "s_bin1", "s_bin2", "s_bin3",
    "v_bin0", "v_bin1", "v_bin2", "v_bin3",
]
MATURITY_LABELS = {0: "Unripe", 1: "Ripen", 2: "Overripe"}
DEFECTS_LABELS  = {0: "No Defects", 1: "With Defects"}
GRADE_LABELS    = {
    "A": "Grade A",
    "B": "Grade B",
    "C": "Grade C",
    "OOD": "Không đạt (Vật lạ/Quả lạ)",
}
GRADE_COLOR = {
    "A": "#2ecc71",
    "B": "#f39c12",
    "C": "#e74c3c",
    "OOD": "#95a5a6",
}

CONFIDENCE_THRESHOLD = 0.5

_models: dict = {}


def _load_models():
    global _models
    if _models:
        return

    required = {
        "multi":            os.path.join(MODELS_DIR, "model_multi.pkl"),
        "fruittype":        os.path.join(MODELS_DIR, "model_fruittype.pkl"),
        "grade_encoder":    os.path.join(MODELS_DIR, "grade_encoder.pkl"),
        "scaler":           os.path.join(MODELS_DIR, "scaler.pkl"),
        "scaler_fruittype": os.path.join(MODELS_DIR, "scaler_fruittype.pkl"),
        "fruittype_classes":os.path.join(MODELS_DIR, "fruittype_classes.pkl"),
    }

    for name, path in required.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model không tìm thấy: {path}")
        _models[name] = joblib.load(path)
    anomaly_path = os.path.join(MODELS_DIR, "model_anomaly.pkl")
    if os.path.exists(anomaly_path):
        _models["anomaly"] = joblib.load(anomaly_path)
    else:
        _models["anomaly"] = None


def _feat_to_vector(feat) -> list:
    return [getattr(feat, col) for col in FEATURE_COLS]


def _build_result_known(feat, fruit_type: str, fruit_prob: float,
                        mat_id: int, def_id: int,
                        grade: str, grade_proba: np.ndarray,
                        grade_classes) -> dict:
    if feat.area_ratio >= 0.60:
        size = "LARGE"
    elif feat.area_ratio >= 0.35:
        size = "MEDIUM"
    else:
        size = "SMALL"

    confidence = {
        str(cls): round(float(prob), 3)
        for cls, prob in zip(grade_classes, grade_proba)
    }

    return {
        "success": True,
        "error": None,
        "is_known_fruit": True,
        "fruit_type": fruit_type,
        "fruit_prob": round(fruit_prob, 4),
        "size": size,
        "maturity": MATURITY_LABELS[mat_id],
        "maturity_id": mat_id,
        "defects": DEFECTS_LABELS[def_id],
        "defects_id": def_id,
        "grade": grade,
        "grade_label": GRADE_LABELS[grade],
        "grade_color": GRADE_COLOR[grade],
        "confidence": confidence,
        "features": {col: getattr(feat, col) for col in FEATURE_COLS},
    }


def _build_result_unknown(feat) -> dict:
    return {
        "success": True,
        "error": None,
        "is_known_fruit": False,
        "fruit_type": "Chưa xác định (Trái cây lạ)",
        "fruit_prob": 0.0,
        "size": "UNKNOWN",
        "maturity": "Unknown",
        "maturity_id": -1,
        "defects": "Unknown",
        "defects_id": -1,
        "grade": "OOD",
        "grade_label": GRADE_LABELS["OOD"],
        "grade_color": GRADE_COLOR["OOD"],
        "confidence": {"A": 0.0, "B": 0.0, "C": 0.0},
        "features": {col: getattr(feat, col) for col in FEATURE_COLS},
    }


def predict_single(img_path: str) -> dict:
    _load_models()

    feat = extract_features(img_path, debug=False)
    if feat is None:
        return {"success": False, "error": "Vật thể không hợp lệ hoặc bối cảnh không chuẩn hóa."}

    vec = np.array([_feat_to_vector(feat)])

    X_fruit = _models["scaler_fruittype"].transform(vec)

    if _models["anomaly"] is not None:
        is_inlier = _models["anomaly"].predict(X_fruit)[0]
        if is_inlier == -1:
            return _build_result_unknown(feat)

    fruit_proba = _models["fruittype"].predict_proba(X_fruit)[0]
    max_fruit_prob = float(np.max(fruit_proba))
    predicted_fruit = str(_models["fruittype"].predict(X_fruit)[0])

    if max_fruit_prob < CONFIDENCE_THRESHOLD:
        return _build_result_unknown(feat)

    X_multi = _models["scaler"].transform(vec)
    multi_preds = _models["multi"].predict(X_multi)[0]

    mat_id = int(multi_preds[0])
    def_id = int(multi_preds[1])

    grade_enc   = _models["grade_encoder"]
    grade_label = str(grade_enc.inverse_transform([int(multi_preds[2])])[0])

    grade_proba   = _models["multi"].estimators_[2].predict_proba(X_multi)[0]
    grade_classes = grade_enc.inverse_transform(
        _models["multi"].estimators_[2].classes_
    )

    return _build_result_known(
        feat, predicted_fruit, max_fruit_prob,
        mat_id, def_id, grade_label,
        grade_proba, grade_classes,
    )


def predict_batch(img_paths: list) -> list:
    _load_models()

    feats, valid_indices = [], []
    results = [None] * len(img_paths)

    for i, path in enumerate(img_paths):
        feat = extract_features(path, debug=False)
        if feat is None:
            results[i] = {
                "success": False,
                "error": "Vật thể không hợp lệ hoặc bối cảnh không chuẩn hóa.",
            }
        else:
            feats.append(feat)
            valid_indices.append(i)

    if not feats:
        return results

    X_raw = np.array([_feat_to_vector(f) for f in feats])

    X_fruit = _models["scaler_fruittype"].transform(X_raw)

    is_inlier_all = None
    if _models["anomaly"] is not None:
        is_inlier_all = _models["anomaly"].predict(X_fruit)

    fruit_proba_all = _models["fruittype"].predict_proba(X_fruit)
    fruit_preds_all = _models["fruittype"].predict(X_fruit)

    X_multi = _models["scaler"].transform(X_raw)
    multi_preds_all = _models["multi"].predict(X_multi)

    grade_enc = _models["grade_encoder"]
    grade_proba_all   = _models["multi"].estimators_[2].predict_proba(X_multi)
    grade_classes_all = grade_enc.inverse_transform(
        _models["multi"].estimators_[2].classes_
    )

    for batch_idx, orig_idx in enumerate(valid_indices):
        feat = feats[batch_idx]
    
        if is_inlier_all is not None and is_inlier_all[batch_idx] == -1:
            results[orig_idx] = _build_result_unknown(feat)
            continue

        max_fruit_prob = float(np.max(fruit_proba_all[batch_idx]))
        predicted_fruit = str(fruit_preds_all[batch_idx])

        if max_fruit_prob < CONFIDENCE_THRESHOLD:
            results[orig_idx] = _build_result_unknown(feat)
            continue

        preds  = multi_preds_all[batch_idx]
        mat_id = int(preds[0])
        def_id = int(preds[1])
        grade_label = str(grade_enc.inverse_transform([int(preds[2])])[0])

        results[orig_idx] = _build_result_known(
            feat, predicted_fruit, max_fruit_prob,
            mat_id, def_id, grade_label,
            grade_proba_all[batch_idx], grade_classes_all,
        )

    return results