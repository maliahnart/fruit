"""
app.py
------
Streamlit UI cho Fruit Quality Classifier.
Chạy: streamlit run ui/app.py
"""

import os
import sys
import tempfile
import numpy as np
import cv2
import streamlit as st
from PIL import Image
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from utils import predict_single
from preprocessing import extract_features

# ── Page config ───────────────────────────────
st.set_page_config(
    page_title="Fruit Quality Classifier",
    page_icon="🍎",
    layout="wide",
)

st.markdown("""
<style>
.grade-box {
    padding: 24px;
    border-radius: 14px;
    text-align: center;
    font-size: 2.2rem;
    font-weight: bold;
    color: white;
    margin: 12px 0 20px 0;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────
st.title("🍎 Fruit Quality Classifier")
st.caption(
    "Phân loại chất lượng trái cây theo kích thước, độ chín và vết sâu bệnh  |  "
    "Pipeline: RGB→HSV → Gaussian Blur → Otsu → Morphology → Random Forest"
)
st.divider()

# ── Layout ────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("### 📤 Upload ảnh trái cây")

    uploaded = st.file_uploader(
        "Chọn ảnh (JPG, PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    active_img_path = None

    if uploaded:
        suffix = os.path.splitext(uploaded.name)[-1] or ".jpg"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.write(uploaded.read())
        tmp.close()
        active_img_path = tmp.name

    if active_img_path:
        st.markdown("**Ảnh đầu vào:**")
        st.image(Image.open(active_img_path), use_column_width=True)

        # Segmentation visualization
        with st.expander("🔍 Xem ảnh sau xử lý (Segmentation)"):
            img_bgr = cv2.imread(active_img_path)
            if img_bgr is not None:
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                _, mask = cv2.threshold(
                    blur, 0, 255,
                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                )
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

                # Sobel edge trong ROI
                sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
                sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
                sobel   = np.uint8(np.clip(
                    np.sqrt(sobel_x**2 + sobel_y**2) /
                    (np.sqrt(sobel_x**2 + sobel_y**2).max() + 1e-6) * 255,
                    0, 255
                ))
                sobel_roi = cv2.bitwise_and(sobel, sobel, mask=mask)

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.image(img_bgr[:, :, ::-1],
                             caption="Ảnh gốc", use_column_width=True)
                with c2:
                    st.image(mask,
                             caption="Otsu Mask", use_column_width=True)
                with c3:
                    st.image(sobel_roi,
                             caption="Sobel ROI (Defect)", use_column_width=True)

    else:
        st.info("⬅️ Upload ảnh trái cây để bắt đầu")

with col_right:
    st.markdown("### 📊 Kết quả phân loại")

    if not active_img_path:
        st.info("Kết quả sẽ hiển thị sau khi upload ảnh")

    else:
        with st.spinner("Đang phân tích ảnh..."):
            result = predict_single(active_img_path)

        if not result["success"]:
            st.error(f"❌ {result['error']}")

        else:
            # ── Grade ─────────────────────────
            color = result["grade_color"]
            label = result["grade_label"]
            st.markdown(
                f'<div class="grade-box" style="background:{color}">'
                f'🏆 {label}</div>',
                unsafe_allow_html=True,
            )

            # ── 3 metrics ─────────────────────
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                size_icon = {"SMALL": "🔵", "MEDIUM": "🟡", "LARGE": "🔴"}
                st.metric("📐 Kích thước", result["size"],
                          size_icon.get(result["size"], ""))
            with m2:
                mat_icon = {"Ripen": "✅", "Unripe": "🟢", "Overripe": "🔴"}
                st.metric("🌿 Độ chín", result["maturity"],
                          mat_icon.get(result["maturity"], ""))
            with m3:
                def_icon = {"No Defects": "✅", "With Defects": "⚠️"}
                st.metric("🔎 Sâu bệnh", result["defects"],
                          def_icon.get(result["defects"], ""))
            with m4:
                st.metric("🍓 Loại quả", result.get("fruit_type", "Unknown"), "")
            st.divider()

            # ── Confidence ────────────────────
            st.markdown("**Độ tin cậy (Confidence):**")
            conf         = result["confidence"]
            grade_colors = {"A": "#2ecc71", "B": "#f39c12", "C": "#e74c3c"}
            for g in ["A", "B", "C"]:
                prob = conf.get(g, 0.0)
                st.markdown(
                    f"<span style='color:{grade_colors[g]};font-weight:600'>"
                    f"Grade {g}</span>",
                    unsafe_allow_html=True,
                )
                st.progress(float(prob), text=f"{prob:.1%}")

            st.divider()

            # ── Raw features table ────────────
            with st.expander("🔬 Chi tiết Features (Pipeline output)"):
                f = result["features"]
                st.dataframe(
                    pd.DataFrame({
                        "Feature":   ["area_ratio", "mean_hue", "mean_sat",
                                      "mean_val",   "edge_count"],
                        "Giá trị":   [f["area_ratio"], f["mean_hue"],
                                      f["mean_sat"],   f["mean_val"],
                                      f["edge_count"]],
                        "Ý nghĩa":   ["Kích thước tương đối (size)",
                                      "Hue trung bình → độ chín",
                                      "Saturation → độ bão hòa màu",
                                      "Value → độ sáng",
                                      "Edge count → defect proxy"],
                    }),
                    hide_index=True,
                    
                )

        # Cleanup
        if uploaded and active_img_path:
            try:
                os.unlink(active_img_path)
            except Exception:
                pass

# ── Footer ────────────────────────────────────
st.divider()
st.caption("Fruit Quality Classifier  |  Đồ án môn học  |  OpenCV + scikit-learn + Streamlit")