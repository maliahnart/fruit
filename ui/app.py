import os
import sys
import tempfile
import time
import random
import numpy as np
import cv2
import streamlit as st
from PIL import Image
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from utils import predict_single
from preprocessing import extract_features

TESTING_DIR = r"F:\fruit_data\fruits-360_100x100\fruits-360\Test"

st.set_page_config(
    page_title="Hệ thống phân loại chất lượng trái cây",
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
.conveyor-box {
    border: 2px dashed #3498db;
    padding: 15px;
    border-radius: 10px;
    background-color: #fcfcfc;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_all_test_images(directory):
    paths = []
    if not os.path.exists(directory):
        return []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                paths.append(os.path.join(root, file))
    return paths


if "conveyor_running" not in st.session_state:
    st.session_state.conveyor_running = False
if "stats" not in st.session_state:
    st.session_state.stats = {"total": 0, "A": 0, "B": 0, "C": 0, "OOD": 0}
if "history" not in st.session_state:
    st.session_state.history = []


st.title("🍎 Fruit Quality Classifier Dashboard")
st.caption("Hệ thống phân loại chất lượng trái cây tự động sử dụng Computer Vision & Machine Learning  |  Stack: Python, OpenCV, scikit-learn, Streamlit")
st.divider()

tab_single, tab_conveyor = st.tabs(["📸 Phân loại ảnh đơn", "🔄 Mô phỏng băng chuyền"])

with tab_single:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("### 📤 Upload ảnh trái cây")
        uploaded = st.file_uploader(
            "Chọn ảnh (JPG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="single_uploader"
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
            st.image(Image.open(active_img_path), width=250)

            with st.expander("🔍 Xem ảnh phân đoạn (Segmentation views)"):
                img_bgr = cv2.imread(active_img_path)
                if img_bgr is not None:
                    img_resized = cv2.resize(img_bgr, (100, 100), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
                    
                    corners = [gray[0:3, 0:3], gray[0:3, -3:], gray[-3:, 0:3], gray[-3:, -3:]]
                    bg_mean = np.mean(corners)
                    
                    blur = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
                    
                    if bg_mean > 245:
                        _, mask = cv2.threshold(blur, 250, 255, cv2.THRESH_BINARY_INV)
                    else:
                        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                        
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    mask_filled = np.zeros_like(mask)
                    if contours:
                        largest_contour = max(contours, key=cv2.contourArea)
                        cv2.drawContours(mask_filled, [largest_contour], -1, 255, -1)

                    sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
                    sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
                    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
                    mag_max = sobel_mag.max()
                    if mag_max > 0:
                        sobel_norm = np.uint8(np.clip((sobel_mag / mag_max) * 255, 0, 255))
                    else:
                        sobel_norm = np.zeros_like(blur, dtype=np.uint8)

                    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    inner_mask = cv2.erode(mask_filled, kernel_erode, iterations=1)
                    sobel_roi = cv2.bitwise_and(sobel_norm, sobel_norm, mask=inner_mask)

                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.image(img_resized[:, :, ::-1], caption="Ảnh gốc (100x100)", use_column_width=True)
                    with c2:
                        st.image(mask_filled, caption="Otsu Mask", use_column_width=True)
                    with c3:
                        st.image(sobel_roi, caption="Sobel ROI (Khuyết tật)", use_column_width=True)
        else:
            st.info("⬅️ Vui lòng upload một ảnh trái cây để hệ thống phân tích.")

    with col_right:
        st.markdown("### 📊 Kết quả kiểm tra")

        if not active_img_path:
            st.info("Kết quả sẽ tự động hiển thị tại đây sau khi bạn upload ảnh.")
        else:
            with st.spinner("Đang chạy pipeline..."):
                result = predict_single(active_img_path)

            if not result["success"]:
                st.error(f"❌ {result['error']}")
            else:
                color = result["grade_color"]
                label = result["grade_label"]
                st.markdown(
                    f'<div class="grade-box" style="background:{color}">'
                    f'🏆 {label}</div>',
                    unsafe_allow_html=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    size_icon = {"SMALL": "🔵", "MEDIUM": "🟡", "LARGE": "🔴", "UNKNOWN": "❓"}
                    st.metric("📐 Kích thước", result["size"], size_icon.get(result["size"], ""))
                with m2:
                    mat_icon = {"Ripen": "✅ Chín", "Unripe": "🟢 Chưa chín", "Overripe": "🔴 Quá chín", "Unknown": "❓"}
                    st.metric("🌿 Độ chín", result["maturity"], mat_icon.get(result["maturity"], ""))
                with m3:
                    def_icon = {"No Defects": "✅ Đạt", "With Defects": "⚠️ Lỗi vỡ/sẹo", "Unknown": "❓"}
                    st.metric("🔎 Sâu bệnh", result["defects"], def_icon.get(result["defects"], ""))
                with m4:
                    st.metric("🍓 Loại quả", result.get("fruit_type", "Chưa xác định"), f"độ tin cậy: {result.get('fruit_prob', 0):.1%}")
                st.divider()

                st.markdown("**Xác suất phân bổ phân loại (Grade Quality Confidence):**")
                conf = result["confidence"]
                grade_colors = {"A": "#2ecc71", "B": "#f39c12", "C": "#e74c3c"}
                for g in ["A", "B", "C"]:
                    prob = conf.get(g, 0.0)
                    st.markdown(
                        f"<span style='color:{grade_colors[g]};font-weight:600'>Grade {g}</span>",
                        unsafe_allow_html=True,
                    )
                    st.progress(float(prob), text=f"{prob:.1%}")

                st.divider()

                with st.expander("🔬 Xem chi tiết 16 Đặc Trưng trích xuất"):
                    f = result["features"]
                    st.dataframe(
                        pd.DataFrame({
                            "Tên đặc trưng": [
                                "area_ratio", "aspect_ratio", "solidity", "circularity", 
                                "norm_w", "norm_h", "edge_density", 
                                "h_bin0", "h_bin1", "h_bin2", "h_bin3", 
                                "s_bin0", "s_bin1", 
                                "v_bin0", "v_bin1", "v_bin2"
                            ],
                            "Giá trị": [
                                f["area_ratio"], f["aspect_ratio"], f["solidity"], f["circularity"], 
                                f["norm_w"], f["norm_h"], f["edge_density"], 
                                f["h_bin0"], f["h_bin1"], f["h_bin2"], f["h_bin3"], 
                                f["s_bin0"], f["s_bin1"], 
                                f["v_bin0"], f["v_bin1"], f["v_bin2"]
                            ],
                            "Mục đích sử dụng": [
                                "Kích thước tương đối của quả",
                                "Tỷ lệ dài/rộng bất biến góc xoay",
                                "Độ đặc vật thể (Phát hiện dị vật)",
                                "Độ tròn của vật thể",
                                "Chiều dài thực tế chuẩn hóa",
                                "Chiều rộng thực tế chuẩn hóa",
                                "Mật độ khuyết tật bất biến kích thước",
                                "Tỷ lệ dải màu Đỏ/Cam",
                                "Tỷ lệ dải màu Vàng",
                                "Tỷ lệ dải màu Xanh lá",
                                "Tỷ lệ dải màu Tím/Xanh dương",
                                "Tỷ lệ phân bổ màu xám/nhạt",
                                "Tỷ lệ phân bổ màu sặc sỡ",
                                "Tỷ lệ phân bổ vùng tối (Đen)",
                                "Tỷ lệ phân bổ vùng trung tính",
                                "Tỷ lệ phân bổ vùng sáng (Trắng)"
                            ]
                        }),
                        hide_index=True,
                    )


# ==============================================================================
# TAB 2: MÔ PHỎNG BĂNG CHUYỀN TỰ ĐỘNG
# ==============================================================================
with tab_conveyor:
    st.markdown("### 🔄 Giả lập băng chuyền chạy tự động")
    st.write("Hệ thống sẽ liên tục lấy mẫu ngẫu nhiên từ thư mục Test gốc của Fruits-360 để mô phỏng camera chụp ảnh liên tục quả đang di chuyển trên băng chuyền.")

    test_images = get_all_test_images(TESTING_DIR)
    if len(test_images) == 0:
        st.error(f"❌ Không tìm thấy thư mục Test hoặc không có ảnh tại: `{TESTING_DIR}`. Hãy kiểm tra lại đường dẫn ổ đĩa của bạn.")
    else:
        st.success(f"📂 Quét thành công thư mục Test! Tìm thấy **{len(test_images):,}** ảnh mẫu sẵn sàng nạp vào băng chuyền.")

        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.5, 1, 1])
        with c_ctrl1:
            delay = st.slider("Tốc độ băng chuyền (Thời gian trễ giữa các quả)", 0.2, 3.0, 1.2, step=0.1, format="%fs")
        with c_ctrl2:
            st.write("Điều khiển băng chuyền")
            btn_start = st.button("🚀 Khởi động", disabled=st.session_state.conveyor_running)
            btn_stop = st.button("🛑 Dừng băng chuyền", disabled=not st.session_state.conveyor_running)
        with c_ctrl3:
            st.write("Dọn dẹp hệ thống")
            if st.button("🗑️ Reset số liệu"):
                st.session_state.stats = {"total": 0, "A": 0, "B": 0, "C": 0, "OOD": 0}
                st.session_state.history = []
                st.success("Đã reset số liệu!")

        if btn_start:
            st.session_state.conveyor_running = True
            st.rerun()

        if btn_stop:
            st.session_state.conveyor_running = False
            st.rerun()

        st.divider()

        st.markdown("#### 📈 Thống kê phân loại thời gian thực (Conveyor Dashboard)")
        s = st.session_state.stats
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        col_m1.metric("📦 Tổng sản lượng", f"{s['total']} quả")
        col_m2.metric("🟢 Đạt chuẩn (Grade A)", f"{s['A']} quả", delta=f"{s['A']/(s['total'] or 1):.1%} tỷ lệ" if s['total'] > 0 else None)
        col_m3.metric("🟡 Trung bình (Grade B)", f"{s['B']} quả")
        col_m4.metric("🔴 Loại thải (Grade C)", f"{s['C']} quả")
        col_m5.metric("⚠️ Dị vật/Quả lạ", f"{s['OOD']} quả", delta=f"Bị loại bỏ" if s['OOD'] > 0 else None, delta_color="inverse")

        st.divider()

        col_cam, col_info = st.columns([1, 1.2], gap="medium")

        if st.session_state.conveyor_running and len(test_images) > 0:
            selected_img = random.choice(test_images)
            result = predict_single(selected_img)
            
            if result["success"]:
                st.session_state.stats["total"] += 1
                g = result["grade"]
                if g in ["A", "B", "C", "OOD"]:
                    st.session_state.stats[g] += 1
                
                log_entry = {
                    "Thời gian": time.strftime("%H:%M:%S"),
                    "Tên tệp tin": os.path.basename(selected_img),
                    "Loại quả": result["fruit_type"],
                    "Kích thước": result["size"],
                    "Độ chín": result["maturity"],
                    "Sâu bệnh": result["defects"],
                    "Grade": result["grade_label"],
                    "Độ tin cậy": f"{result['fruit_prob']:.1%}" if result['is_known_fruit'] else "---"
                }
                st.session_state.history.insert(0, log_entry)
                st.session_state.history = st.session_state.history[:30]

            with col_cam:
                st.markdown("<div class='conveyor-box'>🎥 <b>CAMERA QUAN SÁT TRÊN BĂNG CHUYỀN</b></div>", unsafe_allow_html=True)
                st.image(Image.open(selected_img), use_column_width=True)
                st.write(f"📂 File: `{os.path.basename(selected_img)}`")

            with col_info:
                st.markdown("#### 🕵️ Phân tích thời gian thực")
                if result["success"]:
                    st.markdown(
                        f'<div class="grade-box" style="background:{result["grade_color"]}; padding:15px; font-size:1.6rem">'
                        f'QUẢ HIỆN TẠI: {result["grade_label"]}</div>',
                        unsafe_allow_html=True
                    )
                    st.write(f"🍓 **Loại quả nhận diện:** {result['fruit_type']}")
                    st.write(f"📐 **Kích thước:** {result['size']}")
                    st.write(f"🌿 **Độ chín:** {result['maturity']}")
                    st.write(f"🔎 **Sâu bệnh:** {result['defects']}")
                else:
                    st.error(f"⚠️ Phát hiện dị vật không hợp lệ: {result['error']}")

            time.sleep(delay)
            st.rerun()

        else:
            with col_cam:
                st.info("⏸️ Băng chuyền đang dừng. Nhấn 'Khởi động' để chạy mô phỏng.")
            with col_info:
                st.write("Hệ thống camera đang chờ tín hiệu khởi động băng tải...")

        st.divider()
        st.markdown("#### 📜 Nhật ký phân loại băng tải (Lịch sử 30 quả gần nhất)")
        if len(st.session_state.history) > 0:
            df_history = pd.DataFrame(st.session_state.history)
            st.dataframe(df_history, hide_index=True)
        else:
            st.info("Chưa có dữ liệu nhật ký. Hãy khởi chạy băng chuyền để thu thập thông tin.")


st.divider()
st.caption("Fruit Quality Classifier  |  Hệ thống xử lý ảnh số tự động  |  Đồ án mô phỏng thực tế")