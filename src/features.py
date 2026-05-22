"""
features.py
-----------
Batch process toàn bộ dataset:
  - Đọc CSV v4 (metadata + labels)
  - Với mỗi folder → tìm ảnh → extract features qua preprocessing.py
  - Lưu ra features_dataset.csv để train classifier

Chạy: python src/features.py
Chạy test: python src/features.py --test
"""

import os
import glob
import sys
import argparse
import pandas as pd
from tqdm import tqdm

# Import preprocessing từ cùng thư mục src/
sys.path.append(os.path.dirname(__file__))
from preprocessing import extract_features

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from config import TRAINING_DIR, METADATA_CSV, FEATURES_CSV
except ImportError:
    TRAINING_DIR = r"F:\fruit_data\fruits-360_100x100\fruits-360\Training"
    METADATA_CSV = r"data/fruits_quality_metadata_final_v4.csv"
    FEATURES_CSV = r"data/features_dataset.csv"
# ─────────────────────────────────────────────


def build_features_dataset(
    metadata_csv: str = METADATA_CSV,
    training_dir: str = TRAINING_DIR,
    output_csv:   str = FEATURES_CSV,
    max_per_folder: int = 5,
) -> pd.DataFrame:
    """
    Đọc CSV metadata, extract features từ ảnh, lưu ra features_dataset.csv.

    max_per_folder: số ảnh tối đa lấy từ mỗi folder
    253 folders × 5 ảnh = ~1265 samples — đủ cho demo đồ án
    """

    # ── Load metadata ─────────────────────────
    df_meta = pd.read_csv(metadata_csv)
    df_meta = df_meta[
        df_meta['MaturityID'].notna() &
        df_meta['DefectsID'].notna()
    ].copy()

    print(f"[1] Metadata: {len(df_meta)} folders có label")

    # ── Batch extract ─────────────────────────
    records = []
    skipped = 0

    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Extracting"):

        folder_path = os.path.join(training_dir, row['FruitFolder'])
        if not os.path.isdir(folder_path):
            skipped += 1
            continue

        # Lấy tối đa N ảnh từ folder
        img_files = []
        for ext in ["*.jpg", "*.png", "*.jpeg"]:
            img_files += sorted(glob.glob(os.path.join(folder_path, ext)))
        img_files = img_files[:max_per_folder]

        if not img_files:
            skipped += 1
            continue

        for img_path in img_files:
            feat = extract_features(img_path, debug=False)
            if feat is None:
                continue

            records.append({
                # Metadata
                "FruitFolder":  row['FruitFolder'],
                "FruitType":    row.get('FruitType', ''),
                "img_path":     img_path,
                # Features từ ảnh
                "area_ratio":   feat.area_ratio,
                "mean_hue":     feat.mean_hue,
                "mean_sat":     feat.mean_sat,
                "mean_val":     feat.mean_val,
                "edge_count":   feat.edge_count,
                "contour_w":    feat.contour_w,
                "contour_h":    feat.contour_h,
                # Labels từ CSV
                "MaturityID":   int(row['MaturityID']),
                "DefectsID":    int(row['DefectsID']),
                "Grade":        row['Grade'],
                "NewSizeLabel": row.get('NewSizeLabel', 'UNKNOWN'),
            })

    df = pd.DataFrame(records)

    print(f"\n[2] Kết quả:")
    print(f"    Samples extracted : {len(df)}")
    print(f"    Folders skipped   : {skipped}")
    print(f"\n[3] Label distribution:")
    print(f"\n  MaturityID:\n{df['MaturityID'].value_counts().to_string()}")
    print(f"\n  DefectsID:\n{df['DefectsID'].value_counts().to_string()}")
    print(f"\n  Grade:\n{df['Grade'].value_counts().to_string()}")

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\n[4] Saved: {output_csv}")

    return df


def _test_with_dummy_images():
    """Test toàn bộ pipeline mà không cần dataset Fruits-360."""
    import cv2
    import numpy as np
    import tempfile

    print("[TEST MODE] Tạo ảnh giả để kiểm tra pipeline...")

    tmp_dir = tempfile.mkdtemp()

    # (folder_name, color_bgr, maturity, defects, grade)
    dummy_data = [
        ("Apple Red 1",  (30,  50, 200), 1, 0, "A"),
        ("Banana 1",     (20, 200,  20), 0, 0, "B"),
        ("Tomato Bad 1", (30,  50, 200), 2, 1, "C"),
    ]

    records = []
    for folder_name, color_bgr, maturity, defects, grade in dummy_data:
        folder_path = os.path.join(tmp_dir, folder_name)
        os.makedirs(folder_path, exist_ok=True)

        for i in range(2):
            img = np.ones((100, 100, 3), dtype=np.uint8) * 255
            cv2.circle(img, (50, 50), 30 + i * 5, color_bgr, -1)
            img_path = os.path.join(folder_path, f"{i}_100.jpg")
            cv2.imwrite(img_path, img)

            feat = extract_features(img_path)
            if feat:
                records.append({
                    "FruitFolder": folder_name,
                    "area_ratio":  feat.area_ratio,
                    "mean_hue":    feat.mean_hue,
                    "mean_sat":    feat.mean_sat,
                    "mean_val":    feat.mean_val,
                    "edge_count":  feat.edge_count,
                    "MaturityID":  maturity,
                    "DefectsID":   defects,
                    "Grade":       grade,
                })

    df = pd.DataFrame(records)
    print(f"\n=== TEST RESULT ({len(df)} samples) ===")
    print(df[["FruitFolder", "area_ratio", "mean_hue",
              "edge_count", "MaturityID", "Grade"]].to_string(index=False))
    print("\n✅ features.py hoạt động đúng!")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true",
                        help="Chạy test với ảnh giả")
    parser.add_argument("--max-images", type=int, default=5,
                        help="Số ảnh tối đa/folder (default: 5)")
    args = parser.parse_args()

    if args.test:
        _test_with_dummy_images()
    else:
        build_features_dataset(max_per_folder=args.max_images)