"""
main.py
-------
Entry point chạy toàn bộ pipeline bằng 1 lệnh.

Chạy:
    python main.py --mode train
    python main.py --mode predict --image path/to/fruit.jpg
    python main.py --mode evaluate
"""

import os
import sys
import argparse

try:
    from config import TRAINING_DIR, METADATA_CSV, FEATURES_CSV, MODELS_DIR, REPORTS_DIR
except ImportError:
    TRAINING_DIR = r"E:\Data_XLA\fruits-360_100x100\fruits-360\Training"
    METADATA_CSV = r"data/fruits_quality_metadata_final_v4.csv"
    FEATURES_CSV = r"data/features_dataset.csv"
    MODELS_DIR   = "models"
    REPORTS_DIR  = "reports"

sys.path.append("src")

def run_train(max_images: int = 500):
    print("=" * 55)
    print("  PIPELINE: TRAIN")
    print("=" * 55)


    print("\n[STEP 1/2] Extracting features từ dataset...")
    from features import build_features_dataset
    df = build_features_dataset(
        metadata_csv   = METADATA_CSV,
        training_dir   = TRAINING_DIR,
        output_csv     = FEATURES_CSV,
        max_per_folder = max_images,
    )
    print(f"           → {len(df)} samples extracted")


    print("\n[STEP 2/2] Training models...")
    from classifier import run as run_classifier
    run_classifier()

    print("\n" + "=" * 55)
    print("  TRAIN HOÀN THÀNH")
    print(f"  Models  → {MODELS_DIR}/")
    print(f"  Reports → {REPORTS_DIR}/")
    print("=" * 55)

def run_predict(img_path: str):
    print("=" * 55)
    print("  PIPELINE: PREDICT")
    print("=" * 55)

    if not os.path.exists(img_path):
        print(f"[ERROR] Không tìm thấy ảnh: {img_path}")
        sys.exit(1)

    from utils import predict_single
    result = predict_single(img_path)

    if not result["success"]:
        print(f"[ERROR] {result['error']}")
        sys.exit(1)


    print(f"\n  Ảnh     : {img_path}")
    print(f"\n  ┌─────────────────────────────┐")
    print(f"  │  Kích thước : {result['size']:<15}│")
    print(f"  │  Độ chín    : {result['maturity']:<15}│")
    print(f"  │  Sâu bệnh   : {result['defects']:<15}│")
    print(f"  │  KẾT QUẢ    : {result['grade_label']:<15}│")
    print(f"  └─────────────────────────────┘")

    print(f"\n  Confidence:")
    for grade, prob in sorted(result['confidence'].items()):
        bar = "█" * int(prob * 20)
        print(f"    Grade {grade}: {bar:<20} {prob:.1%}")

    print(f"\n  Features:")
    f = result['features']
    print(f"    area_ratio   : {f['area_ratio']:.4f}  → size proxy")
    print(f"    edge_density : {f['edge_density']:.4f}  → defect proxy")
    print(f"    hu0 (Shape)  : {f['hu0']:.4f}  → hình dáng")

def run_evaluate():
    print("=" * 55)
    print("  PIPELINE: EVALUATE")
    print("=" * 55)

    import glob
    report_imgs = glob.glob(f"{REPORTS_DIR}/*.png")

    if not report_imgs:
        print(f"[ERROR] Không tìm thấy reports trong {REPORTS_DIR}/")
        print("        Chạy 'python main.py --mode train' trước.")
        sys.exit(1)

    print(f"\n  Reports có sẵn ({len(report_imgs)} files):")
    for p in sorted(report_imgs):
        print(f"    {p}")


    try:
        import pandas as pd
        from sklearn.metrics import f1_score, classification_report
        import joblib

        df = pd.read_csv(FEATURES_CSV)
        FEATURE_COLS = [
            "area_ratio", "aspect_ratio", "solidity", "circularity",
            "norm_w", "norm_h", "edge_density",
            "hu0", "hu1", "hu2", "hu3", "hu4", "hu5", "hu6",
            "h_bin0", "h_bin1", "h_bin2", "h_bin3", "h_bin4", "h_bin5",
            "h_bin6", "h_bin7", "h_bin8", "h_bin9", "h_bin10", "h_bin11",
            "s_bin0", "s_bin1", "s_bin2", "s_bin3",
            "v_bin0", "v_bin1", "v_bin2", "v_bin3",
        ]
        X = df[FEATURE_COLS].values

        print(f"\n  Dataset: {len(df)} samples")
        print(f"\n  {'Target':<12} {'F1 Macro':>10}")
        print(f"  {'-'*25}")

        for target, label_col, labels in [
            ("Maturity", "MaturityID", ["Unripe","Ripen","Overripe"]),
            ("Defects",  "DefectsID",  ["No Defects","With Defects"]),
            ("Grade",    "Grade",      ["A","B","C"]),
        ]:
            model = joblib.load(f"{MODELS_DIR}/model_{target.lower()}.pkl")
            y_true = df[label_col].values
            y_pred = model.predict(X)
            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            print(f"  {target:<12} {f1:>10.4f}")

    except Exception as e:
        print(f"  [WARN] Không load được metrics: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fruit Quality Classifier Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "predict", "evaluate"],
        required=True,
        help="train | predict | evaluate"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Đường dẫn ảnh (dùng với --mode predict)"
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=500,
        help="Số ảnh tối đa/folder khi train (default: 5)"
    )
    args = parser.parse_args()

    if args.mode == "train":
        run_train(max_images=args.max_images)

    elif args.mode == "predict":
        if not args.image:
            print("[ERROR] --mode predict cần --image <path>")
            sys.exit(1)
        run_predict(args.image)

    elif args.mode == "evaluate":
        run_evaluate()