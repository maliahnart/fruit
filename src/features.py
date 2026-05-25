import os
import glob
import sys
import argparse
import pandas as pd
from multiprocessing import Pool
from functools import partial
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from preprocessing import extract_features

try:
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from config import TRAINING_DIR, METADATA_CSV, FEATURES_CSV
except ImportError:
    TRAINING_DIR = r"F:\fruit_data\fruits-360_100x100\fruits-360\Training"
    METADATA_CSV = r"data/fruits_quality_metadata_final_v4.csv"
    FEATURES_CSV = r"data/features_dataset.csv"

FEATURE_COLS = [
    "area_ratio", "aspect_ratio", "solidity", "circularity",
    "norm_w", "norm_h", "edge_density",
    "hu0", "hu1", "hu2", "hu3", "hu4", "hu5", "hu6",
    "h_bin0", "h_bin1", "h_bin2", "h_bin3", "h_bin4", "h_bin5",
    "h_bin6", "h_bin7", "h_bin8", "h_bin9", "h_bin10", "h_bin11",
    "s_bin0", "s_bin1", "s_bin2", "s_bin3",
    "v_bin0", "v_bin1", "v_bin2", "v_bin3",
]


def _process_image(args: tuple) -> dict | None:
    img_path, row_dict = args
    feat = extract_features(img_path, debug=False)
    if feat is None:
        return None
    return {
        "FruitFolder": row_dict.get("FruitFolder", ""),
        "FruitType": row_dict.get("FruitType", ""),
        "img_path": img_path,
        **vars(feat),
        "MaturityID": int(row_dict["MaturityID"]),
        "DefectsID": int(row_dict["DefectsID"]),
        "Grade": row_dict["Grade"],
        "NewSizeLabel": row_dict.get("NewSizeLabel", "UNKNOWN"),
    }


def build_features_dataset(
    metadata_csv: str = METADATA_CSV,
    training_dir: str = TRAINING_DIR,
    output_csv: str = FEATURES_CSV,
    max_per_folder: int = 500,
) -> pd.DataFrame:

    df_meta = pd.read_csv(metadata_csv)
    df_meta = df_meta[
        df_meta["MaturityID"].notna() & df_meta["DefectsID"].notna()
    ].copy()

    stats = {"folder_missing": 0, "no_images": 0, "feat_failed": 0}
    tasks = []

    for _, row in df_meta.iterrows():
        folder_path = os.path.join(training_dir, row["FruitFolder"])
        if not os.path.isdir(folder_path):
            stats["folder_missing"] += 1
            continue

        img_files = []
        for ext in ["*.jpg", "*.png", "*.jpeg"]:
            img_files += sorted(glob.glob(os.path.join(folder_path, ext)))
        img_files = img_files[:max_per_folder]

        if not img_files:
            stats["no_images"] += 1
            continue

        row_dict = row.to_dict()
        for img_path in img_files:
            tasks.append((img_path, row_dict))

    print(f"[build] Tasks: {len(tasks)} | "
          f"folder_missing={stats['folder_missing']} | "
          f"no_images={stats['no_images']}")

    with Pool(os.cpu_count()) as pool:
        results = list(
            tqdm(pool.imap(_process_image, tasks, chunksize=32),
                 total=len(tasks), desc="Extracting")
        )

    records = [r for r in results if r is not None]
    stats["feat_failed"] = len(tasks) - len(records)

    print(f"[build] Extracted: {len(records)} | feat_failed={stats['feat_failed']}")

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[build] Saved to {output_csv}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=100)
    args = parser.parse_args()
    build_features_dataset(max_per_folder=args.max_images)