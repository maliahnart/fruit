"""
classifier.py
-------------
Train và evaluate model phân loại trái cây từ features_dataset.csv.

Targets:
  - MaturityID : 0=Unripe, 1=Ripen, 2=Overripe
  - DefectsID  : 0=No defects, 1=With defects
  - Grade      : A, B, C (derived từ 2 targets trên)

Model: Random Forest — explainable, không cần normalize, tốt với imbalanced data.

Chạy: python src/classifier.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # không cần display

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.utils.class_weight import compute_class_weight

# ── Config ────────────────────────────────────
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from config import FEATURES_CSV
except ImportError:
    FEATURES_CSV = r"data/features_dataset.csv"

MODELS_DIR  = "models"
REPORTS_DIR = "reports"

# Features dùng để train — 5 features cốt lõi từ pipeline
FEATURE_COLS = ["area_ratio", "mean_hue", "mean_sat", "mean_val", "edge_count"]
# ─────────────────────────────────────────────


def load_data(csv_path: str = FEATURES_CSV):
    """Load và validate features dataset."""
    df = pd.read_csv(csv_path)
    print(f"[1] Dataset loaded: {len(df)} samples, {len(df.columns)} columns")

    # Kiểm tra columns cần thiết
    required = FEATURE_COLS + ["MaturityID", "DefectsID", "Grade"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu columns: {missing}")

    # Drop rows có NaN trong features
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS)
    if len(df) < before:
        print(f"    Dropped {before - len(df)} rows có NaN")

    return df


def train_single_target(X_train, X_test, y_train, y_test,
                        target_name: str, label_names: list):
    """
    Train Random Forest cho 1 target.
    Dùng class_weight='balanced' để xử lý imbalanced data.
    """
    print(f"\n{'='*50}")
    print(f"  TARGET: {target_name}")
    print(f"{'='*50}")

    # Tính class weights — quan trọng vì dataset imbalanced
    # (Grade A chiếm 82%, Grade C chỉ 4%)
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, weights))
    print(f"  Class weights: {class_weight_dict}")

    # Random Forest
    model = RandomForestClassifier(
        n_estimators=100,       # 100 cây — đủ stable, không quá chậm
        max_depth=10,           # giới hạn depth — tránh overfit
        class_weight='balanced',
        random_state=42,
        n_jobs=-1               # dùng tất cả CPU cores
    )
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=label_names,
                                zero_division=0))

    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    print(f"  F1-score (macro): {f1_macro:.4f}")

    # Cross-validation để kiểm tra stability
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=cv, scoring='f1_macro')
    print(f"  CV F1 (5-fold):   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return model, y_pred, f1_macro


def plot_confusion_matrix(y_test, y_pred, label_names, title, save_path):
    """Lưu confusion matrix ra file ảnh."""
    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=label_names)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_importance(model, feature_names, title, save_path):
    """Lưu feature importance chart."""
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(feature_names)),
           importances[indices],
           color='steelblue', alpha=0.8)
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=20)
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def run():
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────
    df = load_data()
    X  = df[FEATURE_COLS].values

    # ── Train/Test split (stratify theo Grade) ─
    # Stratify đảm bảo tỷ lệ A/B/C giống nhau ở train và test
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, df.index,
        test_size=0.2,
        random_state=42,
        stratify=df['Grade']
    )
    df_train = df.loc[idx_train]
    df_test  = df.loc[idx_test]

    print(f"\n[2] Train/Test split:")
    print(f"    Train: {len(X_train)} samples")
    print(f"    Test : {len(X_test)} samples")

    results = {}

    # ── Target 1: Maturity ────────────────────
    model_mat, pred_mat, f1_mat = train_single_target(
        X_train, X_test,
        df_train['MaturityID'].values,
        df_test['MaturityID'].values,
        target_name  = "Maturity",
        label_names  = ["Unripe", "Ripen", "Overripe"]
    )
    plot_confusion_matrix(
        df_test['MaturityID'].values, pred_mat,
        ["Unripe", "Ripen", "Overripe"],
        "Confusion Matrix — Maturity",
        f"{REPORTS_DIR}/cm_maturity.png"
    )
    plot_feature_importance(
        model_mat, FEATURE_COLS,
        "Feature Importance — Maturity",
        f"{REPORTS_DIR}/fi_maturity.png"
    )
    results['maturity'] = {'model': model_mat, 'f1': f1_mat}

    # ── Target 2: Defects ─────────────────────
    model_def, pred_def, f1_def = train_single_target(
        X_train, X_test,
        df_train['DefectsID'].values,
        df_test['DefectsID'].values,
        target_name  = "Defects",
        label_names  = ["No Defects", "With Defects"]
    )
    plot_confusion_matrix(
        df_test['DefectsID'].values, pred_def,
        ["No Defects", "With Defects"],
        "Confusion Matrix — Defects",
        f"{REPORTS_DIR}/cm_defects.png"
    )
    plot_feature_importance(
        model_def, FEATURE_COLS,
        "Feature Importance — Defects",
        f"{REPORTS_DIR}/fi_defects.png"
    )
    results['defects'] = {'model': model_def, 'f1': f1_def}

    # ── Target 3: Grade ───────────────────────
    model_grade, pred_grade, f1_grade = train_single_target(
        X_train, X_test,
        df_train['Grade'].values,
        df_test['Grade'].values,
        target_name  = "Grade",
        label_names  = ["A", "B", "C"]
    )
    plot_confusion_matrix(
        df_test['Grade'].values, pred_grade,
        ["A", "B", "C"],
        "Confusion Matrix — Grade",
        f"{REPORTS_DIR}/cm_grade.png"
    )
    plot_feature_importance(
        model_grade, FEATURE_COLS,
        "Feature Importance — Grade",
        f"{REPORTS_DIR}/fi_grade.png"
    )
    results['grade'] = {'model': model_grade, 'f1': f1_grade}
    # ── Target 4: FruitType ───────────────────────
    print("\n" + "="*50)
    print("  TARGET: FruitType")
    print("="*50)

    # Lấy top 10 loại quả phổ biến nhất để train
    top_fruits = df['FruitType'].value_counts().head(30).index.tolist()
    df_fruit   = df[df['FruitType'].isin(top_fruits)].copy()

    X_f      = df_fruit[FEATURE_COLS].values
    y_f      = df_fruit['FruitType'].values
    X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
    X_f, y_f, test_size=0.2,
    random_state=42, stratify=y_f
    )

    model_fruit = RandomForestClassifier(
        n_estimators=100, max_depth=10,
        class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    model_fruit.fit(X_tr_f, y_tr_f)
    y_pred_f = model_fruit.predict(X_te_f)

    f1_fruit = f1_score(y_te_f, y_pred_f, average='macro', zero_division=0)
    print(f"\n  Top 10 fruits: {top_fruits}")
    print(f"\n  Classification Report:")
    print(classification_report(y_te_f, y_pred_f, zero_division=0))
    print(f"  F1-score (macro): {f1_fruit:.4f}")

    plot_confusion_matrix(
        y_te_f, y_pred_f, top_fruits,
        "Confusion Matrix — FruitType",
        f"{REPORTS_DIR}/cm_fruittype.png"
    )
    # ── Lưu models ───────────────────────────
    print(f"\n[3] Saving models...")
    joblib.dump(model_mat,   f"{MODELS_DIR}/model_maturity.pkl")
    joblib.dump(model_def,   f"{MODELS_DIR}/model_defects.pkl")
    joblib.dump(model_grade, f"{MODELS_DIR}/model_grade.pkl")
    joblib.dump(model_fruit, f"{MODELS_DIR}/model_fruittype.pkl")
    joblib.dump(top_fruits,  f"{MODELS_DIR}/fruittype_classes.pkl")
    print(f"    Saved to {MODELS_DIR}/")
    print(f"  Saved: models/model_fruittype.pkl")

    results['fruittype'] = {'model': model_fruit, 'f1': f1_fruit}

    # ── Summary ──────────────────────────────
    print(f"\n{'='*50}")
    print(f"  SUMMARY")
    print(f"{'='*50}")
    print(f"  Maturity F1 (macro): {results['maturity']['f1']:.4f}")
    print(f"  Defects  F1 (macro): {results['defects']['f1']:.4f}")
    print(f"  Grade    F1 (macro): {results['grade']['f1']:.4f}")
    print(f"  FruitType F1 (macro): {results['fruittype']['f1']:.4f}")
    print(f"\n  Models  → {MODELS_DIR}/")
    print(f"  Reports → {REPORTS_DIR}/")
    print(f"\n✅ Training hoàn thành!")


if __name__ == "__main__":
    run()