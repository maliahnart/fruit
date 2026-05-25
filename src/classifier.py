import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

try:
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from config import FEATURES_CSV
except ImportError:
    FEATURES_CSV = r"data/features_dataset.csv"

MODELS_DIR = "models"
REPORTS_DIR = "reports"

FEATURE_COLS = [
    "area_ratio", "aspect_ratio", "solidity", "circularity",
    "norm_w", "norm_h", "edge_density",
    "hu0", "hu1", "hu2", "hu3", "hu4", "hu5", "hu6",
    "h_bin0", "h_bin1", "h_bin2", "h_bin3", "h_bin4", "h_bin5",
    "h_bin6", "h_bin7", "h_bin8", "h_bin9", "h_bin10", "h_bin11",
    "s_bin0", "s_bin1", "s_bin2", "s_bin3",
    "v_bin0", "v_bin1", "v_bin2", "v_bin3",
]

TARGET_FRUITS = [
    "Banana", "Cucumber", "Apple Red", "Apple",
    "Orange", "Blackberry", "Onion White",
]

MATURITY_LABELS = ["Unripe", "Ripen", "Overripe"]
DEFECTS_LABELS  = ["No Defects", "With Defects"]
GRADE_LABELS    = ["A", "B", "C"]


def load_data(csv_path: str = FEATURES_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = FEATURE_COLS + ["MaturityID", "DefectsID", "Grade"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu columns: {missing}")
    df = df.dropna(subset=FEATURE_COLS)
    return df


def _save_report(y_true, y_pred, target_name: str, label_names: list):
    report = classification_report(
        y_true, y_pred, target_names=label_names, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    path = os.path.join(REPORTS_DIR, f"{target_name}_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"=== {target_name} ===\n\n")
        f.write(report)
        f.write(f"\nConfusion Matrix:\n{cm}\n")
    print(f"[report] {path}")


def run():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = load_data()

    df["_strat_key"] = (
        df["Grade"].astype(str) + "_" +
        df["MaturityID"].astype(str) + "_" +
        df["DefectsID"].astype(str)
    )

    X = df[FEATURE_COLS].values

    X_train_raw, X_test_raw, idx_train, idx_test = train_test_split(
        X, df.index,
        test_size=0.2,
        random_state=42,
        stratify=df["_strat_key"],
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    df_train = df.loc[idx_train]
    df_test  = df.loc[idx_test]

    grade_enc = LabelEncoder().fit(GRADE_LABELS)

    y_train_multi = np.column_stack([
        df_train["MaturityID"].values,
        df_train["DefectsID"].values,
        grade_enc.transform(df_train["Grade"].values),
    ])
    y_test_multi = np.column_stack([
        df_test["MaturityID"].values,
        df_test["DefectsID"].values,
        grade_enc.transform(df_test["Grade"].values),
    ])

    base_rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model_multi = MultiOutputClassifier(base_rf, n_jobs=-1)
    model_multi.fit(X_train, y_train_multi)

    y_pred_multi = model_multi.predict(X_test)

    target_configs = [
        ("maturity", MATURITY_LABELS, 0),
        ("defects",  DEFECTS_LABELS,  1),
        ("grade",    GRADE_LABELS,    2),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, label_names, col_idx in target_configs:
        y_true_col = y_test_multi[:, col_idx]
        y_pred_col = y_pred_multi[:, col_idx]

        f1 = f1_score(y_true_col, y_pred_col, average="macro", zero_division=0)

        cv_scores = cross_val_score(
            model_multi.estimators_[col_idx],
            X_train,
            y_train_multi[:, col_idx],
            cv=cv,
            scoring="f1_macro",
        )
        print(f"[{name}] test F1={f1:.3f} | "
              f"CV F1={cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        _save_report(y_true_col, y_pred_col, name, label_names)

    joblib.dump(model_multi, os.path.join(MODELS_DIR, "model_multi.pkl"))
    joblib.dump(grade_enc,   os.path.join(MODELS_DIR, "grade_encoder.pkl"))

    df_fruit = df[df["FruitType"].isin(TARGET_FRUITS)].copy()
    
    balanced_dfs = []
    for fruit in TARGET_FRUITS:
        df_sub = df_fruit[df_fruit["FruitType"] == fruit]
        if len(df_sub) > 500:
            df_sub = df_sub.sample(n=500, random_state=42)
        balanced_dfs.append(df_sub)
        
    df_fruit_balanced = pd.concat(balanced_dfs)
    X_f = df_fruit_balanced[FEATURE_COLS].values
    y_f = df_fruit_balanced["FruitType"].values

    X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
        X_f, y_f, test_size=0.2, random_state=42, stratify=y_f
    )

    scaler_f = StandardScaler()
    X_tr_f = scaler_f.fit_transform(X_tr_f)
    X_te_f = scaler_f.transform(X_te_f)
    joblib.dump(scaler_f, os.path.join(MODELS_DIR, "scaler_fruittype.pkl"))

    model_fruit = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model_fruit.fit(X_tr_f, y_tr_f)
    y_pred_f = model_fruit.predict(X_te_f)

    f1_fruit = f1_score(y_te_f, y_pred_f, average="macro", zero_division=0)

    cv_scores_f = cross_val_score(
        model_fruit, X_tr_f, y_tr_f, cv=cv, scoring="f1_macro"
    )
    print(f"[fruittype] test F1={f1_fruit:.3f} | "
          f"CV F1={cv_scores_f.mean():.3f} ± {cv_scores_f.std():.3f}")

    _save_report(y_te_f, y_pred_f, "fruittype", TARGET_FRUITS)

    print("\n[STEP] Training IsolationForest for Out-Of-Distribution detection...")
    model_anomaly = IsolationForest(
        n_estimators=150,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    model_anomaly.fit(X_tr_f)
    y_pred_anomaly = model_anomaly.predict(X_te_f)
    print(f"[anomaly] Inliers ratio on test set: {np.mean(y_pred_anomaly == 1):.1%}")

    joblib.dump(model_fruit,   os.path.join(MODELS_DIR, "model_fruittype.pkl"))
    joblib.dump(TARGET_FRUITS, os.path.join(MODELS_DIR, "fruittype_classes.pkl"))
    joblib.dump(model_anomaly,  os.path.join(MODELS_DIR, "model_anomaly.pkl"))


if __name__ == "__main__":
    run()