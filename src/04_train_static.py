import os
import inspect
import yaml
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier


def load_config():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_feature_columns(df: pd.DataFrame) -> list:
    feat_cols = [c for c in df.columns if c.startswith("f_")]
    return sorted(feat_cols, key=lambda c: int(c.split("_")[1]))


def make_adaboost(seed: int) -> AdaBoostClassifier:
    sig = inspect.signature(AdaBoostClassifier.__init__)
    if "algorithm" in sig.parameters:
        return AdaBoostClassifier(random_state=seed, algorithm="SAMME")
    return AdaBoostClassifier(random_state=seed)


def split_by_person(df: pd.DataFrame, test_persons: list, seed: int):
    is_test = df["person_id"].isin(test_persons)
    if is_test.sum() > 0 and (~is_test).sum() > 0:
        train_df = df[~is_test].reset_index(drop=True)
        test_df = df[is_test].reset_index(drop=True)
        print(
            f"[CHIA TAP DOC LAP] Train persons: {train_df['person_id'].unique().tolist()} ({len(train_df)} mau) | "
            f"Test persons: {test_df['person_id'].unique().tolist()} ({len(test_df)} mau)"
        )
        return train_df, test_df

    print("[CANH BAO] Chua du du lieu theo person_id -> Chia theo nhom video (80/20) de tranh ro ri frame.")
    groups = df["person_id"].astype(str) + "__" + df["video_name"].astype(str)
    if groups.nunique() >= 5:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train_idx, test_idx = next(sgkf.split(df, df["label"], groups))
        return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

    return train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)


def build_safe_cv_splits(train_df: pd.DataFrame, y_train: np.ndarray, groups: pd.Series, desired_folds: int, seed: int):
    """Tạo danh sách fold theo nhóm video và đảm bảo mọi fold Train đều có đủ tất cả các lớp."""
    num_classes = len(np.unique(y_train))
    min_videos_per_class = int(
        train_df.assign(_grp=groups).groupby("label")["_grp"].nunique().min()
    )

    if min_videos_per_class >= 2:
        n_splits = min(desired_folds, min_videos_per_class)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        raw_splits = list(splitter.split(train_df, y_train, groups.values))
        mode_str = f"{n_splits}-Fold SafeGroupCV (theo video)"
    else:
        min_samples = int(pd.Series(y_train).value_counts().min())
        n_splits = max(2, min(desired_folds, min_samples))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        raw_splits = list(splitter.split(train_df, y_train))
        mode_str = f"{n_splits}-Fold StratifiedCV"

    safe_splits = []
    group_vals = groups.values
    for tr_idx, val_idx in raw_splits:
        tr_set = set(tr_idx.tolist())
        val_list = val_idx.tolist()
        missing_classes = set(range(num_classes)) - set(np.unique(y_train[list(tr_set)]))

        for mc in missing_classes:
            mc_val_indices = [i for i in val_list if y_train[i] == mc]
            if mc_val_indices:
                target_grp = group_vals[mc_val_indices[0]]
                move_indices = [i for i in val_list if group_vals[i] == target_grp]
                tr_set.update(move_indices)
                val_list = [i for i in val_list if group_vals[i] != target_grp]

        if len(val_list) > 0:
            safe_splits.append((np.array(sorted(tr_set)), np.array(val_list)))

    return safe_splits, mode_str


def run_normalization_ablation(X_tr, y_tr, X_te, y_te, X_tr_norm, X_te_norm, tables_dir, seed):
    """Thí nghiệm đối chứng tác động của chuẩn hóa dữ liệu (không vs có StandardScaler)."""
    rows = []
    configs = [
        ("kNN (k=5)", KNeighborsClassifier(n_neighbors=5)),
        ("ANN (MLP 128-64)", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed)),
    ]
    for name, clf_raw in configs:
        clf_raw.fit(X_tr, y_tr)
        pred_raw = clf_raw.predict(X_te)

        clf_norm = clf_raw.__class__(**clf_raw.get_params())
        clf_norm.fit(X_tr_norm, y_tr)
        pred_norm = clf_norm.predict(X_te_norm)

        rows.append({
            "Model": name,
            "Acc_Without_Norm": round(accuracy_score(y_te, pred_raw) * 100, 2),
            "F1_Without_Norm": round(f1_score(y_te, pred_raw, average="macro") * 100, 2),
            "Acc_With_StandardScaler": round(accuracy_score(y_te, pred_norm) * 100, 2),
            "F1_With_StandardScaler": round(f1_score(y_te, pred_norm, average="macro") * 100, 2),
        })

    df_ablation = pd.DataFrame(rows)
    out_path = os.path.join(tables_dir, "static_normalization_comparison.csv")
    df_ablation.to_csv(out_path, index=False)
    print("\n=== DOI CHUNG CHUAN HOA DU LIEU (NORMALIZATION) ===")
    print(df_ablation.to_string(index=False))


def evaluate_nm_confusion(trained_models: dict, X_test: np.ndarray, y_test: np.ndarray, le: LabelEncoder):
    """Kiểm tra riêng độ chính xác và tỷ lệ nhầm chéo giữa hai chữ N (2 ngón) và M (3 ngón)."""
    classes = list(le.classes_)
    if "N" not in classes or "M" not in classes:
        return

    idx_n = classes.index("N")
    idx_m = classes.index("M")
    mask_nm = (y_test == idx_n) | (y_test == idx_m)
    if mask_nm.sum() == 0:
        return

    print("\n=== KIEM TRA RIENG CAP CHU N (2 NGON) vs M (3 NGON) TREN TAP TEST ===")
    for name, clf in trained_models.items():
        preds = clf.predict(X_test)
        acc_nm = accuracy_score(y_test[mask_nm], preds[mask_nm]) * 100
        n_as_m = int(((y_test == idx_n) & (preds == idx_m)).sum())
        m_as_n = int(((y_test == idx_m) & (preds == idx_n)).sum())
        total_n = int((y_test == idx_n).sum())
        total_m = int((y_test == idx_m).sum())
        print(
            f" - {name:<15} | Acc(N,M): {acc_nm:6.2f}% | "
            f"N->M: {n_as_m}/{total_n} | M->N: {m_as_n}/{total_m}"
        )


def main():
    cfg = load_config()
    proc_dir = cfg["paths"]["processed_dir"]
    model_dir = os.path.join(cfg["paths"]["models_dir"], "static")
    fig_dir = cfg["paths"]["figures_dir"]
    tables_dir = cfg["paths"]["tables_dir"]
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    seed = cfg["data"]["random_seed"]
    static_csv = os.path.join(proc_dir, "static_features.csv")
    if not os.path.exists(static_csv):
        print("[LOI] Chua co static_features.csv. Hay chay 02_extract_features.py truoc!")
        return

    df = pd.read_csv(static_csv)
    feat_cols = get_feature_columns(df)
    print(f"[INFO] So chieu dac trung tinh nap tu CSV: {len(feat_cols)}")

    train_df, test_df = split_by_person(df, cfg["data"]["test_persons"], seed)

    valid_labels = set(train_df["label"].unique())
    test_df = test_df[test_df["label"].isin(valid_labels)].reset_index(drop=True)

    X_train_raw = train_df[feat_cols].values.astype(np.float32)
    X_test_raw = test_df[feat_cols].values.astype(np.float32)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].values)
    y_test = le.transform(test_df["label"].values)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    run_normalization_ablation(X_train_raw, y_train, X_test_raw, y_test, X_train, X_test, tables_dir, seed)

    train_groups = train_df["person_id"].astype(str) + "__" + train_df["video_name"].astype(str)
    cv_splits, cv_mode_str = build_safe_cv_splits(
        train_df, y_train, train_groups, int(cfg["training"]["cv_folds"]), seed
    )

    model_grids = {
        "Gaussian_NB": (GaussianNB(), {"var_smoothing": [1e-9, 1e-7, 1e-5]}),
        "Decision_Tree": (
            DecisionTreeClassifier(random_state=seed),
            {"criterion": ["gini", "entropy"], "max_depth": [10, 20, None]},
        ),
        "kNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7], "metric": ["euclidean", "manhattan"]}),
        "AdaBoost": (make_adaboost(seed), {"n_estimators": [50, 100], "learning_rate": [0.5, 1.0]}),
        "Random_Forest": (
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [15, None]},
        ),
        "XGBoost": (
            XGBClassifier(random_state=seed, eval_metric="mlogloss", n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]},
        ),
        "SVM": (
            SVC(probability=True, random_state=seed),
            {"C": [1.0, 10.0], "kernel": ["rbf", "linear"], "gamma": ["scale"]},
        ),
        "ANN_MLP": (
            MLPClassifier(early_stopping=True, validation_fraction=0.15, max_iter=300, random_state=seed),
            {"hidden_layer_sizes": [(128, 64), (256, 128)], "alpha": [1e-4, 1e-2]},
        ),
    }

    trained_models = {}
    cv_summary = []
    best_name, best_score, best_estimator = None, -1.0, None

    print(f"\n=== HUAN LUYEN & {cv_mode_str} ({len(model_grids)} MO HINH TINH) ===")
    for name, (estimator, params) in model_grids.items():
        gs = GridSearchCV(estimator, params, cv=cv_splits, scoring="f1_macro", error_score=0.0, n_jobs=-1)
        gs.fit(X_train, y_train)

        trained_models[name] = gs.best_estimator_
        cv_f1 = float(gs.best_score_)
        cv_summary.append({"Model": name, "Best_Params": str(gs.best_params_), "CV_Macro_F1": round(cv_f1 * 100, 2)})
        print(f" - {name:<15} | CV Macro-F1: {cv_f1*100:6.2f}% | Params: {gs.best_params_}")

        if cv_f1 > best_score:
            best_score = cv_f1
            best_name = name
            best_estimator = gs.best_estimator_

    pd.DataFrame(cv_summary).to_csv(os.path.join(tables_dir, "static_cv_results.csv"), index=False)

    evaluate_nm_confusion(trained_models, X_test, y_test, le)

    ann_model = trained_models["ANN_MLP"]
    if hasattr(ann_model, "loss_curve_"):
        plt.figure(figsize=(8, 4.5))
        plt.plot(ann_model.loss_curve_, label="Training Loss (Cross-Entropy)", linewidth=2)
        if hasattr(ann_model, "validation_scores_"):
            ax2 = plt.twinx()
            ax2.plot(ann_model.validation_scores_, color="green", linestyle="--", label="Validation Accuracy")
            ax2.set_ylabel("Validation Accuracy", color="green")
        plt.title("Duong cong huan luyen ANN (Bias - Variance Analysis)", fontsize=11, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, alpha=0.4)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "learning_curve_static_ann.png"), dpi=300)
        plt.close()

    joblib.dump(scaler, os.path.join(model_dir, "scaler_static.pkl"))
    joblib.dump(le, os.path.join(model_dir, "label_encoder_static.pkl"))
    joblib.dump(trained_models, os.path.join(model_dir, "all_static_models.pkl"))
    joblib.dump(best_estimator, os.path.join(model_dir, "best_static.pkl"))
    np.savez_compressed(os.path.join(model_dir, "static_test_split.npz"), X_test=X_test, y_test=y_test)

    print(f"\n[HOAN TAT] Mo hinh tinh tot nhat: {best_name} (CV Macro-F1 = {best_score*100:.2f}%) -> models/static/best_static.pkl")


if __name__ == "__main__":
    main()