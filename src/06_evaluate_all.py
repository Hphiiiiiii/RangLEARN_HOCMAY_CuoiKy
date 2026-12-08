import os
import glob
import yaml
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


class SequenceClassifier(nn.Module):
    """Kiến trúc mạng chuỗi khớp với file 05_train_dynamic.py để nạp trọng số."""
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, arch: str = "LSTM", dropout: float = 0.3):
        super().__init__()
        self.arch = arch
        rnn_cls = nn.LSTM if arch == "LSTM" else nn.RNN
        self.rnn = rnn_cls(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


def load_config():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(y_true, y_pred, branch: str, model_name: str) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    _, _, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "Branch": branch,
        "Model": model_name,
        "Accuracy (%)": round(acc * 100, 2),
        "Precision (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "F1-Weighted (%)": round(f1 * 100, 2),
        "F1-Macro (%)": round(f1_macro * 100, 2),
    }


def print_top_confusions(y_true, y_pred, class_names: list, top_k: int = 5):
    """Liệt kê các cặp nhãn bị dự đoán nhầm nhiều nhất để phục vụ phân tích lỗi (QA)."""
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)

    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                rate = (cm[i, j] / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
                pairs.append((int(cm[i, j]), rate, class_names[i], class_names[j]))

    pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not pairs:
        print(" -> Khong co cap nhan nao bi nham lan tren tap Test!")
        return

    print(f"--- Top {min(top_k, len(pairs))} cap nhan nham lan nhieu nhat ---")
    for cnt, rate, true_lbl, pred_lbl in pairs[:top_k]:
        print(f"   * Thuc te '{true_lbl}' -> Du doan '{pred_lbl}': {cnt} mau ({rate:.1f}%)")


def plot_confusion_matrix(y_true, y_pred, class_names, title: str, save_path: str):
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig_size = max(7.5, len(class_names) * 0.45)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=labels,
        yticks=labels,
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Nhan thuc te (True Label)",
        xlabel="Nhan du doan (Predicted Label)",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def evaluate_static_branch(models_root: str, fig_dir: str) -> list:
    static_dir = os.path.join(models_root, "static")
    if not os.path.exists(static_dir):
        print("[BO QUA] Chua tim thay thu muc models/static/.")
        return []

    split_files = glob.glob(os.path.join(static_dir, "*test_split*.npz"))
    le_files = glob.glob(os.path.join(static_dir, "*label_encoder*.pkl"))
    if not split_files or not le_files:
        print("[CANH BAO] Thieu file test_split hoac label_encoder trong models/static/.")
        return []

    split_data = np.load(split_files[0], allow_pickle=True)
    X_test = split_data["X_test"]
    y_test = split_data["y_test"]
    le = joblib.load(le_files[0])
    class_names = list(le.classes_)

    has_all_models = os.path.exists(os.path.join(static_dir, "all_static_models.pkl"))

    results = []
    best_model_name = None
    best_f1_macro = -1.0
    best_preds = None

    print("\n================ DANH GIA NHANH TINH (STATIC) ================")
    for pkl_path in sorted(glob.glob(os.path.join(static_dir, "*.pkl"))):
        fname = os.path.basename(pkl_path)
        if "scaler" in fname or "label_encoder" in fname:
            continue
        if has_all_models and fname == "best_static.pkl":
            continue

        obj = joblib.load(pkl_path)
        model_dict = obj if isinstance(obj, dict) else {os.path.splitext(fname)[0]: obj}

        for name, clf in model_dict.items():
            if not hasattr(clf, "predict"):
                continue
            y_pred = clf.predict(X_test)
            metrics = compute_metrics(y_test, y_pred, "Static", name)
            results.append(metrics)
            print(
                f" - {name:<18} | Acc: {metrics['Accuracy (%)']:6.2f}% | "
                f"F1-Macro: {metrics['F1-Macro (%)']:6.2f}% | "
                f"F1-Weighted: {metrics['F1-Weighted (%)']:6.2f}%"
            )

            if metrics["F1-Macro (%)"] > best_f1_macro:
                best_f1_macro = metrics["F1-Macro (%)"]
                best_model_name = name
                best_preds = y_pred

    if best_preds is not None:
        print(f"\n--- Bao cao chi tiet mo hinh tinh tot nhat ({best_model_name}) ---")
        print(
            classification_report(
                y_test,
                best_preds,
                labels=np.arange(len(class_names)),
                target_names=class_names,
                zero_division=0,
            )
        )
        print_top_confusions(y_test, best_preds, class_names, top_k=5)
        plot_confusion_matrix(
            y_test,
            best_preds,
            class_names,
            title=f"Confusion Matrix - Static ({best_model_name})",
            save_path=os.path.join(fig_dir, "confusion_matrix_static.png"),
        )

    return results


def load_torch_seq_checkpoint(ckpt_path: str) -> SequenceClassifier:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SequenceClassifier(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_classes=ckpt["num_classes"],
        arch=ckpt["arch"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def evaluate_dynamic_branch(models_root: str, fig_dir: str) -> list:
    dyn_dir = os.path.join(models_root, "dynamic")
    split_path = os.path.join(dyn_dir, "dynamic_test_split.npz")
    le_path = os.path.join(dyn_dir, "label_encoder_dynamic.pkl")

    if not os.path.exists(split_path) or not os.path.exists(le_path):
        print("[BO QUA] Chua co du lieu danh gia trong models/dynamic/.")
        return []

    split_data = np.load(split_path, allow_pickle=True)
    X_test = split_data["X_test"]
    X_test_ml = split_data["X_test_ml"]
    y_test = split_data["y_test"]
    le = joblib.load(le_path)
    class_names = list(le.classes_)

    results = []
    lstm_preds = None

    print("\n================ DANH GIA NHANH DONG (DYNAMIC) ================")
    for model_name, pt_file in [("LSTM", "best_lstm.pt"), ("RNN_Baseline", "rnn_baseline.pt")]:
        pt_path = os.path.join(dyn_dir, pt_file)
        if os.path.exists(pt_path):
            model = load_torch_seq_checkpoint(pt_path)
            with torch.no_grad():
                logits = model(torch.tensor(X_test, dtype=torch.float32))
                y_pred = logits.argmax(dim=1).numpy()

            metrics = compute_metrics(y_test, y_pred, "Dynamic", model_name)
            results.append(metrics)
            print(
                f" - {model_name:<18} | Acc: {metrics['Accuracy (%)']:6.2f}% | "
                f"F1-Macro: {metrics['F1-Macro (%)']:6.2f}% | "
                f"F1-Weighted: {metrics['F1-Weighted (%)']:6.2f}%"
            )
            if model_name == "LSTM":
                lstm_preds = y_pred

    ml_path = os.path.join(dyn_dir, "ml_baselines_dynamic.pkl")
    if os.path.exists(ml_path):
        ml_models = joblib.load(ml_path)
        for name, clf in ml_models.items():
            y_pred = clf.predict(X_test_ml)
            metrics = compute_metrics(y_test, y_pred, "Dynamic", name)
            results.append(metrics)
            print(
                f" - {name:<18} | Acc: {metrics['Accuracy (%)']:6.2f}% | "
                f"F1-Macro: {metrics['F1-Macro (%)']:6.2f}% | "
                f"F1-Weighted: {metrics['F1-Weighted (%)']:6.2f}%"
            )

    if lstm_preds is not None:
        print("\n--- Bao cao chi tiet mo hinh dong chu dao (LSTM) ---")
        print(
            classification_report(
                y_test,
                lstm_preds,
                labels=np.arange(len(class_names)),
                target_names=class_names,
                zero_division=0,
            )
        )
        print_top_confusions(y_test, lstm_preds, class_names, top_k=5)
        plot_confusion_matrix(
            y_test,
            lstm_preds,
            class_names,
            title="Confusion Matrix - Dynamic (LSTM)",
            save_path=os.path.join(fig_dir, "confusion_matrix_dynamic_lstm.png"),
        )

    return results


def plot_overall_comparison(df: pd.DataFrame, save_path: str):
    if df.empty:
        return
    labels = [f"{r['Model']} ({r['Branch']})" for _, r in df.iterrows()]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.15), 5.5))
    rects1 = ax.bar(x - width / 2, df["Accuracy (%)"], width, label="Accuracy (%)", color="#2b6cb0")
    rects2 = ax.bar(x + width / 2, df["F1-Macro (%)"], width, label="F1-Macro (%)", color="#38a169")

    ax.set_ylabel("Diem so (%)")
    ax.set_title("So sanh hieu nang cac mo hinh (Static & Dynamic)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 114)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.1f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.1f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    cfg = load_config()
    models_dir = cfg["paths"]["models_dir"]
    fig_dir = cfg["paths"]["figures_dir"]
    tables_dir = cfg.get("paths", {}).get("tables_dir", fig_dir)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    all_results = []
    all_results.extend(evaluate_static_branch(models_dir, fig_dir))
    all_results.extend(evaluate_dynamic_branch(models_dir, fig_dir))

    if not all_results:
        print("\n[LOI] Khong tim thay mo hinh nao de danh gia. Hay chay buoc 04 va 05 truoc!")
        return

    df_summary = pd.DataFrame(all_results)
    csv_path = os.path.join(tables_dir, "evaluation_summary.csv")
    df_summary.to_csv(csv_path, index=False, encoding="utf-8-sig")

    chart_path = os.path.join(fig_dir, "model_comparison_all.png")
    plot_overall_comparison(df_summary, chart_path)

    print("\n================ BANG TONG HOP KET QUA ================")
    print(df_summary.to_string(index=False))
    print(f"\n[HOAN TAT] Da xuat bang CSV -> {csv_path}")
    print(f"[HOAN TAT] Da xuat bieu do & Confusion Matrix -> {fig_dir}/")


if __name__ == "__main__":
    main()