import os
import yaml
import joblib
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier
from utils.augmentation import augment_dynamic_dataset


class SequenceClassifier(nn.Module):
    """Mạng hồi quy chuỗi (LSTM hoặc RNN) phân loại cử chỉ động."""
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
        last_step = out[:, -1, :]
        return self.head(last_step)


def load_config():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_train_test_split(X, y, test_size: float, seed: int):
    """Chia tập dữ liệu an toàn, chỉ bật stratify khi số mẫu test >= số lớp và mỗi lớp có >= 2 mẫu."""
    unique_cls, cls_counts = np.unique(y, return_counts=True)
    n_cls = len(unique_cls)
    n_test = int(np.ceil(len(y) * test_size))
    can_stratify = (cls_counts.min() >= 2) and (n_test >= n_cls) and ((len(y) - n_test) >= n_cls)
    strat = y if can_stratify else None
    return train_test_split(X, y, test_size=test_size, stratify=strat, random_state=seed)


def summarize_sequence_for_classical_ml(X: np.ndarray) -> np.ndarray:
    """Rút gọn chuỗi (N, T, D) -> vector phẳng (N, 7*D) để chạy đối chứng SVM và XGBoost."""
    T = X.shape[1]
    key_idx = np.linspace(0, T - 1, 5).astype(int)
    key_frames = X[:, key_idx, :].reshape(X.shape[0], -1)
    mean_feat = X.mean(axis=1)
    std_feat = X.std(axis=1)
    return np.concatenate([key_frames, mean_feat, std_feat], axis=1).astype(np.float32)


def train_torch_seq_model(X_tr, y_tr, X_val, y_val, num_classes, arch="LSTM", epochs=80, batch_size=32, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SequenceClassifier(input_dim=X_tr.shape[2], hidden_dim=64, num_classes=num_classes, arch=arch).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_val_t = torch.tensor(X_val).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * len(by)
            correct += (logits.argmax(dim=1) == by).sum().item()
            total += len(by)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_acc = (val_logits.argmax(dim=1) == y_val_t).float().mean().item()

        history["train_loss"].append(total_loss / total)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(correct / total)
        history["val_acc"].append(val_acc)

        is_better = (val_acc > best_val_acc) or (np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss)
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, history


def main():
    cfg = load_config()
    proc_dir = cfg["paths"]["processed_dir"]
    model_dir = os.path.join(cfg["paths"]["models_dir"], "dynamic")
    fig_dir = cfg["paths"]["figures_dir"]
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    seed = cfg["data"]["random_seed"]
    dyn_npz = os.path.join(proc_dir, "dynamic_features.npz")
    if not os.path.exists(dyn_npz):
        print("[LOI] Chua co dynamic_features.npz. Hay chay 02_extract_features.py truoc!")
        return

    data = np.load(dyn_npz, allow_pickle=True)
    X_all, y_all_str, person_all = data["X"], data["y"], data["person_id"]

    le = LabelEncoder()
    y_all = le.fit_transform(y_all_str)
    num_classes = len(le.classes_)

    counts = np.bincount(y_all, minlength=num_classes)
    for cls_idx, cnt in enumerate(counts):
        if cnt < 3:
            print(f"[THIEU MAU] Nhan '{le.classes_[cls_idx]}' chi co {cnt} clip (can it nhat 3-5 clip)!")

    # 1. Chia tập độc lập theo người thực hiện
    is_test = np.isin(person_all, cfg["data"]["test_persons"])
    if is_test.sum() > 0 and (~is_test).sum() > 0:
        X_train_full, y_train_full = X_all[~is_test], y_all[~is_test]
        X_test, y_test = X_all[is_test], y_all[is_test]
        print(f"[CHIA TAP DOC LAP DONG] Train: {len(X_train_full)} chuoi | Test: {len(X_test)} chuoi")
    else:
        print("[CANH BAO] Chua du du lieu theo person_id -> Tam chia 80/20.")
        X_train_full, X_test, y_train_full, y_test = safe_train_test_split(
            X_all, y_all, test_size=0.2, seed=seed
        )

    # Tách 15% từ Train làm Validation theo dõi hội tụ
    X_tr_raw, X_val_raw, y_tr_raw, y_val = safe_train_test_split(
        X_train_full, y_train_full, test_size=0.15, seed=seed
    )

    # Đảm bảo tập Train có đủ mọi lớp để tránh lỗi XGBoost/SVC khi có lớp chỉ có 1-2 clip
    missing_classes = set(range(num_classes)) - set(np.unique(y_tr_raw))
    if missing_classes:
        extra_X, extra_y = [], []
        for mc in missing_classes:
            idx = np.where(y_all == mc)[0][0]
            extra_X.append(X_all[idx])
            extra_y.append(y_all[idx])
        X_tr_raw = np.concatenate([X_tr_raw, np.array(extra_X)], axis=0)
        y_tr_raw = np.concatenate([y_tr_raw, np.array(extra_y)], axis=0)

    # 2. Data Augmentation CHỈ trên tập Train
    aug_factor = cfg["training"]["dynamic_aug_factor"]
    X_tr_aug, y_tr_aug = augment_dynamic_dataset(X_tr_raw, y_tr_raw, factor=aug_factor, seed=seed)
    print(f"[AUGMENTATION] Tap Train dong tang tu {len(X_tr_raw)} -> {len(X_tr_aug)} chuoi (x{aug_factor})")

    # 3. Chuẩn hóa đặc trưng chuỗi (fit trên X_tr_aug)
    N_tr, T, D = X_tr_aug.shape
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_aug.reshape(-1, D)).reshape(N_tr, T, D).astype(np.float32)
    X_val = scaler.transform(X_val_raw.reshape(-1, D)).reshape(len(X_val_raw), T, D).astype(np.float32)
    X_te = scaler.transform(X_test.reshape(-1, D)).reshape(len(X_test), T, D).astype(np.float32)

    # 4. Huấn luyện LSTM (chủ đạo) & RNN (đối chứng)
    epochs = cfg["training"]["lstm_epochs"]
    batch_size = cfg["training"]["batch_size"]
    print("\n=== HUAN LUYEN MO HINH CHUOI (LSTM & RNN) ===")
    lstm_model, lstm_hist = train_torch_seq_model(X_tr, y_tr_aug, X_val, y_val, num_classes, "LSTM", epochs, batch_size, 1e-3, seed)
    rnn_model, _ = train_torch_seq_model(X_tr, y_tr_aug, X_val, y_val, num_classes, "RNN", epochs, batch_size, 1e-3, seed)
    print(f" - LSTM Best Val Acc: {max(lstm_hist['val_acc'])*100:.2f}% | Best Val Loss: {min(lstm_hist['val_loss']):.4f}")

    # 5. Huấn luyện SVM & XGBoost đối chứng trên đặc trưng tóm tắt chuỗi
    X_tr_ml = summarize_sequence_for_classical_ml(X_tr)
    X_te_ml = summarize_sequence_for_classical_ml(X_te)

    svm_dyn = SVC(C=10.0, kernel="rbf", probability=True, random_state=seed).fit(X_tr_ml, y_tr_aug)
    xgb_dyn = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=seed,
    ).fit(X_tr_ml, y_tr_aug)

    # 6. Vẽ Learning Curve của LSTM
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(lstm_hist["train_loss"], label="Train Loss")
    axes[0].plot(lstm_hist["val_loss"], label="Val Loss")
    axes[0].set_title("LSTM Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(lstm_hist["train_acc"], label="Train Acc")
    axes[1].plot(lstm_hist["val_acc"], label="Val Acc")
    axes[1].set_title("LSTM Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "learning_curve_dynamic_lstm.png"), dpi=300)
    plt.close()

    # 7. Lưu toàn bộ artifacts nhánh động
    joblib.dump(scaler, os.path.join(model_dir, "scaler_dynamic.pkl"))
    joblib.dump(le, os.path.join(model_dir, "label_encoder_dynamic.pkl"))
    torch.save(
        {"state_dict": lstm_model.state_dict(), "input_dim": D, "hidden_dim": 64, "num_classes": num_classes, "arch": "LSTM"},
        os.path.join(model_dir, "best_lstm.pt"),
    )
    torch.save(
        {"state_dict": rnn_model.state_dict(), "input_dim": D, "hidden_dim": 64, "num_classes": num_classes, "arch": "RNN"},
        os.path.join(model_dir, "rnn_baseline.pt"),
    )
    joblib.dump({"SVM_Seq": svm_dyn, "XGBoost_Seq": xgb_dyn}, os.path.join(model_dir, "ml_baselines_dynamic.pkl"))
    np.savez_compressed(os.path.join(model_dir, "dynamic_test_split.npz"), X_test=X_te, X_test_ml=X_te_ml, y_test=y_test)

    print("[HOAN TAT] Da luu mo hinh LSTM, RNN va baseline ML -> models/dynamic/")


if __name__ == "__main__":
    main()