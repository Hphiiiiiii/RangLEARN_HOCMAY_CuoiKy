import os
import json
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def load_configs():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(cfg["paths"]["label_map"], "r", encoding="utf-8") as f:
        label_map = json.load(f)
    return cfg, label_map


def plot_static_eda(df: pd.DataFrame, fig_dir: str, seed: int = 42):
    # 1. Biểu đồ phân bố số lượng mẫu từng nhãn theo người thực hiện
    ct = pd.crosstab(df["label"], df["person_id"])
    ax = ct.plot(kind="bar", stacked=True, figsize=(13, 5), colormap="Set2", edgecolor="black")
    ax.set_title("Phan bo so luong mau khung hinh tinh theo Nhan va Nguoi thuc hien", fontsize=12, fontweight="bold")
    ax.set_xlabel("Ma nhan ky tu")
    ax.set_ylabel("So luong mau (frames)")
    plt.xticks(rotation=0)
    plt.legend(title="Thanh vien")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_static_distribution.png"), dpi=300)
    plt.close()

    # 2. Heatmap ma trận tương quan giữa 15 góc gập khớp ngón tay (f_63 -> f_77)
    angle_cols = [f"f_{i}" for i in range(63, 78)]
    angle_names = [
        "Cai_1", "Cai_2", "Cai_3",
        "Tro_1", "Tro_2", "Tro_3",
        "Giua_1", "Giua_2", "Giua_3",
        "ApUt_1", "ApUt_2", "ApUt_3",
        "Ut_1", "Ut_2", "Ut_3"
    ]
    corr = df[angle_cols].corr()
    corr.index = angle_names
    corr.columns = angle_names

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, linewidths=0.5)
    plt.title("Ma tran tuong quan giua 15 goc gap khop ngon tay", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_angle_correlation_heatmap.png"), dpi=300)
    plt.close()

    # 3. Histogram phân bố một số góc khớp quan trọng (đầu ngón trỏ, giữa, cái)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    sample_angles = [("f_64", "Goc khop ngon cai"), ("f_67", "Goc khop ngon tro"), ("f_70", "Goc khop ngon giua")]
    for ax, (col, title) in zip(axes, sample_angles):
        sns.histplot(df[col], bins=30, kde=True, ax=ax, color="#2b5c8f")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Goc (radian)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_angle_histograms.png"), dpi=300)
    plt.close()

    # 4. Giảm chiều PCA & t-SNE 2D (lấy mẫu tối đa 2500 điểm để chạy nhanh và rõ)
    sample_df = df.sample(n=min(len(df), 2500), random_state=seed)
    X_sub = StandardScaler().fit_transform(sample_df[[f"f_{i}" for i in range(78)]].values)
    y_sub = sample_df["label"].values

    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(X_sub)
    tsne_2d = TSNE(n_components=2, perplexity=min(30, len(sample_df) - 1), random_state=seed).fit_transform(X_sub)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, emb, name in zip(axes, [pca_2d, tsne_2d], ["PCA 2D", "t-SNE 2D"]):
        sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=y_sub, palette="tab20", s=18, alpha=0.8, ax=ax, legend=False)
        ax.set_title(f"Truc quan cum du lieu tinh bang {name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Thanh phan 1")
        ax.set_ylabel("Thanh phan 2")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_static_pca_tsne.png"), dpi=300)
    plt.close()
    print("[OK] Da xuat 4 bieu do EDA nhanh Static vao outputs/figures/")


def plot_dynamic_eda(npz_path: str, fig_dir: str, seed: int = 42):
    data = np.load(npz_path, allow_pickle=True)
    X, y, person_id = data["X"], data["y"], data["person_id"]

    # 1. Phân bố mẫu động theo nhãn & người quay
    ct = pd.crosstab(pd.Series(y, name="label"), pd.Series(person_id, name="person_id"))
    ax = ct.plot(kind="bar", stacked=True, figsize=(12, 5), colormap="Set3", edgecolor="black")
    ax.set_title("Phan bo so luong chuoi cu chi dong theo Nhan va Nguoi thuc hien", fontsize=12, fontweight="bold")
    ax.set_xlabel("Ma nhan cu chi dong")
    ax.set_ylabel("So luong chuoi (clips)")
    plt.xticks(rotation=25)
    plt.legend(title="Thanh vien")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_dynamic_distribution.png"), dpi=300)
    plt.close()

    # 2. Trực quan quỹ đạo trung bình (x, y) của đầu ngón trỏ (index 81, 82) cho các dấu thanh
    tone_labels = [lbl for lbl in np.unique(y) if lbl.startswith("Dau_")]
    if len(tone_labels) > 0:
        plt.figure(figsize=(8, 6))
        for lbl in tone_labels:
            mean_seq = X[y == lbl].mean(axis=0)  # (30, 90)
            tx, ty = mean_seq[:, 81], -mean_seq[:, 82]  # Đảo dấu y để khớp trục màn hình
            plt.plot(tx, ty, marker="o", markersize=3, linewidth=2, label=lbl)
            plt.scatter(tx[0], ty[0], s=60, marker="s")  # Điểm bắt đầu
        plt.title("Quy dao chuyen dong trung binh dau ngon tro cua 5 dau thanh", fontsize=11, fontweight="bold")
        plt.xlabel("Do dich chuyen ngang chuan hoa (dx)")
        plt.ylabel("Do dich chuyen doc chuan hoa (-dy)")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "eda_dynamic_tone_trajectories.png"), dpi=300)
        plt.close()

    print("[OK] Da xuat bieu do EDA nhanh Dynamic vao outputs/figures/")


if __name__ == "__main__":
    cfg, _ = load_configs()
    fig_dir = cfg["paths"]["figures_dir"]
    proc_dir = cfg["paths"]["processed_dir"]
    os.makedirs(fig_dir, exist_ok=True)

    static_csv = os.path.join(proc_dir, "static_features.csv")
    dyn_npz = os.path.join(proc_dir, "dynamic_features.npz")

    if os.path.exists(static_csv):
        plot_static_eda(pd.read_csv(static_csv), fig_dir, cfg["data"]["random_seed"])
    else:
        print("[BO QUA] Chua co static_features.csv")

    if os.path.exists(dyn_npz):
        plot_dynamic_eda(dyn_npz, fig_dir, cfg["data"]["random_seed"])
    else:
        print("[BO QUA] Chua co dynamic_features.npz")