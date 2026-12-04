import numpy as np
from scipy.interpolate import interp1d


def rotate_xy_2d(pts_xyz: np.ndarray, angle_deg: float) -> np.ndarray:
    """Xoay tọa độ (x, y) quanh trục Z một góc angle_deg (độ), giữ nguyên z."""
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    out = pts_xyz.copy()
    out[..., :2] = out[..., :2] @ rot.T
    return out


def augment_single_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Tăng cường 1 chuỗi động shape (T, 90):
      - [0:63]: 21 landmarks chuẩn hóa (shape (T, 21, 3))
      - [63:78]: 15 góc khớp (bất biến với xoay và tỷ lệ đồng nhất)
      - [78:84]: quỹ đạo cổ tay & ngón trỏ (shape (T, 2, 3))
      - [84:90]: vận tốc cổ tay & ngón trỏ (shape (T, 2, 3))
    """
    T, D = seq.shape
    aug = seq.copy()

    # 1. Co giãn tốc độ thời gian (Time Warping: 0.85x - 1.18x)
    gamma = rng.uniform(0.85, 1.18)
    t_orig = np.linspace(0.0, 1.0, T)
    t_warp = np.clip(t_orig ** gamma, 0.0, 1.0)
    interp_fn = interp1d(t_orig, aug, kind="linear", axis=0, fill_value="extrapolate")
    aug = interp_fn(t_warp).astype(np.float32)

    # Cập nhật lại vận tốc theo bước thời gian mới
    dt_ratio = np.gradient(t_warp) / (np.gradient(t_orig) + 1e-8)
    aug[:, 84:90] *= dt_ratio[:, None].astype(np.float32)

    # 2. Xoay nhẹ trong mặt phẳng camera (-8 đến +8 độ)
    angle = rng.uniform(-8.0, 8.0)
    lm = aug[:, :63].reshape(T, 21, 3)
    traj = aug[:, 78:84].reshape(T, 2, 3)
    vel = aug[:, 84:90].reshape(T, 2, 3)

    aug[:, :63] = rotate_xy_2d(lm, angle).reshape(T, 63)
    aug[:, 78:84] = rotate_xy_2d(traj, angle).reshape(T, 6)
    aug[:, 84:90] = rotate_xy_2d(vel, angle).reshape(T, 6)

    # 3. Co giãn biên độ quỹ đạo (0.9 đến 1.1)
    scale = rng.uniform(0.90, 1.10)
    aug[:, 78:90] *= scale

    # 4. Nhiễu Gaussian nhỏ mô phỏng rung tay tự nhiên
    noise = rng.normal(0.0, 0.005, size=aug.shape).astype(np.float32)
    noise[:, 63:78] *= 0.2   # Nhiễu góc nhỏ hơn
    noise[0, 78:84] = 0.0    # Giữ gốc quỹ đạo frame 0 bằng 0
    aug += noise

    return aug


def augment_dynamic_dataset(X: np.ndarray, y: np.ndarray, factor: int = 4, seed: int = 42):
    """Nhân tập dữ liệu động lên `factor` lần (giữ nguyên tập gốc + (factor-1) bản biến đổi)."""
    if factor <= 1:
        return X, y
    rng = np.random.default_rng(seed)
    X_list = [X]
    y_list = [y]
    for _ in range(factor - 1):
        X_aug = np.array([augment_single_sequence(seq, rng) for seq in X], dtype=np.float32)
        X_list.append(X_aug)
        y_list.append(y.copy())
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)