import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands

# 15 bộ ba điểm khớp để tính góc gập của 5 ngón tay (mỗi ngón 3 góc)
JOINT_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Ngón cái (0-2)
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Ngón trỏ (3-5)
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # Ngón giữa (6-8)
    (0, 13, 14), (13, 14, 15), (14, 15, 16),# Ngón áp út (9-11)
    (0, 17, 18), (17, 18, 19), (18, 19, 20) # Ngón út (12-14)
]

FINGER_NAMES = ["Ngón cái", "Ngón trỏ", "Ngón giữa", "Ngón áp út", "Ngón út"]


def compute_joint_angles(pts: np.ndarray) -> np.ndarray:
    """Tính 15 góc gập khớp ngón tay (đơn vị radian) từ mảng (21, 3)."""
    angles = []
    for a, b, c in JOINT_TRIPLETS:
        v1 = pts[a] - pts[b]
        v2 = pts[c] - pts[b]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
        cos_val = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
        angles.append(np.arccos(cos_val))
    return np.array(angles, dtype=np.float32)


def extract_static_features(pts: np.ndarray):
    """
    Chuẩn hóa bất biến vị trí (theo cổ tay 0) và kích thước (khoảng cách 0 -> 9).
    Trả về: vector 78 chiều (63 tọa độ chuẩn hóa + 15 góc khớp), angles (15,), scale (float).
    """
    wrist = pts[0]
    scale = float(np.linalg.norm(pts[9] - wrist)) + 1e-8
    norm_pts = (pts - wrist) / scale
    angles = compute_joint_angles(pts)
    feat_78 = np.concatenate([norm_pts.flatten(), angles]).astype(np.float32)
    return feat_78, angles, scale


def trim_inactive_frames(frames_pts: list, vel_thresh: float = 0.015) -> list:
    """Cắt bỏ khoảng lặng đầu/cuối video động khi tay chưa bắt đầu di chuyển."""
    if len(frames_pts) <= 10:
        return frames_pts

    energies = []
    for t in range(1, len(frames_pts)):
        scale = np.linalg.norm(frames_pts[t][9] - frames_pts[t][0]) + 1e-8
        d_wrist = np.linalg.norm(frames_pts[t][0] - frames_pts[t - 1][0]) / scale
        d_index = np.linalg.norm(frames_pts[t][8] - frames_pts[t - 1][8]) / scale
        energies.append(0.5 * (d_wrist + d_index))

    active_idx = [i for i, e in enumerate(energies) if e >= vel_thresh]
    if len(active_idx) < 6:
        return frames_pts

    start = max(0, active_idx[0] - 1)
    end = min(len(frames_pts), active_idx[-1] + 2)
    return frames_pts[start:end]


def build_dynamic_sequence(frames_pts: list, target_len: int = 30, trim: bool = True):
    """
    Nội suy chuỗi khung hình về đúng target_len frames.
    Trả về:
      - seq_features: mảng (target_len, 90) = [78 hình dạng + 6 quỹ đạo + 6 vận tốc]
      - norm_traj: mảng (target_len, 6) quỹ đạo chuẩn hóa cổ tay & đầu ngón trỏ (dùng cho DTW)
      - mean_angles: mảng (15,) góc khớp trung bình
    """
    if trim:
        frames_pts = trim_inactive_frames(frames_pts)
    if len(frames_pts) < 5:
        return None, None, None

    indices = np.linspace(0, len(frames_pts) - 1, target_len).astype(int)
    sampled = [frames_pts[i] for i in indices]

    p0_wrist = sampled[0][0]
    p0_index = sampled[0][8]
    scale0 = float(np.linalg.norm(sampled[0][9] - p0_wrist)) + 1e-8

    seq_features = []
    norm_traj = []
    angles_list = []

    for t, pts in enumerate(sampled):
        shape_78, angles, scale_t = extract_static_features(pts)
        angles_list.append(angles)

        # Quỹ đạo tương đối so với điểm xuất phát frame 0 (6 chiều)
        traj_wrist = (pts[0] - p0_wrist) / scale0
        traj_index = (pts[8] - p0_index) / scale0
        traj_6 = np.concatenate([traj_wrist, traj_index]).astype(np.float32)
        norm_traj.append(traj_6)

        # Vận tốc tức thời giữa 2 frame liên tiếp (6 chiều)
        if t == 0:
            vel_6 = np.zeros(6, dtype=np.float32)
        else:
            vel_wrist = (pts[0] - sampled[t - 1][0]) / scale_t
            vel_index = (pts[8] - sampled[t - 1][8]) / scale_t
            vel_6 = np.concatenate([vel_wrist, vel_index]).astype(np.float32)

        feat_90 = np.concatenate([shape_78, traj_6, vel_6]).astype(np.float32)
        seq_features.append(feat_90)

    return (
        np.array(seq_features, dtype=np.float32),
        np.array(norm_traj, dtype=np.float32),
        np.mean(angles_list, axis=0).astype(np.float32),
    )


def compute_motion_energy(frames_pts: list) -> float:
    """Tính tổng biên độ dịch chuyển chuẩn hóa trong cửa sổ trượt (dùng cho Motion Gate)."""
    if len(frames_pts) < 2:
        return 0.0
    total = 0.0
    for t in range(1, len(frames_pts)):
        scale = np.linalg.norm(frames_pts[t][9] - frames_pts[t][0]) + 1e-8
        d_wrist = np.linalg.norm(frames_pts[t][0] - frames_pts[t - 1][0]) / scale
        d_index = np.linalg.norm(frames_pts[t][8] - frames_pts[t - 1][8]) / scale
        total += 0.5 * (d_wrist + d_index)
    return float(total)


def extract_landmarks_from_video(video_path: str, min_det_conf: float = 0.5, stride: int = 1):
    """Đọc video qua đường dẫn tương đối và trích xuất chuỗi tọa độ (21, 3)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[LOI DOC VIDEO] Khong mo duoc file: {video_path}")
        return [], 0

    frames_pts = []
    total_read = 0
    frame_idx = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=min_det_conf,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % stride == 0:
                total_read += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    lm = res.multi_hand_landmarks[0].landmark
                    pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
                    frames_pts.append(pts)
            frame_idx += 1

    cap.release()
    return frames_pts, total_read