import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands

# 15 bộ ba điểm khớp để tính góc gập của 5 ngón tay (mỗi ngón 3 góc)
JOINT_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),         # Ngón cái (0-2)
    (0, 5, 6), (5, 6, 7), (6, 7, 8),         # Ngón trỏ (3-5)
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   # Ngón giữa (6-8)
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Ngón áp út (9-11)
    (0, 17, 18), (17, 18, 19), (18, 19, 20)  # Ngón út (12-14)
]

FINGER_NAMES = ["Ngón cái", "Ngón trỏ", "Ngón giữa", "Ngón áp út", "Ngón út"]
FINGERTIP_IDS = (4, 8, 12, 16, 20)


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


def _extract_finger_discriminators(norm_pts: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """
    14 đặc trưng bất biến góc nghiêng & lật gương, chuyên tách nhóm chữ gập ngón
    qua ngón cái như N (2 ngón) vs M (3 ngón), S, T, A, E.
    """
    # Dựng hệ trục cục bộ của lòng bàn tay:
    # - u_up: hướng từ cổ tay (0) lên khớp gốc ngón giữa (9)
    # - u_across: hướng ngang từ ngón út (17) sang ngón trỏ (5), trực giao với u_up
    u_up = norm_pts[9] / (np.linalg.norm(norm_pts[9]) + 1e-8)
    across_raw = norm_pts[5] - norm_pts[17]
    across_ortho = across_raw - np.dot(across_raw, u_up) * u_up
    u_across = across_ortho / (np.linalg.norm(across_ortho) + 1e-8)

    # 1. Chênh lệch độ gập khớp giữa (PIP) của ngón giữa (idx 7), áp út (idx 10), út (idx 13)
    diff_mid_ring_pip = abs(float(angles[7] - angles[10]))
    diff_ring_pinky_pip = abs(float(angles[10] - angles[13]))

    # 2. Vị trí tương đối của đầu ngón cái (4) so với các khớp PIP (10, 14, 18) theo trục ngang bàn tay
    #    - Chữ N: thumb_minus_ring_across > 0 (ngón cái nằm bên phía ngón giữa)
    #    - Chữ M: thumb_minus_ring_across < 0 (ngón cái luồn qua nằm giữa áp út và út)
    thumb_across = float(np.dot(norm_pts[4], u_across))
    mid_pip_across = float(np.dot(norm_pts[10], u_across))
    ring_pip_across = float(np.dot(norm_pts[14], u_across))
    pinky_pip_across = float(np.dot(norm_pts[18], u_across))

    thumb_minus_ring_across = thumb_across - ring_pip_across
    thumb_minus_mid_across = thumb_across - mid_pip_across
    thumb_minus_pinky_across = thumb_across - pinky_pip_across

    # 3. Độ vươn dọc trục bàn tay (u_up) của đầu ngón giữa (12), áp út (16), út (20) và ngón cái (4)
    #    - Chữ M: ngón áp út (16) thả xuống ngang ngón giữa (12) -> ring_minus_mid_up gần 0
    #    - Chữ N: ngón áp út (16) cuộn sát vào lòng bàn tay như ngón út (20) -> ring_minus_pinky_up gần 0
    mid_tip_up = float(np.dot(norm_pts[12], u_up))
    ring_tip_up = float(np.dot(norm_pts[16], u_up))
    pinky_tip_up = float(np.dot(norm_pts[20], u_up))
    thumb_tip_up = float(np.dot(norm_pts[4], u_up))

    ring_minus_mid_up = ring_tip_up - mid_tip_up
    ring_minus_pinky_up = ring_tip_up - pinky_tip_up
    thumb_minus_ring_up = thumb_tip_up - ring_tip_up

    # 4. Khoảng cách 3D chuẩn hóa giữa đầu ngón cái, đầu ngón giữa, áp út và út
    dist_thumb_ring_pip = float(np.linalg.norm(norm_pts[4] - norm_pts[14]))
    dist_thumb_pinky_pip = float(np.linalg.norm(norm_pts[4] - norm_pts[18]))
    dist_thumb_ring_tip = float(np.linalg.norm(norm_pts[4] - norm_pts[16]))
    dist_mid_ring_tip = float(np.linalg.norm(norm_pts[12] - norm_pts[16]))
    dist_ring_pinky_tip = float(np.linalg.norm(norm_pts[16] - norm_pts[20]))
    dist_ring_tip_wrist = float(np.linalg.norm(norm_pts[16]))

    return np.array(
        [
            diff_mid_ring_pip,
            diff_ring_pinky_pip,
            thumb_minus_ring_across,
            thumb_minus_mid_across,
            thumb_minus_pinky_across,
            ring_minus_mid_up,
            ring_minus_pinky_up,
            thumb_minus_ring_up,
            dist_thumb_ring_pip,
            dist_thumb_pinky_pip,
            dist_thumb_ring_tip,
            dist_mid_ring_tip,
            dist_ring_pinky_tip,
            dist_ring_tip_wrist,
        ],
        dtype=np.float32,
    )


def extract_static_features(pts: np.ndarray):
    """
    Chuẩn hóa bất biến vị trí (theo cổ tay 0) và kích thước (khoảng cách 0 -> 9).
    Trả về: vector 92 chiều (63 tọa độ chuẩn hóa + 15 góc khớp + 14 đặc trưng phân tách ngón),
            angles (15,), scale (float).
    """
    wrist = pts[0]
    scale = float(np.linalg.norm(pts[9] - wrist)) + 1e-8
    norm_pts = (pts - wrist) / scale
    angles = compute_joint_angles(pts)
    disc_14 = _extract_finger_discriminators(norm_pts, angles)

    feat_vec = np.concatenate([norm_pts.flatten(), angles, disc_14]).astype(np.float32)
    feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=0.0, neginf=0.0)
    return feat_vec, angles, scale


def _frame_step_energy(prev_pts: np.ndarray, curr_pts: np.ndarray) -> float:
    """Tính năng lượng chuyển động chuẩn hóa giữa 2 frame dựa trên cổ tay và 5 đầu ngón tay."""
    scale = float(np.linalg.norm(curr_pts[9] - curr_pts[0])) + 1e-8
    d_wrist = float(np.linalg.norm(curr_pts[0] - prev_pts[0])) / scale
    d_tips = float(np.mean([np.linalg.norm(curr_pts[i] - prev_pts[i]) for i in FINGERTIP_IDS])) / scale
    return 0.5 * (d_wrist + d_tips)


def trim_inactive_frames(frames_pts: list, vel_thresh: float = 0.015) -> list:
    """Cắt bỏ khoảng lặng đầu/cuối video động khi tay chưa bắt đầu di chuyển."""
    if len(frames_pts) <= 10:
        return frames_pts

    energies = [_frame_step_energy(frames_pts[t - 1], frames_pts[t]) for t in range(1, len(frames_pts))]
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
      - seq_features: mảng (target_len, 104) = [92 hình dạng + 6 quỹ đạo + 6 vận tốc]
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
        shape_vec, angles, scale_t = extract_static_features(pts)
        angles_list.append(angles)

        # Quỹ đạo tương đối so với điểm xuất phát frame 0 (6 chiều)
        traj_wrist = (pts[0] - p0_wrist) / scale0
        traj_index = (pts[8] - p0_index) / scale0
        traj_6 = np.concatenate([traj_wrist, traj_index]).astype(np.float32)
        norm_traj.append(traj_6)

        # Vận tốc tức thời chuẩn hóa theo bước nhảy frame dt (6 chiều)
        if t == 0:
            vel_6 = np.zeros(6, dtype=np.float32)
        else:
            dt = float(max(1, indices[t] - indices[t - 1]))
            vel_wrist = (pts[0] - sampled[t - 1][0]) / (scale_t * dt)
            vel_index = (pts[8] - sampled[t - 1][8]) / (scale_t * dt)
            vel_6 = np.concatenate([vel_wrist, vel_index]).astype(np.float32)

        feat_dyn = np.concatenate([shape_vec, traj_6, vel_6]).astype(np.float32)
        feat_dyn = np.nan_to_num(feat_dyn, nan=0.0, posinf=0.0, neginf=0.0)
        seq_features.append(feat_dyn)

    return (
        np.array(seq_features, dtype=np.float32),
        np.array(norm_traj, dtype=np.float32),
        np.mean(angles_list, axis=0).astype(np.float32),
    )


def compute_motion_energy(frames_pts: list) -> float:
    """Tính tổng biên độ dịch chuyển chuẩn hóa trong cửa sổ trượt (dùng cho Motion Gate)."""
    if len(frames_pts) < 2:
        return 0.0
    total = sum(_frame_step_energy(frames_pts[t - 1], frames_pts[t]) for t in range(1, len(frames_pts)))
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
        model_complexity=1,
        min_detection_confidence=min_det_conf,
        min_tracking_confidence=max(0.5, min_det_conf),
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % stride == 0:
                total_read += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    lm = res.multi_hand_landmarks[0].landmark
                    pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
                    frames_pts.append(pts)
            frame_idx += 1

    cap.release()
    return frames_pts, total_read