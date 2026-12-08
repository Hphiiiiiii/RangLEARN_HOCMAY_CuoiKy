import os
import json
import yaml
import pickle
import numpy as np
import pandas as pd
from utils.landmarks import (
    extract_landmarks_from_video,
    extract_static_features,
    build_dynamic_sequence,
)


def load_configs():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(cfg["paths"]["label_map"], "r", encoding="utf-8") as f:
        label_map = json.load(f)
    return cfg, label_map


def build_golden_templates(cfg, label_map):
    tpl_dir = cfg["paths"]["templates_dir"]
    proc_dir = cfg["paths"]["processed_dir"]
    os.makedirs(proc_dir, exist_ok=True)

    min_conf = cfg["data"]["min_detection_conf"]
    seq_len = cfg["data"]["dynamic_seq_length"]

    templates = {"static": {}, "dynamic": {}}

    static_dir = os.path.join(tpl_dir, "static")
    if os.path.exists(static_dir):
        for fname in sorted(os.listdir(static_dir)):
            if not fname.lower().endswith(".mp4"):
                continue
            label = os.path.splitext(fname)[0]
            vpath = os.path.join(static_dir, fname)
            frames_pts, _ = extract_landmarks_from_video(vpath, min_det_conf=min_conf, stride=2)
            if len(frames_pts) == 0:
                print(f"[CANH BAO TEMPLATE] Khong thay ban tay trong: {vpath}")
                continue
            feats, angles = [], []
            for pts in frames_pts:
                f_vec, ang, _ = extract_static_features(pts)
                f_vec = np.nan_to_num(f_vec, nan=0.0, posinf=0.0, neginf=0.0)
                feats.append(f_vec)
                angles.append(ang)
            templates["static"][label] = {
                "mean_angles": np.mean(angles, axis=0).astype(np.float32),
                "mean_shape": np.mean(feats, axis=0).astype(np.float32),
            }

    dyn_dir = os.path.join(tpl_dir, "dynamic")
    if os.path.exists(dyn_dir):
        for fname in sorted(os.listdir(dyn_dir)):
            if not fname.lower().endswith(".mp4"):
                continue
            label = os.path.splitext(fname)[0]
            vpath = os.path.join(dyn_dir, fname)
            frames_pts, _ = extract_landmarks_from_video(vpath, min_det_conf=min_conf, stride=1)
            _, norm_traj, mean_ang = build_dynamic_sequence(frames_pts, target_len=seq_len, trim=True)
            if norm_traj is None:
                print(f"[CANH BAO TEMPLATE] Video dong qua ngan/loi: {vpath}")
                continue
            templates["dynamic"][label] = {
                "mean_angles": mean_ang,
                "trajectory": norm_traj,
            }

    out_tpl = os.path.join(proc_dir, "golden_templates.pkl")
    with open(out_tpl, "wb") as f:
        pickle.dump(templates, f)
    print(f"[OK] Da tao golden_templates.pkl | Static: {len(templates['static'])} nhan | Dynamic: {len(templates['dynamic'])} nhan")


def process_raw_datasets(cfg, label_map):
    raw_dir = cfg["paths"]["raw_dir"]
    proc_dir = cfg["paths"]["processed_dir"]
    cache_dir = os.path.join(proc_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    min_conf = cfg["data"]["min_detection_conf"]
    stride = cfg["data"]["static_frame_stride"]
    seq_len = cfg["data"]["dynamic_seq_length"]

    sample_feat, _, _ = extract_static_features(np.zeros((21, 3), dtype=np.float32))
    static_dim = len(sample_feat)

    static_rows = []
    dyn_X, dyn_y, dyn_person, dyn_video = [], [], [], []
    warnings = []

    if not os.path.exists(raw_dir):
        print("[THONG BAO] Chua co thu muc data/raw.")
        return

    for person_id in sorted(os.listdir(raw_dir)):
        person_path = os.path.join(raw_dir, person_id)
        if not os.path.isdir(person_path):
            continue

        for mode in ["static", "dynamic"]:
            mode_path = os.path.join(person_path, mode)
            if not os.path.isdir(mode_path):
                continue

            for label in sorted(os.listdir(mode_path)):
                label_path = os.path.join(mode_path, label)
                if not os.path.isdir(label_path):
                    continue
                if label not in label_map[mode]:
                    warnings.append(f"Bo qua thu muc nhan la: {label_path}")
                    continue

                for fname in sorted(os.listdir(label_path)):
                    if not fname.lower().endswith(".mp4"):
                        continue
                    vpath = os.path.join(label_path, fname)
                    mtime = int(os.path.getmtime(vpath))
                    stem = os.path.splitext(fname)[0]

                    if mode == "static":
                        cache_key = f"{person_id}__static__{label}__{stem}_{mtime}_d{static_dim}.npy"
                        cache_file = os.path.join(cache_dir, cache_key)

                        if os.path.exists(cache_file):
                            feats_arr = np.load(cache_file)
                        else:
                            frames_pts, total_read = extract_landmarks_from_video(
                                vpath, min_det_conf=min_conf, stride=stride
                            )
                            if len(frames_pts) == 0:
                                warnings.append(f"Khong bat duoc ban tay nao: {vpath}")
                                continue
                            if total_read > 0 and (len(frames_pts) / total_read) < 0.7:
                                warnings.append(f"Mat >30% frame ban tay: {vpath} ({len(frames_pts)}/{total_read})")

                            feats_arr = np.array(
                                [extract_static_features(p)[0] for p in frames_pts], dtype=np.float32
                            )
                            feats_arr = np.nan_to_num(feats_arr, nan=0.0, posinf=0.0, neginf=0.0)
                            np.save(cache_file, feats_arr)

                        for row in feats_arr:
                            static_rows.append(list(row) + [label, person_id, fname])

                    elif mode == "dynamic":
                        cache_key = f"{person_id}__dynamic__{label}__{stem}_{mtime}_L{seq_len}.npy"
                        cache_file = os.path.join(cache_dir, cache_key)

                        if os.path.exists(cache_file):
                            seq_90 = np.load(cache_file)
                        else:
                            frames_pts, _ = extract_landmarks_from_video(
                                vpath, min_det_conf=min_conf, stride=1
                            )
                            seq_90, _, _ = build_dynamic_sequence(frames_pts, target_len=seq_len, trim=True)
                            if seq_90 is None:
                                warnings.append(f"Video dong khong du frame hop le: {vpath}")
                                continue
                            seq_90 = np.nan_to_num(seq_90, nan=0.0, posinf=0.0, neginf=0.0)
                            np.save(cache_file, seq_90)

                        if seq_90.size > 0:
                            dyn_X.append(seq_90)
                            dyn_y.append(label)
                            dyn_person.append(person_id)
                            dyn_video.append(fname)

    if len(static_rows) > 0:
        feat_dim = len(static_rows[0]) - 3
        cols = [f"f_{i}" for i in range(feat_dim)] + ["label", "person_id", "video_name"]
        df_static = pd.DataFrame(static_rows, columns=cols)
        df_static.dropna(inplace=True)
        out_csv = os.path.join(proc_dir, "static_features.csv")
        df_static.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"\n[OK] Da luu {out_csv} | Tong so mau frame tinh: {len(df_static)} | So chieu: {feat_dim}")
        print(pd.crosstab(df_static["label"], df_static["person_id"]))

        if "N" in df_static["label"].values and "M" in df_static["label"].values:
            feat_cols = [f"f_{i}" for i in range(feat_dim)]
            mean_n = df_static[df_static["label"] == "N"][feat_cols].mean().values
            mean_m = df_static[df_static["label"] == "M"][feat_cols].mean().values
            nm_dist = float(np.linalg.norm(mean_n - mean_m))
            print(f"[QA N vs M] Khoang cach vector trung binh N - M: {nm_dist:.4f}")
            if nm_dist < 0.35:
                warnings.append(f"Khoang cach dac trung N va M qua gan ({nm_dist:.4f}), de bi nhan nham!")
    else:
        print("\n[CHUA CO DATA] Chua co video static trong data/raw/.")

    if len(dyn_X) > 0:
        X_arr = np.array(dyn_X, dtype=np.float32)
        y_arr = np.array(dyn_y)
        p_arr = np.array(dyn_person)
        v_arr = np.array(dyn_video)
        out_npz = os.path.join(proc_dir, "dynamic_features.npz")
        np.savez_compressed(out_npz, X=X_arr, y=y_arr, person_id=p_arr, video_name=v_arr)
        print(f"\n[OK] Da luu {out_npz} | Shape X: {X_arr.shape}")
        print(pd.crosstab(pd.Series(y_arr, name="label"), pd.Series(p_arr, name="person_id")))
    else:
        print("\n[CHUA CO DATA] Chua co video dynamic trong data/raw/.")

    if warnings:
        print("\n=== CANH BAO KIEM DINH DU LIEU (QA) ===")
        for w in warnings:
            print(" -", w)


if __name__ == "__main__":
    cfg, label_map = load_configs()
    build_golden_templates(cfg, label_map)
    process_raw_datasets(cfg, label_map)