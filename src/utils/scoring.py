import os
import pickle
import joblib
import numpy as np
import pandas as pd


class GestureScorer:
    """Chấm điểm mức độ tương đồng của ký hiệu tay so với mẫu chuẩn."""

    def __init__(
        self,
        template_path: str = "Data/processed/golden_templates.pkl",
        processed_dir: str = "Data/processed",
    ):
        self.template_path = template_path
        self.templates = self._load_templates(template_path)
        self.fallback_templates = self._build_fallback_from_processed(processed_dir)

    @staticmethod
    def _load_templates(path: str) -> dict:
        if not os.path.exists(path):
            return {}
        try:
            data = joblib.load(path)
        except Exception:
            with open(path, "rb") as f:
                data = pickle.load(f)
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _build_fallback_from_processed(processed_dir: str) -> dict:
        """Tạo mẫu chuẩn trung bình trực tiếp từ static_features.csv và dynamic_features.npz."""
        fb = {"static": {}, "dynamic": {}}

        # 1. Nhánh tĩnh từ static_features.csv
        static_csv = os.path.join(processed_dir, "static_features.csv")
        if os.path.exists(static_csv):
            try:
                df = pd.read_csv(static_csv)
                feat_cols = [f"f_{i}" for i in range(78)]
                if "label" in df.columns and all(c in df.columns for c in feat_cols):
                    for lbl, group in df.groupby("label"):
                        fb["static"][str(lbl).strip().lower()] = (
                            group[feat_cols].values.mean(axis=0).astype(np.float32)
                        )
            except Exception:
                pass

        # 2. Nhánh động từ dynamic_features.npz
        dyn_npz = os.path.join(processed_dir, "dynamic_features.npz")
        if os.path.exists(dyn_npz):
            try:
                data = np.load(dyn_npz, allow_pickle=True)
                X, y = data["X"], data["y"]
                for lbl in np.unique(y):
                    fb["dynamic"][str(lbl).strip().lower()] = np.mean(X[y == lbl], axis=0).astype(np.float32)
            except Exception:
                pass

        return fb

    @staticmethod
    def _unwrap_array(entry, target_ndim: int, target_shape: tuple):
        if isinstance(entry, np.ndarray):
            arr = entry.astype(np.float32)
            if arr.ndim == target_ndim + 1:
                arr = np.mean(arr, axis=0)
            return arr

        if isinstance(entry, dict):
            preferred_keys = [
                "feat_78", "mean_feat", "features", "seq_features",
                "template", "centroid", "mean", "X", "angles", "mean_angles",
            ]
            for k in preferred_keys:
                if k in entry and isinstance(entry[k], np.ndarray):
                    arr = entry[k].astype(np.float32)
                    if arr.ndim == target_ndim + 1:
                        arr = np.mean(arr, axis=0)
                    if arr.shape == target_shape or (target_ndim == 1 and arr.shape == (15,)):
                        return arr

            for v in entry.values():
                if isinstance(v, np.ndarray):
                    arr = v.astype(np.float32)
                    if arr.ndim == target_ndim + 1:
                        arr = np.mean(arr, axis=0)
                    if arr.shape == target_shape:
                        return arr
        return None

    @staticmethod
    def _find_in_dict(d: dict, label_lower: str):
        if not isinstance(d, dict):
            return None
        for k, v in d.items():
            if str(k).strip().lower() == label_lower:
                return v
        return None

    def _get_label_template(self, label: str, sample: np.ndarray, mode: str = None):
        lbl_low = str(label).strip().lower()
        candidates = []

        if self.templates:
            if mode:
                branch_dict = self._find_in_dict(self.templates, mode.lower())
                if isinstance(branch_dict, dict):
                    hit = self._find_in_dict(branch_dict, lbl_low)
                    if hit is not None:
                        candidates.append(hit)

            hit_root = self._find_in_dict(self.templates, lbl_low)
            if hit_root is not None:
                candidates.append(hit_root)

            for v in self.templates.values():
                if isinstance(v, dict):
                    hit_sub = self._find_in_dict(v, lbl_low)
                    if hit_sub is not None:
                        candidates.append(hit_sub)

        for cand in candidates:
            arr = self._unwrap_array(cand, sample.ndim, sample.shape)
            if arr is not None:
                return arr

        if mode and mode.lower() in self.fallback_templates:
            if lbl_low in self.fallback_templates[mode.lower()]:
                return self.fallback_templates[mode.lower()][lbl_low]
        for b in ("static", "dynamic"):
            if lbl_low in self.fallback_templates[b]:
                return self.fallback_templates[b][lbl_low]

        return None

    @staticmethod
    def _align_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
        if seq.shape[0] == target_len:
            return seq
        old_idx = np.linspace(0, seq.shape[0] - 1, seq.shape[0])
        new_idx = np.linspace(0, seq.shape[0] - 1, target_len)
        aligned = np.zeros((target_len, seq.shape[1]), dtype=np.float32)
        for d in range(seq.shape[1]):
            aligned[:, d] = np.interp(new_idx, old_idx, seq[:, d])
        return aligned

    def score(self, sample: np.ndarray, label: str, mode: str = None) -> dict:
        sample = np.asarray(sample, dtype=np.float32)
        tmpl = self._get_label_template(label, sample, mode=mode)
        if tmpl is None:
            return {"score": 0.0, "grade": "Chua co mau", "feedback": f"Thieu mau '{label}'"}

        if sample.ndim == 1 and sample.shape[0] == 78 and tmpl.ndim == 1 and tmpl.shape[0] == 15:
            sample = sample[63:78]

        if sample.ndim == 2 and tmpl.ndim == 2 and sample.shape[0] != tmpl.shape[0]:
            sample = self._align_sequence(sample, tmpl.shape[0])

        u = sample.flatten()
        v = tmpl.flatten()
        if u.shape != v.shape:
            return {"score": 0.0, "grade": "Lech chieu", "feedback": "Khac kich thuoc mau"}

        norm_u = np.linalg.norm(u)
        norm_v = np.linalg.norm(v)
        cos_sim = 0.0 if (norm_u < 1e-8 or norm_v < 1e-8) else float(np.dot(u, v) / (norm_u * norm_v))
        cos_score = max(0.0, cos_sim) * 100.0

        rmse = float(np.sqrt(np.mean((u - v) ** 2)))
        dist_score = float(np.exp(-1.2 * rmse) * 100.0)

        final_score = round(float(np.clip(0.6 * cos_score + 0.4 * dist_score, 0.0, 100.0)), 1)

        if final_score >= 85.0:
            grade, feedback = "Xuat sac", "Ky hieu rat chuan!"
        elif final_score >= 70.0:
            grade, feedback = "Dat", "Tuong doi chuan."
        elif final_score >= 50.0:
            grade, feedback = "Can cai thien", "Chinh lai goc ban tay."
        else:
            grade, feedback = "Chua dat", "Sai dang tay hoac quy dao."

        return {"score": final_score, "grade": grade, "feedback": feedback}