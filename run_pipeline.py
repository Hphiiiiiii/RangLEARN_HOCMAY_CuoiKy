import os
import sys
import time
import subprocess


PIPELINE_STEPS = [
    ("Buoc 1/5: Trich xuat dac trung khung xuong tay", "src/02_extract_features.py"),
    ("Buoc 2/5: Phan tich va truc quan hoa du lieu (EDA)", "src/03_eda_visualize.py"),
    ("Buoc 3/5: Huan luyen mo hinh cu chi tinh (Static)", "src/04_train_static.py"),
    ("Buoc 4/5: Huan luyen mo hinh cu chi dong (Dynamic)", "src/05_train_dynamic.py"),
    ("Buoc 5/5: Danh gia tong hop & Xuat bieu do", "src/06_evaluate_all.py"),
]


def main():
    start_all = time.time()
    print("===============================================================")
    print("   KHOI CHAY PIPELINE NHAN DIEN NGON NGU KY HIEU TIENG VIET    ")
    print("===============================================================")

    for title, script_path in PIPELINE_STEPS:
        if not os.path.exists(script_path):
            print(f"\n[LOI] Khong tim thay file: {script_path}")
            sys.exit(1)

        print(f"\n>>> {title} ({script_path}) ...")
        step_start = time.time()
        result = subprocess.run([sys.executable, script_path], check=False)

        if result.returncode != 0:
            print(f"\n[DUNG PIPELINE] Loi xay ra tai {script_path} (ma loi: {result.returncode}).")
            sys.exit(result.returncode)

        print(f"[XONG] Hoan thanh trong {time.time() - step_start:.1f}s")

    total_time = time.time() - start_all
    print("\n===============================================================")
    print(f"   HOAN TAT TOAN BO PIPELINE TRONG {total_time:.1f} GIAY!         ")
    print("===============================================================")


if __name__ == "__main__":
    main()