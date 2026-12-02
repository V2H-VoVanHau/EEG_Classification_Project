import argparse
import os
import subprocess
from src.eegoddball.config import DATA_DIR, SAMPLE_SUBJECTS, SUBJECTS

def download_data(subjects):
    """Tải metadata và dữ liệu Oddball của các người trong `subjects` từ OpenNeuro (ds004621)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    #tải metadata
    print("[1/2] tải metadata chung ")
    cmd_meta = (
        f'aws s3 sync --no-sign-request s3://openneuro.org/ds004621 {DATA_DIR} '
        '--exclude "*" --include "*.json" --include "*.tsv"'
    )
    subprocess.run(cmd_meta, shell=True, check=True)
    
    # tải riêng file tác vụ Oddball của từng đối tượng
    for sub in subjects:
        print(f"[2/2] tải dữ liệu Oddball cho đối tượng {sub}")
        cmd_data = (
            f'aws s3 sync --no-sign-request s3://openneuro.org/ds004621/sub-{sub} {DATA_DIR}/sub-{sub} '
            '--exclude "*" --include "*task-oddball*"'
        )
        subprocess.run(cmd_data, shell=True, check=True)
        
    print(f"Tải xong {len(subjects)} người. Dữ liệu được lưu tại:", DATA_DIR)

def download_sample_data():
    """Tải 3 người mẫu (SAMPLE_SUBJECTS) — giữ để tương thích với cách gọi cũ."""
    download_data(SAMPLE_SUBJECTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tải dữ liệu Oddball ds004621 từ OpenNeuro (cần AWS CLI).")
    parser.add_argument("--all", action="store_true", help="Tải đủ 42 người (mặc định: 3 người mẫu trong SAMPLE_SUBJECTS).")
    parser.add_argument("--subjects", nargs="+", help="Tải các người chỉ định, vd: --subjects 01 02 03.")
    args = parser.parse_args()
    download_data(SUBJECTS if args.all else (args.subjects or SAMPLE_SUBJECTS))