from pathlib import Path

import numpy as np
import pandas as pd

FILES = [
    Path("results/evaluation/model_comparison.csv"),
    Path("results/evaluation_eegnet_vs_logreg/model_comparison.csv"),
    Path("results/evaluation_eegnet_vs_svm/model_comparison.csv"),
    Path("results/evaluation_eegnet_vs_rf/model_comparison.csv"),
]

# Đọc đủ 4 bảng so sánh.
for path in FILES:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy: {path}")

df = pd.concat(
    [
        pd.read_csv(path).assign(source_file=str(path))
        for path in FILES
    ],
    ignore_index=True,
)

# Kiểm tra đúng nhóm 16 phép kiểm định.
keys = ["model_a", "model_b", "scheme", "metric"]

expected = {
    ("EEGNet", model, scheme, metric)
    for model in [
        "LDA-shrink-xDawn",
        "LogReg-xDAWN",
        "SVM-xDAWN",
        "RandomForest-xDAWN",
    ]
    for scheme in ["within_subject", "cross_subject"]
    for metric in ["balanced_accuracy", "roc_auc"]
}

actual = set(df[keys].itertuples(index=False, name=None))

if len(df) != 16 or df.duplicated(keys).any() or actual != expected:
    raise ValueError(
        "Cần đúng 16 phép kiểm định: EEGNet với 4 mô hình, "
        "2 cách đánh giá và 2 chỉ số. Kiểm tra lại các file."
    )

if not pd.to_numeric(df["n_subjects"], errors="raise").eq(42).all():
    raise ValueError("Các bảng chính phải dùng đủ 42 người.")

p = pd.to_numeric(
    df["wilcoxon_p_raw"], errors="raise"
).to_numpy(dtype=float)

if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
    raise ValueError("Có p-value không hợp lệ.")

# Holm: sắp p tăng dần, nhân lần lượt với m, m-1, ..., 1;
# lấy tích lũy lớn nhất để bảo đảm p hiệu chỉnh không giảm.
m = len(p)
order = np.argsort(p)
adjusted_sorted = np.minimum(
    1.0,
    np.maximum.accumulate(
        (m - np.arange(m)) * p[order]
    ),
)

adjusted = np.empty(m, dtype=float)
adjusted[order] = adjusted_sorted

df["wilcoxon_p_holm"] = adjusted
df["significant_holm_005"] = adjusted < 0.05
df["correction_method"] = "Holm"
df["correction_family_size"] = m

output = Path(
    "results/evaluation_summary/model_comparison_holm.csv"
)
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print(
    df[
        [
            "scheme",
            "metric",
            "model_b",
            "wilcoxon_p_raw",
            "wilcoxon_p_holm",
            "significant_holm_005",
        ]
    ].to_string(index=False)
)

print(f"\nĐã lưu: {output}")