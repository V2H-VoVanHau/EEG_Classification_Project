"""Ba thí nghiệm kiểm tra yếu tố gây nhiễu thực nghiệm (Confounds / RQ3 - TV5).

Kiểm chứng xem mô hình phân loại dựa vào sóng chú ý P3b (300–600 ms tại vùng đỉnh)
hay đang 'ăn gian' nhờ các biến gây nhiễu ngoài sự chú ý:
1. Confound 1 — Phản ứng vận động (bấm phím tay phải):
   - 1A (`CONF1A_OCCLUDE_MOTOR_C3`): Che khuất (occlusion) cụm kênh vận động quanh C3.
   - 1B (`CONF1B_PRE_300MS_ONLY`): Chỉ dùng dữ liệu trước 300 ms (trước cửa sổ P3b & bấm phím).
   - Đối chứng P3b (`CONF1C_P3B_300_600MS`): Chỉ lấy cửa sổ P3b (300–600 ms).
2. Confound 2 — Khác biệt thị giác vật lý sớm (1.22° vs 1.07°):
   - (`CONF2_EARLY_VISUAL_OCCIPITAL`): Chỉ dùng các kênh vùng chẩm (O1, O2, Oz, POz...) trong 80–200 ms.
3. Confound 3 — Tần suất / Độ hiếm (~12%):
   - (`CONF3_TARGET_VS_DISTRACTOR`): Phân loại trực tiếp Target (S6) vs. Distractor (S7) (cùng độ hiếm ~12%).

Xuất ra:
- `results/predictions_tv5_confounds.csv` (đúng hợp đồng cột của `evaluate.py` trên tập test `splits/folds.json`).
- `results/confounds_summary_<data_version>.csv` (bảng tổng hợp AUC & Balanced Accuracy của cả 3 thí nghiệm).
- `figures/fig_confounds_analysis.png` & `.pdf` (biểu đồ so sánh trực quan 3 thí nghiệm Confound).

Dùng:
    python scripts/06_confounds.py --data-version v1
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eegoddball import figstyle
from eegoddball.config import (
    DERIVATIVES_DIR,
    FIGURES_DIR,
    FOLDS_PATH,
    RESULTS_DIR,
    SAMPLE_SUBJECTS,
    SEED,
    get_folds_hash,
)
from eegoddball.evaluate import (
    REQUIRED_COLUMNS,
    calculate_metrics,
    compare_models,
    summarize_by_subject,
    validate_predictions,
)

# Cụm kênh vỏ não vận động bán cầu trái (điều khiển tay phải bấm phím)
MOTOR_C3_CHANNELS = ["C3", "C1", "C5", "FC3", "FC1", "FC5", "CP3", "CP1", "CP5", "Cz"]

# Cụm kênh vùng chẩm thị giác sớm
OCCIPITAL_CHANNELS = ["O1", "O2", "Oz", "POz", "PO3", "PO4", "PO7", "PO8", "PO9", "PO10"]


def extract_spatiotemporal_features(
    epochs: mne.Epochs,
    tmin: float = 0.0,
    tmax: float = 0.8,
    include_channels: list[str] | None = None,
    exclude_channels: list[str] | None = None,
    n_time_bins: int = 16,
) -> np.ndarray:
    """Trích xuất đặc trưng trung bình theo các bin thời gian trên tập kênh được chọn."""
    ep_crop = epochs.copy().crop(tmin=tmin, tmax=tmax)
    ch_names = ep_crop.ch_names

    if include_channels is not None:
        valid_ch = [c for c in include_channels if c in ch_names]
        if valid_ch:
            ep_crop.pick(valid_ch)
    elif exclude_channels is not None:
        keep_ch = [c for c in ch_names if c not in exclude_channels]
        ep_crop.pick(keep_ch)

    data = ep_crop.get_data(copy=True)  # (n_trials, n_ch, n_times)
    n_trials, n_ch, n_times = data.shape
    bins = np.array_split(data, min(n_time_bins, n_times), axis=2)
    binned = np.stack([b.mean(axis=2) for b in bins], axis=2)
    return binned.reshape(n_trials, -1)


def build_classifier():
    """Bộ phân loại tuyến tính chuẩn hóa dùng chung cho các phép thử Confound."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED),
    )


def run_confound_experiments(subjects: list[str], data_version: str = "v0"):
    """Chạy 3 thí nghiệm Confound theo đúng các fold trong splits/folds.json."""
    folds = json.loads(Path(FOLDS_PATH).read_text(encoding="utf-8"))
    folds_hash = get_folds_hash()
    ver_dir = Path(DERIVATIVES_DIR) / data_version

    # Định nghĩa các cấu hình thí nghiệm Confound cho bài toán Standard (0) vs Target (1)
    configs = [
        {
            "model_name": "CONF0_FULL_BASELINE",
            "label": "Baseline: Full Scalp (0–800 ms)",
            "tmin": 0.0,
            "tmax": 0.8,
            "include_channels": None,
            "exclude_channels": None,
        },
        {
            "model_name": "CONF1A_OCCLUDE_MOTOR_C3",
            "label": "Confound 1A: Motor C3 Occluded (0–800 ms)",
            "tmin": 0.0,
            "tmax": 0.8,
            "include_channels": None,
            "exclude_channels": MOTOR_C3_CHANNELS,
        },
        {
            "model_name": "CONF1B_PRE_300MS_ONLY",
            "label": "Confound 1B: Pre-P3b / Pre-Motor (0–300 ms)",
            "tmin": 0.0,
            "tmax": 0.3,
            "include_channels": None,
            "exclude_channels": None,
        },
        {
            "model_name": "CONF1C_P3B_WINDOW_ONLY",
            "label": "P3b Core Window Only (300–600 ms, No Motor C3)",
            "tmin": 0.3,
            "tmax": 0.6,
            "include_channels": None,
            "exclude_channels": MOTOR_C3_CHANNELS,
        },
        {
            "model_name": "CONF2_EARLY_VISUAL_OCCIPITAL",
            "label": "Confound 2: Early Visual Occipital O1/O2/POz (80–200 ms)",
            "tmin": 0.08,
            "tmax": 0.20,
            "include_channels": OCCIPITAL_CHANNELS,
            "exclude_channels": None,
        },
    ]

    # Đọc từng đối tượng 1 lần duy nhất và trích xuất sẵn đặc trưng cho mọi cấu hình (tiết kiệm 95% RAM)
    print(f"Đang trích xuất đặc trưng không-thời gian cho {len(subjects)} đối tượng ({data_version})...")
    features_by_cfg = {cfg["model_name"]: {} for cfg in configs}
    c3_sub_data = {}
    c4_sub_data = {}

    for sub in subjects:
        path = ver_dir / f"sub-{sub}_task-oddball-epo.fif"
        if not path.exists():
            raise FileNotFoundError(f"Chưa có file {path}")
        ep = mne.read_epochs(path, preload=True, verbose=False)
        md = ep.metadata

        # 1. Standard vs Target cho 5 cấu hình
        mask_bin = md["condition"].isin(["standard", "target"]).to_numpy()
        ep_bin = ep[np.flatnonzero(mask_bin)]
        y_bin = (ep_bin.metadata["condition"].to_numpy() == "target").astype(int)
        tids_bin = ep_bin.metadata["trial_id"].to_numpy(dtype=int)

        for cfg in configs:
            X_sub = extract_spatiotemporal_features(
                ep_bin,
                tmin=cfg["tmin"],
                tmax=cfg["tmax"],
                include_channels=cfg["include_channels"],
                exclude_channels=cfg["exclude_channels"],
            )
            features_by_cfg[cfg["model_name"]][sub] = (X_sub, y_bin, tids_bin)

        # 2. Target vs Distractor cho Confound 3
        mask_rare = md["condition"].isin(["distractor", "target"]).to_numpy()
        ep_rare = ep[np.flatnonzero(mask_rare)]
        X_rare = extract_spatiotemporal_features(ep_rare, tmin=0.0, tmax=0.8)
        y_rare = (ep_rare.metadata["condition"].to_numpy() == "target").astype(int)
        c3_sub_data[sub] = (X_rare, y_rare)

        # 3. Distractor vs Standard cho Confound 4 (CẢ 2 LỚP ĐỀU 0% BẤM NÚT, n_resp == 0)
        mask_nomotor = md["condition"].isin(["standard", "distractor"]).to_numpy()
        ep_nomotor = ep[np.flatnonzero(mask_nomotor)]
        X_nomotor = extract_spatiotemporal_features(ep_nomotor, tmin=0.0, tmax=0.8)
        y_nomotor = (ep_nomotor.metadata["condition"].to_numpy() == "distractor").astype(int)
        c4_sub_data[sub] = (X_nomotor, y_nomotor)
        del ep, ep_bin, ep_rare, ep_nomotor

    prediction_rows = []
    summary_records = []

    for cfg in configs:
        model_name = cfg["model_name"]
        print(f"\nĐang chạy cấu hình: {model_name} ({cfg['label']})...")
        sub_data = features_by_cfg[model_name]

        # 1. Đánh giá Within-Subject theo đúng splits/folds.json
        within_aucs = []
        within_baccs = []
        for sub in subjects:
            X_sub, y_sub, trial_ids = sub_data[sub]
            sub_folds = folds["within_subject"][sub]
            for fold_name, fold_info in sub_folds.items():
                test_ids = set(fold_info["test_trial_ids"])
                is_test = np.array([tid in test_ids for tid in trial_ids], dtype=bool)
                train_idx = np.flatnonzero(~is_test)
                test_idx = np.flatnonzero(is_test)

                clf = build_classifier()
                clf.fit(X_sub[train_idx], y_sub[train_idx])
                y_score = clf.predict_proba(X_sub[test_idx])[:, 1]
                y_pred = (y_score >= 0.5).astype(int)

                within_aucs.append(roc_auc_score(y_sub[test_idx], y_score))
                within_baccs.append(balanced_accuracy_score(y_sub[test_idx], y_pred))

                for tid, yt, ys in zip(trial_ids[test_idx], y_sub[test_idx], y_score):
                    prediction_rows.append({
                        "scheme": "within_subject",
                        "subject": sub,
                        "fold": fold_name,
                        "model": model_name,
                        "seed": SEED,
                        "trial_id": int(tid),
                        "y_true": int(yt),
                        "y_score": float(ys),
                        "data_version": data_version,
                        "folds_hash": folds_hash,
                    })

        # 2. Đánh giá Cross-Subject theo đúng splits/folds.json
        cross_aucs = []
        cross_baccs = []
        for fold_name, fold_info in folds["cross_subject"].items():
            test_subs = [s for s in fold_info["test_subjects"] if s in subjects]
            train_subs = [s for s in subjects if s not in test_subs]
            if not test_subs or not train_subs:
                continue

            X_train = np.concatenate([sub_data[s][0] for s in train_subs], axis=0)
            y_train = np.concatenate([sub_data[s][1] for s in train_subs], axis=0)

            clf = build_classifier()
            clf.fit(X_train, y_train)

            for sub in test_subs:
                X_te, y_te, tids_te = sub_data[sub]
                y_score = clf.predict_proba(X_te)[:, 1]
                y_pred = (y_score >= 0.5).astype(int)
                cross_aucs.append(roc_auc_score(y_te, y_score))
                cross_baccs.append(balanced_accuracy_score(y_te, y_pred))

                for tid, yt, ys in zip(tids_te, y_te, y_score):
                    prediction_rows.append({
                        "scheme": "cross_subject",
                        "subject": sub,
                        "fold": fold_name,
                        "model": model_name,
                        "seed": SEED,
                        "trial_id": int(tid),
                        "y_true": int(yt),
                        "y_score": float(ys),
                        "data_version": data_version,
                        "folds_hash": folds_hash,
                    })

        w_auc_mean, w_auc_std = float(np.mean(within_aucs)), float(np.std(within_aucs))
        c_auc_mean, c_auc_std = float(np.mean(cross_aucs)), float(np.std(cross_aucs))
        print(f"  -> Within-Subject AUC: {w_auc_mean:.4f} ± {w_auc_std:.4f} | Cross-Subject AUC: {c_auc_mean:.4f} ± {c_auc_std:.4f}")

        summary_records.append({
            "model": model_name,
            "description": cfg["label"],
            "within_auc_mean": w_auc_mean,
            "within_auc_std": w_auc_std,
            "within_bacc_mean": float(np.mean(within_baccs)),
            "cross_auc_mean": c_auc_mean,
            "cross_auc_std": c_auc_std,
            "cross_bacc_mean": float(np.mean(cross_baccs)),
        })

    # ==========================================================================
    # CONFOUND 3: TẦN SUẤT / ĐỘ HIẾM — PHÂN LOẠI TARGET (S6) VS. DISTRACTOR (S7)
    # ==========================================================================
    print("\nĐang chạy Confound 3: Target (S6, ~12%) vs. Distractor (S7, ~12%)...")
    c3_within_aucs, c3_within_baccs = [], []
    c3_cross_aucs, c3_cross_baccs = [], []
    for sub in subjects:
        X_sub, y_sub = c3_sub_data[sub]

        counts = np.bincount(y_sub, minlength=2)
        if counts.min() < 5:
            print(f"  [Confound 3] sub-{sub} chỉ có {counts[0]} distractor / {counts[1]} target (<5 mẫu) -> bỏ qua Within CV của người này.")
            continue

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr_idx, te_idx in skf.split(X_sub, y_sub):
            clf = build_classifier()
            clf.fit(X_sub[tr_idx], y_sub[tr_idx])
            y_score = clf.predict_proba(X_sub[te_idx])[:, 1]
            y_pred = (y_score >= 0.5).astype(int)
            c3_within_aucs.append(roc_auc_score(y_sub[te_idx], y_score))
            c3_within_baccs.append(balanced_accuracy_score(y_sub[te_idx], y_pred))

    for fold_name, fold_info in folds["cross_subject"].items():
        test_subs = [s for s in fold_info["test_subjects"] if s in subjects]
        train_subs = [s for s in subjects if s not in test_subs]
        if not test_subs or not train_subs:
            continue
        X_tr = np.concatenate([c3_sub_data[s][0] for s in train_subs], axis=0)
        y_tr = np.concatenate([c3_sub_data[s][1] for s in train_subs], axis=0)
        clf = build_classifier()
        clf.fit(X_tr, y_tr)
        for sub in test_subs:
            X_te, y_te = c3_sub_data[sub]
            if len(np.unique(y_te)) < 2:
                continue
            y_score = clf.predict_proba(X_te)[:, 1]
            y_pred = (y_score >= 0.5).astype(int)
            c3_cross_aucs.append(roc_auc_score(y_te, y_score))
            c3_cross_baccs.append(balanced_accuracy_score(y_te, y_pred))

    c3_w_mean, c3_w_std = float(np.mean(c3_within_aucs)), float(np.std(c3_within_aucs))
    c3_c_mean, c3_c_std = float(np.mean(c3_cross_aucs)), float(np.std(c3_cross_aucs))
    print(f"  -> Confound 3 (Target vs. Distractor) Within AUC: {c3_w_mean:.4f} ± {c3_w_std:.4f} | Cross AUC: {c3_c_mean:.4f} ± {c3_c_std:.4f}")

    summary_records.append({
        "model": "CONF3_TARGET_VS_DISTRACTOR",
        "description": "Confound 3: Rarity Control — Target (S6) vs. Distractor (S7)",
        "within_auc_mean": c3_w_mean,
        "within_auc_std": c3_w_std,
        "within_bacc_mean": float(np.mean(c3_within_baccs)),
        "cross_auc_mean": c3_c_mean,
        "cross_auc_std": c3_c_std,
        "cross_bacc_mean": float(np.mean(c3_cross_baccs)),
    })

    # ==========================================================================
    # CONFOUND 4: ZERO-MOTOR CONTROL — DISTRACTOR (S7, NO PRESS) VS. STANDARD (S5, NO PRESS)
    # ==========================================================================
    print("\nĐang chạy Confound 4 (Zero-Motor): Distractor (S7, 0 bấm phím) vs. Standard (S5, 0 bấm phím)...")
    c4_within_aucs, c4_within_baccs = [], []
    c4_cross_aucs, c4_cross_baccs = [], []

    for sub in subjects:
        X_sub, y_sub = c4_sub_data[sub]
        counts = np.bincount(y_sub, minlength=2)
        if counts.min() < 5:
            print(f"  [Confound 4] sub-{sub} chỉ có {counts[1]} distractor (<5 mẫu) -> bỏ qua Within CV.")
            continue
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr_idx, te_idx in skf.split(X_sub, y_sub):
            clf = build_classifier()
            clf.fit(X_sub[tr_idx], y_sub[tr_idx])
            y_score = clf.predict_proba(X_sub[te_idx])[:, 1]
            y_pred = (y_score >= 0.5).astype(int)
            c4_within_aucs.append(roc_auc_score(y_sub[te_idx], y_score))
            c4_within_baccs.append(balanced_accuracy_score(y_sub[te_idx], y_pred))

    for fold_name, fold_info in folds["cross_subject"].items():
        test_subs = [s for s in fold_info["test_subjects"] if s in subjects]
        train_subs = [s for s in subjects if s not in test_subs]
        if not test_subs or not train_subs:
            continue
        X_tr = np.concatenate([c4_sub_data[s][0] for s in train_subs], axis=0)
        y_tr = np.concatenate([c4_sub_data[s][1] for s in train_subs], axis=0)
        clf = build_classifier()
        clf.fit(X_tr, y_tr)
        for sub in test_subs:
            X_te, y_te = c4_sub_data[sub]
            if len(np.unique(y_te)) < 2:
                continue
            y_score = clf.predict_proba(X_te)[:, 1]
            y_pred = (y_score >= 0.5).astype(int)
            c4_cross_aucs.append(roc_auc_score(y_te, y_score))
            c4_cross_baccs.append(balanced_accuracy_score(y_te, y_pred))

    c4_w_mean, c4_w_std = float(np.mean(c4_within_aucs)), float(np.std(c4_within_aucs))
    c4_c_mean, c4_c_std = float(np.mean(c4_cross_aucs)), float(np.std(c4_cross_aucs))
    print(f"  -> Confound 4 (Distractor vs. Standard, 0% motor) Within AUC: {c4_w_mean:.4f} ± {c4_w_std:.4f} | Cross AUC: {c4_c_mean:.4f} ± {c4_c_std:.4f}")

    summary_records.append({
        "model": "CONF4_DISTRACTOR_VS_STANDARD",
        "description": "Confound 4: Zero-Motor Control — Distractor (S7) vs. Standard (S5)",
        "within_auc_mean": c4_w_mean,
        "within_auc_std": c4_w_std,
        "within_bacc_mean": float(np.mean(c4_within_baccs)),
        "cross_auc_mean": c4_c_mean,
        "cross_auc_std": c4_c_std,
        "cross_bacc_mean": float(np.mean(c4_cross_baccs)),
    })

    # Lưu và kiểm tra file dự đoán theo đúng hợp đồng của TV1 (`evaluate.py`)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pred_df = pd.DataFrame(prediction_rows)[REQUIRED_COLUMNS]
    pred_path = Path(RESULTS_DIR) / "predictions_tv5_confounds.csv"
    pred_df.to_csv(pred_path, index=False)

    # Tự kiểm tra hợp đồng dữ liệu với validate_predictions của TV1
    validate_predictions(pred_df.copy(), source=str(pred_path))
    print(f"\n[Hợp đồng dự đoán OK] Đã lưu và xác thực: {pred_path} ({len(pred_df)} dòng)")

    # Chạy kiểm định thống kê chính thức (Wilcoxon + 95% Bootstrap CI + Sign-flip) qua evaluate.py của TV1
    stats_all = None
    if len(subjects) >= 2:
        metrics_df, _ = calculate_metrics(pred_df.copy())
        _, by_subject = summarize_by_subject(metrics_df)
        stat_dfs = []
        for comp_model in [
            "CONF1A_OCCLUDE_MOTOR_C3",
            "CONF1B_PRE_300MS_ONLY",
            "CONF1C_P3B_WINDOW_ONLY",
            "CONF2_EARLY_VISUAL_OCCIPITAL",
        ]:
            stat_dfs.append(compare_models(by_subject, "CONF0_FULL_BASELINE", comp_model))
        stats_all = pd.concat(stat_dfs, ignore_index=True)
        stats_path = Path(RESULTS_DIR) / f"confounds_stats_{data_version}.csv"
        stats_all.to_csv(stats_path, index=False)
        print(f"Đã lưu bảng kiểm định thống kê (Wilcoxon & 95% Bootstrap CI) tại: {stats_path}")
        for _, r in stats_all[stats_all["metric"] == "roc_auc"].iterrows():
            print(
                f"  [Stats {r['scheme']}] {r['model_a']} vs {r['model_b']}: "
                f"diff = {r['mean_difference_a_minus_b']:+.4f} "
                f"[{r['bootstrap_ci95_low']:+.4f}, {r['bootstrap_ci95_high']:+.4f}] "
                f"(Wilcoxon p = {r['wilcoxon_p_raw']:.4g})"
            )

    summary_df = pd.DataFrame(summary_records)
    summary_path = Path(RESULTS_DIR) / f"confounds_summary_{data_version}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Đã lưu bảng tóm tắt Confound tại: {summary_path}")

    # Vẽ biểu đồ trực quan hóa tổng hợp và hình chuyên sâu Confound 4
    plot_confounds_summary(summary_df, stats_df=stats_all)
    if len(subjects) >= 5:
        run_and_plot_confound4_zero_motor(subjects, data_version=data_version, summary_df=summary_df)
    return summary_df


def plot_confounds_summary(summary_df: pd.DataFrame, stats_df: pd.DataFrame | None = None):
    """Vẽ biểu đồ cột ngang so sánh ROC AUC của Baseline và các thí nghiệm Confound."""
    figstyle.apply()
    fig, ax = plt.subplots(figsize=(9.6, 6.2))

    y_pos = np.arange(len(summary_df))
    height = 0.36

    w_means = summary_df["within_auc_mean"].to_numpy(dtype=float)
    w_stds = np.nan_to_num(summary_df["within_auc_std"].to_numpy(dtype=float), nan=0.0)
    w_low = np.minimum(w_stds, np.maximum(w_means, 0.0))
    w_high = np.minimum(w_stds, np.maximum(1.0 - w_means, 0.0))

    c_means = summary_df["cross_auc_mean"].to_numpy(dtype=float)
    c_stds = np.nan_to_num(summary_df["cross_auc_std"].to_numpy(dtype=float), nan=0.0)
    c_low = np.minimum(c_stds, np.maximum(c_means, 0.0))
    c_high = np.minimum(c_stds, np.maximum(1.0 - c_means, 0.0))

    bars1 = ax.barh(
        y_pos - height / 2,
        w_means,
        xerr=np.vstack([w_low, w_high]),
        height=height,
        color=figstyle.COLORS["target"],
        alpha=0.88,
        label="Within-Subject (5-Fold CV)",
        capsize=3,
        zorder=2,
    )
    bars2 = ax.barh(
        y_pos + height / 2,
        c_means,
        xerr=np.vstack([c_low, c_high]),
        height=height,
        color=figstyle.COLORS["distractor"],
        alpha=0.88,
        label="Cross-Subject (LOSO/KFold)",
        capsize=3,
        zorder=2,
    )

    ax.axvline(0.5, color=figstyle.COLORS["baseline"], ls="--", lw=1.1, label="Chance (AUC = 0.50)", zorder=1)
    ax.axvline(1.0, color="#aaaaaa", ls=":", lw=0.9, zorder=1)

    short_labels = {
        "CONF0_FULL_BASELINE": "Baseline: Full Scalp\n(0–800 ms)",
        "CONF1A_OCCLUDE_MOTOR_C3": "Motor C3 Occluded\n(0–800 ms)",
        "CONF1B_PRE_300MS_ONLY": "Pre-P3b / Pre-Motor\n(0–300 ms)",
        "CONF1C_P3B_WINDOW_ONLY": "P3b Core (No C3)\n(300–600 ms)",
        "CONF2_EARLY_VISUAL_OCCIPITAL": "Early Visual (O1/O2)\n(80–200 ms)",
        "CONF3_TARGET_VS_DISTRACTOR": "Rarity Control\n(Target vs. Distractor)",
        "CONF4_DISTRACTOR_VS_STANDARD": "Zero-Motor Control\n(Distractor vs. Standard)",
    }

    y_labels = [short_labels.get(str(row["model"]), str(row["description"])) for _, row in summary_df.iterrows()]

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlabel(figstyle.LABELS["auc"])
    ax.set_xlim(0.40, 1.09)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    # Đặt chú thích phía trên trục để không che lấp dòng Confound 4 và giá trị số
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=9.0,
    )
    fig.suptitle(
        "Confound Analysis",
        fontsize=15.0,
        fontweight="bold",
        x=0.5,
        y=0.945,
    )

    for bar, err_hi in zip(bars1, w_high):
        w = bar.get_width()
        x_txt = w + float(err_hi) + 0.010
        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#8c2d04",
        )
    for bar, err_hi in zip(bars2, c_high):
        w = bar.get_width()
        x_txt = w + float(err_hi) + 0.010
        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#045a8d",
        )

    fig.subplots_adjust(top=0.85, bottom=0.11, left=0.23, right=0.95)
    figstyle.save(fig, "fig_confounds_analysis", folder=FIGURES_DIR, save_pdf=True, close=True)


def _load_interpolated_bads(sub: str, data_version: str) -> list[str]:
    qc_path = Path(DERIVATIVES_DIR) / data_version / "qc" / f"sub-{sub}_qc.json"
    if not qc_path.exists():
        return []
    try:
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        bads = qc.get("bads", [])
        return list(bads.keys()) if isinstance(bads, dict) else list(bads)
    except Exception:
        return []


def run_and_plot_confound4_zero_motor(
    subjects: list[str],
    data_version: str = "v1",
    summary_df: pd.DataFrame | None = None,
):
    """Phân tích & vẽ hình chuyên sâu Confound 4 (Zero-Motor: Distractor S7 vs. Standard S5)."""
    ver_dir = Path(DERIVATIVES_DIR) / data_version
    cache_dir = Path(DERIVATIVES_DIR) / "cache"
    cache_path = cache_dir / f"confound4_zero_motor_{data_version}.npz"
    csv_path = Path(RESULTS_DIR) / f"confound4_time_resolved_{data_version}.csv"

    ref_info = None
    first_ep_path = None
    for sub in subjects:
        cand = ver_dir / f"sub-{sub}_task-oddball-epo.fif"
        if cand.exists():
            first_ep_path = cand
            break
    if first_ep_path is None:
        raise FileNotFoundError(f"Không tìm thấy epoch trong {ver_dir}")

    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=False)
        times = c["times"]
        auc_mean = c["auc_mean"]
        auc_std = c["auc_std"]
        erp_std_pz = c["erp_std_pz"]
        erp_dist_pz = c["erp_dist_pz"]
        erp_diff_pz = c["erp_diff_pz"]
        diff_map_uV = c["diff_map_uV"]
        n_subs_used = int(c["n_subjects"])
        ep0 = mne.read_epochs(first_ep_path, preload=False, verbose=False)
        ref_info = ep0.info.copy()
        del ep0
        print(f"  -> Đã nạp nhanh dữ liệu Confound 4 từ cache: {cache_path}")
    else:
        print(f"\nĐang tính Time-Resolved Decoding & Topomap cho Confound 4 (Zero-Motor, {data_version})...")
        all_aucs = []
        std_pz_list, dist_pz_list, diff_127_list = [], [], []
        times = None
        ch_names = None

        for sub in subjects:
            ep_path = ver_dir / f"sub-{sub}_task-oddball-epo.fif"
            if not ep_path.exists():
                continue
            ep = mne.read_epochs(ep_path, preload=True, verbose=False)
            md = ep.metadata
            mask = md["condition"].isin(["standard", "distractor"]).to_numpy()
            ep_nm = ep[np.flatnonzero(mask)]
            y_nm = (ep_nm.metadata["condition"].to_numpy() == "distractor").astype(int)
            counts = np.bincount(y_nm, minlength=2)
            if counts.min() < 5:
                print(f"  [Confound 4 Plot] sub-{sub} chỉ có {counts[1]} distractor (<5) -> bỏ qua.")
                del ep, ep_nm
                continue

            if ref_info is None:
                ref_info = ep_nm.info.copy()
                times = ep_nm.times.copy()
                ch_names = list(ep_nm.ch_names)

            X_full = ep_nm.get_data(copy=True)
            X_decim = X_full[:, :, ::4]
            t_decim = times[::4]
            base_clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=200, class_weight="balanced", random_state=SEED),
            )
            decod = SlidingEstimator(base_clf, n_jobs=-1, scoring="roc_auc", verbose=False)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            scores = cross_val_multiscore(decod, X_decim, y_nm, cv=cv, n_jobs=1)
            auc_sub = np.interp(times, t_decim, scores.mean(axis=0))
            all_aucs.append(auc_sub)

            pz_idx = ch_names.index("Pz") if "Pz" in ch_names else 0
            ev_std = X_full[y_nm == 0].mean(axis=0) * 1e6
            ev_dist = X_full[y_nm == 1].mean(axis=0) * 1e6
            diff_sub = ev_dist - ev_std

            std_pz_list.append(ev_std[pz_idx])
            dist_pz_list.append(ev_dist[pz_idx])

            bads = _load_interpolated_bads(sub, data_version)
            if bads:
                diff_sub = diff_sub.astype(np.float64, copy=True)
                for b in bads:
                    if b in ch_names:
                        diff_sub[ch_names.index(b), :] = np.nan
            diff_127_list.append(diff_sub)
            print(f"  * Conf4 Time-Resolved sub-{sub}: Peak AUC = {auc_sub.max():.4f} @ {times[int(np.argmax(auc_sub))]*1000:.0f} ms")
            del ep, ep_nm, X_full, X_decim

        aucs_arr = np.asarray(all_aucs)
        auc_mean = aucs_arr.mean(axis=0)
        auc_std = aucs_arr.std(axis=0)
        erp_std_pz = np.mean(std_pz_list, axis=0)
        erp_dist_pz = np.mean(dist_pz_list, axis=0)
        erp_diff_pz = erp_dist_pz - erp_std_pz
        diff_map_uV = np.nan_to_num(np.nanmean(diff_127_list, axis=0), nan=0.0)
        n_subs_used = len(all_aucs)

        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            times=times,
            auc_mean=auc_mean,
            auc_std=auc_std,
            erp_std_pz=erp_std_pz,
            erp_dist_pz=erp_dist_pz,
            erp_diff_pz=erp_diff_pz,
            diff_map_uV=diff_map_uV,
            n_subjects=np.array(n_subs_used),
        )
        pd.DataFrame({
            "time_s": times,
            "auc_mean": auc_mean,
            "auc_std": auc_std,
            "erp_standard_pz_uV": erp_std_pz,
            "erp_distractor_pz_uV": erp_dist_pz,
            "erp_diff_pz_uV": erp_diff_pz,
        }).to_csv(csv_path, index=False)
        print(f"  -> Đã lưu bảng Confound 4 time-resolved tại: {csv_path}")

    # Chuẩn bị Topomap hợp lệ (350–550 ms)
    evoked_diff = mne.EvokedArray(diff_map_uV.copy(), ref_info.copy(), tmin=float(times[0]), verbose=False)
    valid_chs = [
        ch["ch_name"]
        for ch in evoked_diff.info["chs"]
        if ch["loc"][:3] is not None and np.isfinite(ch["loc"][:3]).all() and np.any(ch["loc"][:3] != 0)
    ]
    if len(valid_chs) < max(3, len(evoked_diff.ch_names) // 2):
        evoked_diff.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore", verbose=False)
        valid_chs = [
            ch["ch_name"]
            for ch in evoked_diff.info["chs"]
            if ch["loc"][:3] is not None and np.isfinite(ch["loc"][:3]).all() and np.any(ch["loc"][:3] != 0)
        ]
    if valid_chs:
        evoked_diff.pick(valid_chs)

    figstyle.apply()
    fig = plt.figure(figsize=(11.2, 4.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.36)
    ax1 = fig.add_subplot(gs[0, 0])
    ax_topo = fig.add_subplot(gs[0, 1])

    # Panel A: Time-Resolved AUC + ERP tại Pz (Distractor vs Standard, 0% bấm phím)
    l1 = ax1.plot(times, erp_std_pz, color=figstyle.COLORS["standard"], lw=1.6, label="Standard ERP (Pz)")
    l2 = ax1.plot(times, erp_dist_pz, color=figstyle.COLORS["distractor"], lw=2.0, label="Distractor ERP (Pz)")
    l3 = ax1.plot(times, erp_diff_pz, color=figstyle.COLORS["difference"], ls="--", lw=1.5, label="Diff (Dist − Std)")
    ax1.axvline(0.0, color=figstyle.COLORS["baseline"], lw=1.0, ls="-", alpha=0.7)
    ax1.axvspan(0.30, 0.60, color=figstyle.COLORS["distractor"], alpha=0.09, label="300–600 ms Window")
    ax1.set_xlim(float(times[0]), float(times[-1]))
    ax1.set_xlabel(figstyle.LABELS["time"])
    ax1.set_ylabel("ERP Amplitude at Pz (µV)", color="#333333")

    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    l4 = ax2.plot(times, auc_mean, color=figstyle.COLORS["auc"], lw=2.4, label="Zero-Motor Decoding AUC")
    ax2.fill_between(
        times,
        np.maximum(0.0, auc_mean - auc_std),
        np.minimum(1.0, auc_mean + auc_std),
        color=figstyle.COLORS["auc"],
        alpha=0.18,
    )
    ax2.axhline(0.5, color="#666666", ls=":", lw=1.0)
    ax2.set_ylim(0.42, 1.00)
    ax2.set_ylabel("ROC-AUC (Distractor vs. Standard)", color=figstyle.COLORS["auc"])
    ax2.tick_params(axis="y", labelcolor=figstyle.COLORS["auc"])

    lines = l1 + l2 + l3 + l4
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.6, framealpha=0.92)
    peak_idx = int(np.argmax(auc_mean))
    ax1.set_title(
        f"A. Time-Resolved Decoding (0% Motor, N = {n_subs_used})\n"
        f"Peak AUC = {auc_mean[peak_idx]:.3f} at {times[peak_idx]*1000:.0f} ms",
        fontsize=10.2,
        fontweight="bold",
    )

    # Panel B: Scalp Topography Distractor - Standard (350-550 ms)
    t_mask = (evoked_diff.times >= 0.35) & (evoked_diff.times <= 0.55)
    topo_vec = evoked_diff.data[:, t_mask].mean(axis=1)
    vlim = float(max(np.max(np.abs(topo_vec)), 1e-3))
    im_topo, _ = mne.viz.plot_topomap(
        topo_vec, evoked_diff.info, axes=ax_topo, show=False,
        vlim=(-vlim, vlim), cmap="RdBu_r", contours=4,
    )
    cbar = fig.colorbar(im_topo, ax=ax_topo, orientation="horizontal", fraction=0.06, pad=0.06)
    cbar.set_label("Distractor − Standard (µV)", fontsize=8.5)
    ax_topo.set_title(
        "B. Scalp Topography (350–550 ms)\nDistractor − Standard (0% Motor)",
        fontsize=10.2,
        fontweight="bold",
    )

    fig.suptitle(
        "Confound 4 (Zero-Motor Control): Distractor (S7) vs. Standard (S5) Decoding with 0% Button Presses",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.07, right=0.96)
    figstyle.save(fig, "fig_confound4_zero_motor", folder=FIGURES_DIR, save_pdf=True, close=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-version", default="v1", choices=["v0", "v1"], help="Phiên bản dữ liệu (v0 hoặc v1)")
    parser.add_argument("--subjects", nargs="+", default=None, help="Danh sách đối tượng (mặc định: tự động theo data-version)")
    parser.add_argument("--only-plots", action="store_true", help="Chỉ vẽ lại fig_confounds_analysis & fig_confound4_zero_motor từ CSV/cache")
    args = parser.parse_args()

    if args.subjects is None:
        if args.data_version == "v0":
            args.subjects = SAMPLE_SUBJECTS
        else:
            ver_dir = Path(DERIVATIVES_DIR) / args.data_version
            found = sorted(
                p.name.split("_")[0].replace("sub-", "")
                for p in ver_dir.glob("sub-*_task-oddball-epo.fif")
            )
            args.subjects = found if found else SAMPLE_SUBJECTS

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    print("=" * 70)
    print("TV5 PIPELINE: KIỂM TRA YẾU TỐ GÂY NHIỄU (CONFOUNDS & ZERO-MOTOR)")
    print("=" * 70)

    if args.only_plots:
        summary_path = Path(RESULTS_DIR) / f"confounds_summary_{args.data_version}.csv"
        stats_path = Path(RESULTS_DIR) / f"confounds_stats_{args.data_version}.csv"
        summary_df = pd.read_csv(summary_path)
        stats_df = pd.read_csv(stats_path) if stats_path.exists() else None
        plot_confounds_summary(summary_df, stats_df=stats_df)
        run_and_plot_confound4_zero_motor(args.subjects, data_version=args.data_version, summary_df=summary_df)
    else:
        run_confound_experiments(args.subjects, data_version=args.data_version)

    print("\n" + "=" * 70)
    print("HOÀN TẤT scripts/06_confounds.py!")
    print("=" * 70)


if __name__ == "__main__":
    main()
