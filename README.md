# EEG Oddball: Single-Trial Classification and Model Interpretation

Single-trial classification of **target vs. standard** stimuli from EEG in a visual three-stimulus oddball task,
comparing classical machine learning (shrinkage LDA, Logistic Regression, SVM, Random Forest on xDAWN-based features)
with deep learning (EEGNet), and checking which EEG activity the models rely on (ERP analysis, explainability, confound controls).

Final project for **AIT3012 — Computational Neuroscience and Its Applications**, Institute of Artificial Intelligence,
VNU University of Engineering and Technology, Hanoi (Group 11).

## Main results

All models were scored by one shared evaluator on the same test trials (42 participants, 22,981 standard and target epochs).
Values are equal-weight means over participants.

| Model | Within-subject bal. acc. | Within-subject ROC-AUC | Cross-subject bal. acc. | Cross-subject ROC-AUC |
| --- | --- | --- | --- | --- |
| LDA-shrink-xDAWN | 0.854 | 0.947 | 0.809 | 0.932 |
| LogReg-xDAWN | 0.869 | 0.958 | 0.792 | 0.920 |
| SVM-xDAWN | 0.844 | 0.956 | 0.746 | 0.907 |
| RandomForest-xDAWN | 0.646 | 0.945 | 0.730 | 0.913 |
| **EEGNet** | **0.918** | **0.965** | **0.897** | **0.968** |

- EEGNet beat every classical baseline in both schemes; all 16 paired Wilcoxon tests stayed significant after Holm correction.
  The gain was largest across participants (+8.8 points balanced accuracy over shrinkage LDA).
- Targets elicited a large P3b at Pz (target − standard 6.46 µV, dz = 2.62, median 50% fractional-area latency 496 ms).
- Time-resolved decoding peaked at 504 ms, and occlusion, Integrated Gradients and Haufe patterns pointed to centro-parietal
  activity at 300–600 ms. Removing the left motor channels did not change linear decoding; button-press activity plays a
  secondary role in EEGNet and cannot be fully excluded with this task design.

The full write-up (LaTeX, Overleaf) is described in [`report/README.md`](report/README.md).

## Dataset

Nencki-Symfonia EEG/ERP dataset, OpenNeuro [ds004621](https://openneuro.org/datasets/ds004621) (version 1.0.3;
Dzianok et al., 2022, *GigaScience* 11, giac015). 42 healthy adults, 127 EEG channels (FCz reference), 1000 Hz,
visual oddball with standard (~76%), target (~12%, right-hand button press) and distractor (~12%) stimuli.

Raw data go in `data/ds004621/` and are **not** committed.

```bash
# needs the AWS CLI (no account required)
python 00_download.py --all          # metadata + oddball recordings of all 42 participants
python 00_download.py                # metadata + 3 sample participants (01, 02, 03)
python 00_download.py --subjects 05 07

# equivalent direct command for the full dataset
aws s3 sync --no-sign-request s3://openneuro.org/ds004621 data/ds004621 \
    --exclude "*" --include "*.json" --include "*.tsv" --include "*task-oddball*"
```

## Installation

```bash
git clone https://github.com/V2H-VoVanHau/EEG_Classification_Project.git
cd EEG_Classification_Project
conda create -n eegproj python=3.11 -y && conda activate eegproj
pip install -r requirements.txt
pip install -e .          # makes `import eegoddball` work from every script
```

Run every command below from the repository root.

## Repository layout

```text
EEG_Classification_Project/
├── src/eegoddball/            shared library (imported, not run)
│   ├── config.py              all parameters: paths, seed, filter band, epoch window, event codes, subjects
│   ├── evaluate.py            central evaluator: validates prediction files, metrics, Wilcoxon, bootstrap, permutation
│   └── figstyle.py            shared figure style (colour-blind-safe palette, 300 dpi export)
├── 00_download.py             download from OpenNeuro (--all for 42 participants)
├── create_v0_data.py          pilot data v0 (filter + epoch only, 3 participants); also used to read stimulus metadata
├── create_folds.py            builds splits/folds.json (run once; committed)
├── scripts/
│   ├── 01_preprocess.py       raw BIDS → cleaned continuous data + per-participant QC record
│   ├── 02_epochs_erp.py       v1 epochs, QC table, ERPs, cluster tests, P3a/P3b measures, Figures 2–5, Table S1
│   ├── 03_ML.ipynb            feature extraction + LDA / LogReg / SVM / RF + feature-domain ablation
│   ├── 05_explain.py          pipeline figure, time-resolved decoding, Haufe patterns, Integrated Gradients, occlusion
│   ├── 06_confounds.py        confound-control experiments (motor channels, time windows, early visual, rarity)
│   └── create_dummy_predictions.py   random predictions to test the evaluator
├── src/05_deep_learning.py    EEGNet training (within / cross subject, 3 seeds) + model hand-over files
├── src/05_learning_curves.py  EEGNet learning-curve figure
├── plot_report_figures.py     report Figures 7–8 from evaluated results
├── splits/folds.json          shared test assignments (by trial_id / by participant) — never edit by hand
├── results/                   prediction files, score tables, ERP and QC numbers (committed)
├── figures/                   report figures (PNG + PDF)
├── notebooks/                 exploration only; not used for reported results
├── reports/                   HTML QC report and QC figures from 02_epochs_erp.py
├── report/  ·  slides/        written report and slides
├── tests/                     pytest suite
├── data/                      raw BIDS data (not committed)
└── derivatives/               v0, v1 epochs, QC files, ICA, ERPs, trained models (not committed)
```

## Reproducing the pipeline

```text
data/ds004621 ─01─▶ derivatives/v1/clean ─02─▶ derivatives/v1/*-epo.fif ─┬─ 03_ML.ipynb ─────▶ results/final_predictions_*.csv ─┐
                                                                           ├─ 05_deep_learning ─▶ results/predictions_tv4.csv ─────┼─▶ evaluate.py ─▶ results/evaluation*/
splits/folds.json (create_folds.py) ───────────────────────────────────────┤                                                       │                 figures/figure_07, 08
                                                                           ├─ 06_confounds ────▶ results/predictions_tv5_confounds.csv
                                                                           └─ 05_explain ──────▶ figures/fig9–12, results/occlusion_*, time_resolved_auc_*
```

### 1. Shared splits

```bash
python create_folds.py            # only if splits/folds.json is missing; --overwrite replaces it
```

`folds.json` holds the 5-fold within-subject test sets (by original `trial_id`) and the 5-fold cross-subject
participant groups (seed 42). Its SHA-256 hash is written into every prediction file and checked by the evaluator,
so it must not be regenerated or reformatted (`.gitattributes` keeps its line endings fixed).

### 2. Preprocessing and ERP analysis

```bash
# pass 1: propose bad channels, gel bridges and ocular ICA components (writes derivatives/v1/qc/sub-XX_qc.json)
python scripts/01_preprocess.py --subjects 01 02 03 ...
# review each sub-XX_qc.json, fill "ica_exclude", set "approved": true, then run again to save the cleaned data
python scripts/01_preprocess.py --subjects 01 02 03 ...

python scripts/02_epochs_erp.py --step epochs  --subjects 01 02 03 ...   # v1 epochs
python scripts/02_epochs_erp.py --step qc        # QC table + reports/qc_report.html
python scripts/02_epochs_erp.py --step evokeds   # per-participant ERPs + grand average
python scripts/02_epochs_erp.py --step cluster   # cluster permutation tests (--n-perm 5000)
python scripts/02_epochs_erp.py --step peaks     # P3a (Fz, 250–400 ms) and P3b (Pz, 300–600 ms)
python scripts/02_epochs_erp.py --step figures   # Figures 2–5
python scripts/02_epochs_erp.py --step table     # Table S1
python scripts/02_epochs_erp.py --step numbers   # results/numbers_for_writing.md (every number with its source file)
```

`01_preprocess.py` and `--step epochs` default to the three sample participants; pass all 42 IDs (01–42) for the full run.
Pipeline: 0.1–40 Hz band-pass → bad-channel and gel-bridge detection → FastICA (30 components, fitted on a 1 Hz high-passed copy)
→ spherical-spline interpolation → average reference → 250 Hz → epochs −0.2 to 0.8 s, correct trials only, 150 µV rejection.
No step uses class labels, so cleaning each recording before fold assignment does not leak test information.

### 3. Models

```bash
# classical ML: run scripts/03_ML.ipynb (set EPOCHS_DIR, FOLDS_JSON_PATH and RESULTS_DIR in its first cells)

# EEGNet (CPU is enough; several hours per scheme)
python src/05_deep_learning.py --scheme both        # within + cross subject, seeds 42 43 44
python src/05_deep_learning.py --scheme within --dry-run   # check folds and output format without torch
python src/05_learning_curves.py                    # figures/learning_curves_eegnet.*
```

Feature standardization, xDAWN and EEGNet channel z-scoring are fitted on the training part of each fold only.

### 4. Evaluation

```bash
python -m eegoddball.evaluate results/predictions_tv4.csv results/normalized/final_predictions_cross_subject_logreg.csv ... \
    --model-a EEGNet --model-b LogReg-xDAWN --output-dir results/evaluation_eegnet_vs_logreg
python plot_report_figures.py --metrics results/evaluation*/metrics_by_subject_seed.csv \
    --predictions results/predictions_tv4.csv --output-dir figures
```

The evaluator rejects a run unless every model was tested on the same `trial_id`s with the same labels, data version and
fold hash. Metrics: balanced accuracy (threshold 0.5) and ROC-AUC, averaged fold → seed → participant.

### 5. Explainability and confounds

```bash
python scripts/05_explain.py   --data-version v1
python scripts/06_confounds.py --data-version v1
```

Both scripts default to the cleaned data (`v1`) used in the report; `--data-version v0` runs them on the pilot data.

### 6. Tests

```bash
pytest
```

## Data contracts

**v1 epochs** — `derivatives/v1/sub-XX_task-oddball-epo.fif` (MNE Epochs): `event_id` standard = 1, target = 2, distractor = 3;
−0.2 to 0.8 s; 250 Hz; volts; average reference; correct trials only. `epochs.metadata` carries `trial_id`, the zero-based index
of the stimulus among the three stimulus types in `events.tsv`. It is assigned at epoching and never renumbered after rejection,
so `folds.json` stays valid.

**Prediction files** — one row per test trial:

```text
scheme, subject, fold, model, seed, trial_id, y_true, y_score, data_version, folds_hash
```

`subject` is a two-digit string (`05`, not `5`); `y_score` is the target probability; `y_true` is 1 for target.

## Key result files

| File | Content |
| --- | --- |
| `results/evaluation*/model_comparison.csv` | paired comparisons: mean difference, bootstrap CI, Wilcoxon and permutation p |
| `results/evaluation*/metrics_by_subject.csv` | participant-level balanced accuracy and ROC-AUC |
| `results/numbers_for_writing.md` | every preprocessing and ERP number used in the report, with its source |
| `results/table_S1_qc.csv` | per-participant QC (interpolated channels, bridges, ICA components, epochs kept) |
| `results/erp_peaks_summary.csv`, `erp_clusters.csv` | P3a/P3b measures and cluster tests |
| `results/confounds_summary_v1.csv` | confound-control AUC and balanced accuracy |
| `results/occlusion_eegnet_v1.csv`, `time_resolved_auc_v1.csv` | occlusion and time-resolved decoding |
| `results/history_tv4.csv` | EEGNet training history (learning curves) |

## Team

| Member | Workstream |
| --- | --- |
| Bùi Công Minh | Integration, shared splits, central evaluation, statistics |
| Võ Văn Hậu | Preprocessing, quality control, ERP analysis |
| Nguyễn Trung Kiên | Feature extraction, classical machine learning, ablation |
| Hoàng Hải Anh | Deep learning (EEGNet), learning curves |
| Tạ Mạnh Cường | Explainability, confound analyses, figure style |

Lecturers: Prof. Nguyễn Linh Trung, Prof. Guy Nagels, Dr. Nguyễn Thế Hoàng Anh.

## Citation

If you use this code, please also cite the dataset:

> Dzianok, P., Antonova, I., Wojciechowski, J., Dreszer, J., & Kublik, E. (2022). The Nencki-Symfonia
> electroencephalography/event-related potential dataset: Multiple cognitive tasks and resting-state data collected
> in a sample of healthy adults. *GigaScience, 11*, giac015. https://doi.org/10.1093/gigascience/giac015
