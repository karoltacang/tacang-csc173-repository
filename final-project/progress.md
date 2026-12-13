# CSC173 Deep Computer Vision Project Progress Report
**Student:** Karol Maeve L. Tacang, 2023-0107  
**Date:** December 13, 2026  
**Repository:** [https://github.com/karoltacang/tacang-csc173-repository](https://github.com/karoltacang/tacang-csc173-repository) (`final-project/`)

## Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset preparation |  Completed | 9,000 HaGRID crops (1,500 per class), subject-independent 70/15/15 split |
| Baseline CNN training |  Completed | Validation macro F1 0.599 (15 epochs) |
| MobileNetV3-Small fine-tuning |  Completed | Validation macro F1 0.996 (15 epochs) |
| CNN hyperparameter tuning |  Completed | 9-configuration grid, 15/30 epochs, best extended to 50 → F1 0.730 |
| MobileNetV3-Small from scratch |  Completed | Notebook 02b: same settings as the pretrained run, random initialization. Validation macro F1 **TBD** |
| Held-out test evaluation (Notebook 04) |  Completed | All four checkpoints evaluated on 1,350 test crops; results **TBD** (to be copied from `results/evaluation/`) |
| Live application (MediaPipe + CNN + Pymunk) | TBD | Build, Play and Launcher modes implemented; webcam testing pending |
| Webcam data and system evaluation (Notebook 05) | TBD | Collection script and notebook written |
| Documentation and demo video | In progress | README drafted |

## 1. Dataset Progress
- **Source:** HaGRID reduced-resolution sample (`hagrid-sample-120k-384p`), downloaded as a ZIP with JSON annotations.
- **Total images:** 9,000 (selected from about 13,500 candidate crops)
- **Train/Val/Test split:** 6,300 / 1,350 / 1,350 (1,050 / 225 / 225 per class), grouped by subject ID so that no person appears in two splits
- **Classes implemented:** 6 (`fist`, `like`, `no_gesture`, `one`, `palm`, `peace`)
- **Preprocessing applied:** annotation-box crop with a 15% margin, letterbox to 224 × 224, removal of exact duplicates by pixel hash, ImageNet normalization. Training augmentation: horizontal flip, ±12° rotation, 8% translation, 0.9–1.1 scale, ±20% brightness and contrast.

**Sample data preview:**
![Dataset EDA](results/dataset/candidate_eda.png)

## 2. Training Progress

**Training curves**
![Baseline CNN curves](results/training/baseline_cnn_curves.png)
![MobileNetV3-Small curves](results/training/mobilenet_curves.png)
![Tuning validation curves](results/tuning/validation_curves.png)

**Current metrics (validation split, best epoch):**
| Metric | Baseline CNN | Tuned CNN | MobileNetV3-Small |
|--------|---:|---:|---:|
| Loss | 1.002 | 0.693 | 0.023 |
| Accuracy | 59.85% | 72.81% | 99.63% |
| Macro F1 | 0.599 | 0.730 | 0.996 |
| Best epoch / budget | 13 / 15 | 45 / 50 | 15 / 15 |
| Parameters | 110,758 | 110,758 | 1,524,006 |

**Hyperparameter search (CNN, best validation macro F1):**
| | 15 epochs | 30 epochs |
|---|---|---|
| Best configuration | lr 5e-4, batch 32 (0.608) | lr 1e-3, batch 64 (0.704) |
| lr 1e-3, batch 64 | 0.575 (8th of 9) | 0.704 (1st of 9) |

Extending lr 1e-3 / batch 64 to 50 epochs gave the best checkpoint at epoch 45 (F1 0.730). The exported `baseline_cnn_tuned.pth` was checked and contains the epoch-45 weights: its BatchNorm step counter is 4,455, which is 45 epochs × 99 batches.

**MobileNetV3-Small from scratch:**
| Metric | Value |
|--------|---:|
| Validation accuracy | **TBD** |
| Validation macro F1 | **TBD** |
| Best epoch / budget | **TBD** / 15 |
| Pretraining effect (pretrained − scratch F1) | **TBD** |

**Held-out test results (Notebook 04, run ):**
| Model | Test accuracy | Test macro F1 (95% CI) | CPU latency (ms) |
|--------|---:|---:|---:|
| Baseline CNN | **TBD** | **TBD** | **TBD** |
| Tuned CNN | **TBD** | **TBD** | **TBD** |
| MobileNetV3-Small (scratch) | **TBD** | **TBD** | **TBD** |
| MobileNetV3-Small (pretrained) | **TBD** | **TBD** | **TBD** |

Source files: `results/training/validation_comparison.csv`, `results/evaluation/final_comparison.md`, `mcnemar_tests.csv`, `per_class_metrics.csv`, `perturbation_robustness.csv`. Main confusions and the validation–test gap: **TBD**.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Dependence on live streaming and Parquet files |  Fixed | Switched to the downloaded ZIP with JSON annotations; preparation is offline and resumable |
| Possible identity leakage between splits |  Fixed | Split by subject ID with `StratifiedGroupKFold`; overlap asserted in every notebook |
| CPU at about 90 °C during long training runs |  Mitigated | Monitored temperatures with HWiNFO and avoided overclocking or raising power limits (**TBD**: confirm what you changed) |
| Short-budget tuning would discard the best configuration |  Addressed | Compared 15 and 30 epochs from shared histories rather than using early elimination |
| Unstable CNN validation curve (F1 0.51 → 0.73 → 0.60 between epochs 44 and 46) |  Checked | Held-out test score reported alongside validation (Notebook 04); gap **TBD** |
| Pretraining and architecture confounded in the MobileNet vs CNN comparison |  Addressed | Trained MobileNetV3-Small from scratch with identical settings (Notebook 02b) |
| Dataset fingerprint depends on line endings (CRLF on Windows vs LF on Linux/macOS) |  Fixed in Notebook 04/05 | Fingerprint check accepts both forms |
| Accidental actions from frame-to-frame flicker |  Implemented | Confidence rejection, 5-frame smoothing, 4-frame hold and cooldowns; evaluated by replaying logs |

## 4. Response to Feedback
- None

## 5. Next Steps (Before Final Submission)
- [x] Train MobileNetV3-Small from scratch (Notebook 02b), 
- [x] Run Notebook 04 on the held-out test split, 
- [ ] Test the application with the webcam and tune the confidence threshold if needed
- [ ] Collect webcam evaluation data from consenting participants; record normal and idle sessions
- [ ] Run Notebook 05 and fill in the scripted-task results
- [ ] Record a demo video of up to 5 minutes
- [ ] Complete the README results, discussion and AI-use declaration
