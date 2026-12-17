# CSC173 Deep Computer Vision Project Progress Report
**Student:** Karol Maeve L. Tacang, 2023-0107  
**Date:** December 17, 2026  
**Repository:** [https://github.com/karoltacang/tacang-csc173-repository](https://github.com/karoltacang/tacang-csc173-repository) (`final-project/`)

## Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset preparation |  Completed | 9,000 HaGRID crops (1,500 per class), subject-independent 70/15/15 split |
| Baseline CNN training |  Completed | Validation macro F1 0.599 (15 epochs) |
| MobileNetV3-Small fine-tuning |  Completed | Validation macro F1 0.996 (15 epochs) |
| CNN hyperparameter tuning |  Completed | 9-configuration grid, 15/30 epochs, best extended to 50 → F1 0.730 |
| MobileNetV3-Small from scratch |  Completed | Notebook 02b: same settings as the pretrained run, random initialization. Validation macro F1 0.950 (best epoch 13 of 15) |
| Held-out test evaluation (Notebook 04) |  Completed | All four checkpoints evaluated on 1,350 test crops; pretrained MobileNetV3-Small test macro F1 0.993, tuned CNN 0.715 |
| Live application (MediaPipe + CNN + Pymunk) |  Completed | Build, Play and Launcher modes tested with the webcam; 39 session logs in `results/app_logs/` |
| Webcam data and system evaluation (Notebook 05) |  Completed | 5,360 webcam crops from 4 participants; zero-shot, leave-one-participant-out fine-tuning and decision-layer replay. Scripted-task study not run |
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
| Validation accuracy | 95.04% |
| Validation macro F1 | 0.950 |
| Best epoch / budget | 13 / 15 |
| Pretraining effect (pretrained − scratch F1) | 0.046 |

**Held-out test results (Notebook 04):**
| Model | Test accuracy | Test macro F1 (95% CI) | CPU latency (ms) |
|--------|---:|---:|---:|
| Baseline CNN | 56.44% | 0.569 (0.543–0.595) | 7.14 |
| Tuned CNN | 71.26% | 0.715 (0.692–0.737) | 6.81 |
| MobileNetV3-Small (scratch) | 94.37% | 0.944 (0.932–0.956) | 7.39 |
| MobileNetV3-Small (pretrained) | 99.26% | 0.993 (0.988–0.997) | 7.43 |

Source files: `results/training/validation_comparison.csv`, `results/evaluation/final_comparison.md`, `mcnemar_tests.csv`, `per_class_metrics.csv`, `perturbation_robustness.csv`. Weakest classes (test F1): `one` for the baseline CNN (0.358), the tuned CNN (0.510) and the pretrained MobileNetV3-Small (0.980); `peace` for the scratch MobileNetV3-Small (0.910, with `one` at 0.917). For the tuned CNN `peace` is second weakest (0.612). The pretrained MobileNetV3-Small makes 10 errors on 1,350 test crops. Validation − test macro F1 gap: 0.029 (baseline), 0.015 (tuned CNN), 0.007 (scratch), 0.004 (pretrained).

**Webcam and system results (Notebook 05):**
| Model | Zero-shot webcam accuracy | Zero-shot webcam macro F1 | After leave-one-participant-out fine-tuning (pooled macro F1) |
|--------|---:|---:|---:|
| Baseline CNN | 41.60% | 0.385 | not run |
| Tuned CNN | 50.95% | 0.513 | 0.471 |
| MobileNetV3-Small (scratch) | 62.11% | 0.608 | not run |
| MobileNetV3-Small (pretrained) | 76.60% | 0.751 | 0.862 |

The proposal target was 0.80 accuracy and macro F1 on webcam data. No model reaches it zero-shot. After fine-tuning, MobileNetV3-Small reaches 86.68% accuracy and 0.862 macro F1 pooled over the held-out participants, but P03 stays below 0.80 F1 (0.795). Fine-tuning made the tuned CNN worse (mean fold F1 change −0.034). In the four idle sessions, the default decision layer (smoothing + hold, threshold 0.70) lowered unintended one-shot actions from 20.9 to 1.5 per minute (mean over sessions). Source files: `results/system/webcam_summary.csv`, `lopo_model_comparison.csv`, `lopo_folds_mobilenet.csv`, `stabilization_summary.csv`.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Dependence on live streaming and Parquet files |  Fixed | Switched to the downloaded ZIP with JSON annotations; preparation is offline and resumable |
| Possible identity leakage between splits |  Fixed | Split by subject ID with `StratifiedGroupKFold`; overlap asserted in every notebook |
| CPU at about 90 °C during long training runs |  Mitigated | Monitored temperatures with HWiNFO and avoided overclocking or raising power limits |
| Short-budget tuning would discard the best configuration |  Addressed | Compared 15 and 30 epochs from shared histories rather than using early elimination |
| Unstable CNN validation curve (F1 0.51 → 0.73 → 0.60 between epochs 44 and 46) |  Checked | Held-out test score reported alongside validation (Notebook 04); validation 0.730 vs test 0.715 macro F1, gap 0.015 |
| Pretraining and architecture confounded in the MobileNet vs CNN comparison |  Addressed | Trained MobileNetV3-Small from scratch with identical settings (Notebook 02b) |
| Accidental actions from frame-to-frame flicker |  Implemented | Confidence rejection, 5-frame smoothing, 4-frame hold and cooldowns; evaluated by replaying logs |

## 4. Changes from the proposal
| Proposal | What was done | Why |
|---|---|---|
| HaGRID sample `hagrid-sample-250k-384p` | `hagrid-sample-120k-384p` | Insufficient storage |
| Custom CNN vs. fine-tuned MobileNetV3-Small | Added a 9-configuration CNN grid search and a MobileNetV3-Small trained from scratch | To separate the effect of architecture from the effect of ImageNet pretraining |
| 5 webcam participants, 20 crops per gesture (600 total) | 4 participants, 5,360 crops (200–250 per gesture) | Only four people were able to provide hand gesture crops which were taken from video frames, so there are more of them, but they are correlated |
| Per-lighting results | Lighting not recorded brightness measured from the images instead | Lighting not recorded so it could not be analysed. Image brightness was measured instead. |
| Webcam set for evaluation only | Added leave-one-participant-out fine-tuning (CNN and MobileNetV3-Small) | Zero-shot webcam F1 (0.751) missed the 0.80 target |
| Scripted task-completion study | Not run | Only the author was available |
| Property sliders (stretch goal) | Not built | Dropped due to time |
| Gesture mapping table | Launcher: fist aims and `one` charges/tilts (swapped); Build adds an Add on/off toggle and pull-away placement for ramps and platforms | Charging with a held fist was hard to control and aim |

## 5. Response to Feedback
- No feedback was received

## 6. Next Steps (Before Final Submission)
- [x] Train MobileNetV3-Small from scratch (Notebook 02b), 
- [x] Run Notebook 04 on the held-out test split, 
- [x] Test the application with the webcam and tune the confidence threshold if needed (thresholds 0.50, 0.70 and 0.85 compared by log replay; 0.70 kept)
- [x] Collect webcam evaluation data from consenting participants; record normal and idle sessions (4 participants; 4 idle sessions, from P01 and P04)
- [x] Run Notebook 05
- [ ] Scripted-task results: not run (`results/system/task_summary.csv` has no rows)
- [ ] Record a demo video of up to 5 minutes
- [ ] Complete the README results, discussion and AI-use declaration