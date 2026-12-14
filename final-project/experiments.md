# Experiments Log

## Notes on sources

- Still need to rerun notebook 3. Data are from
`results/tuning/trial_results.csv`, `results/tuning/ranked_results.csv`,
`results/training/validation_comparison.csv`, `results/evaluation/test_summary.csv`,
`results/evaluation/final_comparison.csv` and `results/system/webcam_summary.csv`.

**Original Project Baseline:** lr = 0.001, batch = 64, ±12° rotation,
3-block CNN, 50 epochs.
`results/training/baseline_cnn_history.csv` has 15 epochs, so the Baseline CNN row
below is a 15-epoch run. The only 50-epoch run with the baseline lr and batch is the
**Tuned CNN**.

---

## 1. Training experiments

Columns: **val F1** = best validation macro F1; **test F1** = HaGRID held-out test
macro F1; **webcam F1** = zero-shot macro F1 on the webcam crops from notebook 05.
"not run" = that evaluation was not performed for that trial.

| Name | Changed from baseline | Epochs | Best epoch | Best val macro F1 | Test macro F1 | Webcam macro F1 | Notes |
|---|---|---|---|---|---|---|---|
| **Baseline CNN** | — | 15 | 13 | 0.5987 | 0.5693 | 0.3846 | Initial run; val/test gap 0.030; val/webcam gap 0.214 |
| lr0.001 bs32 (15 ep) | batch: 32 | 15 | 13 | 0.5987 | not run | not run | Same best epoch and val F1 as Baseline CNN |
| lr0.001 bs64 (15 ep) | epochs: 15 | 15 | 8 | 0.5753 | not run | not run | |
| lr0.001 bs128 (15 ep) | batch: 128 | 15 | 15 | 0.5827 | not run | not run | |
| lr0.0005 bs32 (15 ep) | lr: 0.0005, batch: 32 | 15 | 11 | 0.6076 | not run | not run | |
| lr0.0005 bs64 (15 ep) | lr: 0.0005 | 15 | 8 | 0.6027 | not run | not run | |
| lr0.0005 bs128 (15 ep) | lr: 0.0005, batch: 128 | 15 | 14 | 0.6040 | not run | not run | |
| lr0.0001 bs32 (15 ep) | lr: 0.0001, batch: 32 | 15 | 14 | 0.5957 | not run | not run | |
| lr0.0001 bs64 (15 ep) | lr: 0.0001 | 15 | 14 | 0.5707 | not run | not run | |
| lr0.0001 bs128 (15 ep) | lr: 0.0001, batch: 128 | 15 | 14 | 0.5468 | not run | not run | Lowest in grid |
| lr0.001 bs32 (30 ep) | batch: 32 | 30 | 28 | 0.6696 | not run | not run | |
| lr0.001 bs64 (30 ep) | epochs: 30 | 30 | 29 | 0.7042 | not run | not run | Best 30-epoch config |
| lr0.001 bs128 (30 ep) | batch: 128 | 30 | 26 | 0.6710 | not run | not run | |
| lr0.0005 bs32 (30 ep) | lr: 0.0005, batch: 32 | 30 | 21 | 0.6704 | not run | not run | |
| lr0.0005 bs64 (30 ep) | lr: 0.0005 | 30 | 28 | 0.6666 | not run | not run | |
| lr0.0005 bs128 (30 ep) | lr: 0.0005, batch: 128 | 30 | 29 | 0.6235 | not run | not run | |
| lr0.0001 bs32 (30 ep) | lr: 0.0001, batch: 32 | 30 | 24 | 0.6254 | not run | not run | |
| lr0.0001 bs64 (30 ep) | lr: 0.0001 | 30 | 23 | 0.6149 | not run | not run | |
| lr0.0001 bs128 (30 ep) | lr: 0.0001, batch: 128 | 30 | 24 | 0.6092 | not run | not run | |
| **Tuned CNN** (lr0.001 bs64, 50 ep) |  baseline config | 50 | 45 | **0.7299** | **0.7147** | **0.5129** | Best CNN; val/test gap 0.015; val/webcam gap 0.217 |
| MobileNetV3-Small (scratch) | architecture: MobileNetV3, random init | 15 | 13 | 0.9503 | 0.9436 | 0.6079 | 1,524,006 params vs 110,758 for the CNN; test/webcam gap 0.336 |
| **MobileNetV3-Small (pretrained)** | architecture: MobileNetV3, ImageNet weights | 15 | 15 | **0.9963** | **0.9926** | **0.7505** | Best overall; val/test gap 0.004; test/webcam gap 0.242 |

Parameter counts are from `results/evaluation/final_comparison.csv`.
No failed grid trials (`results/tuning/failed_trials.csv` is empty).

---

## 2. Notebook 05: webcam and system evaluation

### Zero-shot webcam performance

Models evaluated on webcam hand crops from 4 participants (1300–1360 crops per
participant).

| Model | Webcam accuracy | Webcam macro F1 | HaGRID test macro F1 | Domain gap (F1) |
|---|---|---|---|---|
| Baseline CNN | 0.4160 | 0.3846 | 0.5693 | 0.1848 |
| Tuned CNN | 0.5095 | 0.5129 | 0.7147 | 0.2017 |
| MobileNetV3-Small (scratch) | 0.6211 | 0.6079 | 0.9436 | 0.3358 |
| MobileNetV3-Small (pretrained) | 0.7660 | 0.7505 | 0.9926 | 0.2421 |

### Leave-one-participant-out (LOPO) fine-tuning

Each fold fine-tunes the HaGRID-trained model on the webcam crops of the other 3
participants and tests on the held-out participant. Each fold's training set is about
4,600 samples: about 3,400 webcam crops plus 1,200 HaGRID replay crops. Columns show
the held-out participant's webcam macro F1 before and after fine-tuning.

#### Tuned CNN, freeze 0 (all layers trainable)

Source: `lopo_folds.csv`, `lopo_summary.csv`, `lopo_pooled.csv` (the older files without a model suffix).

| Fold | n test | F1 before | F1 after | Gain |
|---|---|---|---|---|
| P01 | 1300 | 0.5796 | 0.5182 | −0.0614 |
| P02 | 1350 | 0.5684 | 0.6109 | +0.0424 |
| P03 | 1360 | 0.3080 | 0.3391 | +0.0311 |
| P04 | 1350 | 0.4988 | 0.4732 | −0.0256 |
| **mean** | | **0.4887** | **0.4854** | **−0.0033** |
| std | | 0.1257 | 0.1131 | 0.0488 |

Pooled over all folds: accuracy 0.5095 -> 0.5328, F1 0.5129 -> 0.5072. HaGRID test F1:
0.7147 before, 0.6598 after (mean across folds). McNemar p = 0.00126 (803 fixed,
678 broken; printed by the first notebook run, not saved to a results file). The
change in correct predictions is significant and pooled accuracy rose, but macro F1
stayed flat, so the extra correct predictions did not improve macro F1.

#### Tuned CNN, freeze 2

Source: `lopo_folds_tuned_cnn.csv`, `lopo_summary_tuned_cnn.csv`, `lopo_model_comparison.csv`.

| Fold | n test | F1 before | F1 after | Gain |
|---|---|---|---|---|
| P01 | 1300 | 0.5796 | 0.4847 | −0.0949 |
| P02 | 1350 | 0.5684 | 0.6305 | +0.0621 |
| P03 | 1360 | 0.3080 | 0.2530 | −0.0550 |
| P04 | 1350 | 0.4988 | 0.4514 | −0.0474 |
| **mean** | | **0.4887** | **0.4549** | **−0.0338** |
| std | | 0.1257 | 0.1555 | 0.0672 |

Pooled: F1 0.5129 -> 0.4712. HaGRID test F1: 0.7147 before, 0.6652 after.
McNemar p = 0.000495 (572 fixed, 697 broken), so the change is significant and it is a loss.

#### MobileNetV3-Small (pretrained)

Source: `lopo_folds_mobilenet.csv`, `lopo_summary_mobilenet.csv`, `lopo_model_comparison.csv`.

| Fold | n test | F1 before | F1 after | Gain |
|---|---|---|---|---|
| P01 | 1300 | 0.9332 | 0.9614 | +0.0282 |
| P02 | 1350 | 0.7273 | 0.8465 | +0.1192 |
| P03 | 1360 | 0.5182 | 0.7950 | +0.2767 |
| P04 | 1350 | 0.7798 | 0.8431 | +0.0633 |
| **mean** | | **0.7396** | **0.8614** | **+0.1219** |
| std | | 0.1715 | 0.0706 | 0.1098 |

Pooled: F1 0.7505 -> 0.8621. HaGRID test F1: 0.9926 before, 0.9931 after (stable).
McNemar p = 3.5 × 10⁻⁸⁹ (667 fixed, 127 broken). The largest gain was on P03
(+0.277), the weakest zero-shot fold.

### Decision layer

Recorded app-log frames replayed through each decision setting. **Intentional**
sessions are normal use. **Idle** sessions are recordings where no gesture was made on
purpose, so any action there is unintended. Columns: label switches per minute,
actions triggered per minute, and mean added latency compared with raw argmax.

| Setting | Session type | Switches/min | Actions/min | Added latency (ms) |
|---|---|---|---|---|
| Raw argmax per frame | Intentional | 103.3 | 43.6 | 0 |
| Raw argmax per frame | Idle | 50.9 | 20.9 | 0 |
| Threshold only (0.70) | Intentional | 116.6 | 16.9 | 18.4 |
| Threshold only (0.70) | Idle | 41.7 | 6.5 | 10.1 |
| Smoothing + hold (thr 0.50) | Intentional | 34.0 | 12.0 | 114.6 |
| Smoothing + hold (thr 0.50) | Idle | 8.1 | 2.3 | 61.7 |
| **Smoothing + hold (thr 0.70, default)** | Intentional | 35.9 | 11.5 | 150.7 |
| **Smoothing + hold (thr 0.70, default)** | Idle | 5.1 | **1.5** | 54.0 |
| Smoothing + hold (thr 0.85) | Intentional | 37.0 | 10.2 | 176.4 |
| Smoothing + hold (thr 0.85) | Idle | 2.4 | 0.6 | 40.5 |

The idle actions/min column is the unintended activation rate. It falls from 20.9 with
raw argmax to 1.5 with the default setting. Threshold-only raised switches in
intentional sessions (116.6 vs 103.3).

Task-completion study: not run

---

## 3. What I learned

### Training the CNN
- **Best learning rate depended on the epoch budget.**
  - **15 epochs:** a learning rate of 0.0005 beat 0.001 at every batch size (val F1 0.6076, 0.6027 and 0.6040, against 0.5987, 0.5753 and 0.5827).
  - **30 epochs:** the best config was lr 0.001 with batch 64 (0.7042), and every lr 0.001 run (0.670–0.704) beat every lr 0.0001 run (0.609–0.625).
- **More epochs kept helping.** For lr 0.001 / batch 64, val F1 went 0.5753 (15 ep), 0.7042 (30 ep), 0.7299 (50 ep). The best epoch was near the last one (8 of 15 was the exception). The CNN was still underfitting

### Model comparison
- **Pretrained MobileNetV3 beat the custom CNN on HaGRID:** 0.9926 vs 0.7147 test F1, with 15 epochs against the CNN's 50.
- **HaGRID test F1 did not predict webcam F1.** Every model dropped 0.18–0.34 F1 on webcam crops. The scratch MobileNet had the largest gap (0.336).

### Fine-tuning on webcam data (LOPO)
- **MobileNet:** +0.122 mean F1, with HaGRID F1 unchanged.
- **CNN, freeze 0:** macro F1 flat (−0.003), but pooled accuracy rose (0.5095 to 0.5328, p = 0.00126)
- **CNN, freeze 2:** worse (−0.034, p = 0.0005).
- Both CNN runs lost about 0.05 HaGRID F1.

### Decision layer
- **Smoothing plus hold made the biggest difference**
  - **Why:** the raw model changes its mind on almost every frame.
  - **Result:** at threshold 0.70, label switches in normal use dropped from 103.3 to 35.9 per minute, and accidental actions when I wasn't gesturing dropped from 20.9 to 1.5 per minute.
  - **Cost:** about 150 ms of delay which is acceptable for a sandbox, since a placed object does not need to react instantly.
  - **Trade-off:** a shorter hold would cut the delay but let more false triggers through.

- **A confidence threshold alone was not enough**
  - **Why:** it removes low-confidence guesses, but a model that is confidently wrong, or flips between two similar gestures, still passes the filter.
  - **Result:** actions fell, but label switches rose to 116.6 per minute.
  - **Takeaway:** the stability came from looking at several frames in a row (smoothing and hold), not from the threshold.
---

## 4. Limitations

- **4 participants only.** Fold-to-fold variance was high (MobileNet zero-shot F1 std
  0.17), so results for new users are uncertain.
- **Small idle sample.** There are 4 idle session logs: 3 from P01 and 1 from P04. The
  unintended activation rates mostly reflect one person.
- **No task-completion study**
- **CNN underfits.** The 3-block CNN was still improving at 50 epochs, stayed below 0.73 val F1, and lost to MobileNet on every metric. Peace and no_gesture were its weakest classes on webcam crops.
