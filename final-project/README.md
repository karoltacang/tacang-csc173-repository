# Physics Playground: A CNN-Based Hand Gesture-Controlled Interactive Physics Sandbox

**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Karol Maeve L. Tacang, 2023-0107  
**Semester:** AY 2026-2027 Sem 1

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.15-orange)](https://pytorch.org)

## Abstract

Physics Playground is a 2D interactive physics sandbox that makes use of hand gestures to allow users to create, manipulate, and launch objects through a standard webcam. The system uses MediaPipe Hand Landmarker for hand detection and a Convolutional Neural Network (CNN) for classifying six hand gestures. Four model configurations were trained using 9,000 images from the HaGRID dataset and evaluated on a separate webcam dataset consisting of 5,360 images from four participants. Among the four models, the pretrained MobileNetV3-Small performed the best with a macro F1-score of 0.993 on the HaGRID test dataset. However, its performance decreased to 0.751 when evaluated on the webcam dataset. Through leave-one-participant-out fine-tuning, its pooled macro F1-score improved to 0.862, while the performance of the custom CNN decreased. A decision layer was also implemented which reduced unintended actions from 20.9 to 1.5 per minute during idle sessions. While the results show the potential of using hand gesture recognition for interactive physics simulations, further evaluation is still needed due to the limited number of participants.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [AI-Use Declaration](#ai-use-declaration)
- [References](#references)

## Introduction

### I. Problem Statement

One way of learning physics is through conducting experiments, as it allows students to better visualize and understand different physics concepts. However, not everyone has access to the equipment needed to conduct these experiments. While there are existing physics simulations that address this problem, most of them still rely on the use of a keyboard and mouse.

This project aims to explore another way of interacting with physics simulations through the use of hand gestures. One of the main challenges of this project is ensuring that the model can accurately recognize gestures in real time despite the differences in lighting, camera setups, hand orientations, and the individuals performing the gestures.

### II. Objectives

- To fine-tune a deep learning model for gesture classification with at least 90% accuracy and 0.90 macro F1-score on the public test dataset, and 80% accuracy and 0.80 macro F1-score on an independent webcam dataset.
- To establish a reproducible pipeline for data preparation, training, validation, and evaluation.
- To compare the performance and efficiency of MobileNetV3-Small and a custom CNN trained from scratch.
- To develop a 2D physics sandbox that allows users to create, manipulate, and launch objects using hand gestures.
- To evaluate the accuracy, robustness, latency, and reliability of the system in real-world conditions.

## Related Work

- **HaGRID [1]** is a large-scale hand gesture recognition dataset which provides images, hand bounding boxes, and subject IDs. Six gesture classes from this dataset were used for the project.
- **MobileNetV3 [2]** is a CNN architecture designed for computationally efficient applications. The Small variant with pretrained ImageNet [3] weights was used for transfer learning.
- **MediaPipe Hands [4]** provides real-time hand detection and landmark estimation. The project makes use of its Hand Landmarker API [8] for cropping the hand and determining the cursor position.
- **Research Gap:** While models may perform well on publicly available datasets, it does not necessarily mean that they would perform just as well when used in actual applications. This project explores this difference in performance and how a decision layer can help improve gesture-based interactions.

## Methodology

### Dataset

**HaGRID Dataset** ([Notebook 01](notebooks/01_dataset_preparation.ipynb))

The dataset used for training is a reduced-resolution subset of HaGRID (`hagrid-sample-120k-384p`). Out of the available gestures, six classes were selected: `fist`, `like`, `no_gesture`, `one`, `palm`, and `peace`.

From the initial 13,500 candidate images, 9,000 images were selected with 1,500 images per class. The dataset was divided using a 70:15:15 ratio based on subject IDs through `StratifiedGroupKFold` to avoid data leakage between the splits.

| Split | Images | Per Class | Subjects |
|---|---:|---:|---:|
| Training | 6,300 | 1,050 | 2,595 |
| Validation | 1,350 | 225 | 534 |
| Testing | 1,350 | 225 | 569 |

The images were cropped based on their bounding box annotations with an additional 15% margin, resized to 224 × 224 using letterboxing, and normalized using ImageNet normalization. Duplicate images were also removed using pixel hashing.

Data augmentation was applied to the training dataset which includes horizontal flipping, rotation (±12°), translation (8%), scaling (0.9–1.1), and brightness and contrast adjustments (±20%).

**Webcam Dataset** ([Notebook 05](notebooks/05_webcam_and_system_evaluation.ipynb))

A separate dataset was collected to determine how well the models perform on actual webcam inputs. Although the initial proposal was to collect 600 images from five participants, a total of 5,360 images were collected from four consenting participants instead.

| Participant | fist | like | no_gesture | one | palm | peace | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| P01 | 200 | 200 | 200 | 250 | 200 | 250 | 1,300 |
| P02 | 200 | 250 | 200 | 250 | 200 | 250 | 1,350 |
| P03 | 200 | 250 | 200 | 250 | 210 | 250 | 1,360 |
| P04 | 200 | 250 | 200 | 250 | 200 | 250 | 1,350 |
| **Total** | **800** | **950** | **800** | **1,000** | **810** | **1,000** | **5,360** |

The hand crops were generated using MediaPipe and resized to 224 × 224. Lighting conditions were not recorded during data collection, so the measured brightness of the images was used instead for the brightness analysis.

### Architecture

```text
Webcam -> MediaPipe Hand Landmarker -> Hand Crop -> CNN -> Decision Layer -> Controller -> Pymunk World
                                   \-> Hand Landmarks -> Cursor ----------------^
```

The system uses MediaPipe to detect and locate the hand from the webcam. The cropped image is then passed to the CNN for classification, while the landmarks are used to determine the position of the cursor. The predicted gesture goes through a decision layer before performing its corresponding action in the application.

**Model Architecture**

| Model | Architecture | Parameters | Weights (MiB) | Initialization |
|---|---|---:|---:|---|
| Baseline CNN | 3 convolutional blocks (32-64-128), BatchNorm, ReLU, max-pooling, global average pooling, FC 128, dropout 0.3 | 110,758 | 0.43 | Random |
| Tuned CNN | Same as baseline CNN | 110,758 | 0.43 | Random |
| MobileNetV3-Small (scratch) | MobileNetV3-Small with modified classification layer | 1,524,006 | 5.93 | Random |
| MobileNetV3-Small (pretrained) | Same architecture | 1,524,006 | 5.93 | ImageNet |

MobileNetV3-Small was trained both from scratch and with pretrained weights to determine how much of an improvement transfer learning provides using the same architecture.

**Training Configuration**

| Parameter | Baseline CNN | Tuned CNN | MobileNetV3-Small (both) |
|---|---|---|---|
| Optimizer | AdamW [5] | AdamW | AdamW |
| Weight Decay | 1e-4 | 1e-4 | 1e-4 |
| Learning Rate | 1e-3 | 1e-3 | 1e-4 |
| Batch Size | 32 | 64 | 32 |
| Epochs | 15 | 50 | 15 |
| Checkpoint Selection | Best validation macro F1 | Best validation macro F1 | Best validation macro F1 |

For the tuned CNN, nine configurations were tested using different learning rates (1e-4, 5e-4, 1e-3) and batch sizes (32, 64, 128). The configurations were evaluated at 15 and 30 epochs. The best configuration achieved a macro F1-score of 0.704 at 30 epochs, which was then extended to 50 epochs.

See [Notebook 03](notebooks/03_hyperparameter_tuning.ipynb) for hyperparameter tuning.

**Decision Layer and Controller**

One problem with using the raw predictions of the model is that the predicted gesture can constantly change between frames, causing unintended actions within the application. To address this, the following were implemented:

- Confidence threshold of 0.70, where predictions below the threshold are treated as `no_gesture`.
- Prediction smoothing by averaging the probabilities over five frames.
- Hold duration of four frames before accepting a gesture.
- Cooldown of 0.6 seconds for one-shot actions.

The controller then determines what action to perform depending on the current mode of the application. Pymunk and pygame-ce [7] were used for the physics simulation and rendering.

## Experiments & Results

### Validation Results

[Notebook 02a](notebooks/02a_model_training.ipynb) | [Notebook 02b](notebooks/02b_mobilenet_scratch.ipynb) | [Notebook 03](notebooks/03_hyperparameter_tuning.ipynb)

| Model | Best Epoch / Total | Validation Accuracy | Macro F1 | Training Time (min) |
|---|---:|---:|---:|---:|
| Baseline CNN | 13/15 | 59.85% | 0.599 | 9.1 |
| Tuned CNN | 45/50 | 72.81% | 0.730 | 28.6 |
| MobileNetV3-Small (scratch) | 13/15 | 95.04% | 0.950 | 10.0 |
| **MobileNetV3-Small (pretrained)** | **15/15** | **99.63%** | **0.996** | **9.7** |

Hyperparameter tuning was able to improve the performance of the custom CNN from 0.599 to 0.730 macro F1-score. However, both configurations of MobileNetV3-Small still performed considerably better despite having a shorter training time than the tuned CNN.

![Training curves](results/training/mobilenet_curves.png)

### HaGRID Test Results

[Notebook 04](notebooks/04_model_evaluation.ipynb)

The models were evaluated on 1,350 images from 569 subjects that were not included during training. The 95% confidence intervals were obtained using bootstrapping with 2,000 resamples.

| Model | Accuracy (95% CI) | Macro Precision | Macro Recall | Macro F1 (95% CI) | CPU Latency (ms) | GPU Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 56.44% (53.78–59.04) | 0.598 | 0.564 | 0.569 (0.543–0.595) | 6.27 | 0.72 |
| Tuned CNN | 71.26% (68.89–73.63) | 0.722 | 0.713 | 0.715 (0.692–0.737) | 5.76 | 0.73 |
| MobileNetV3-Small (scratch) | 94.37% (93.19–95.63) | 0.944 | 0.944 | 0.944 (0.932–0.956) | 6.82 | 6.81 |
| **MobileNetV3-Small (pretrained)** | **99.26% (98.81–99.70)** | **0.993** | **0.993** | **0.993 (0.988–0.997)** | **7.06** | **6.75** |

Both configurations of MobileNetV3-Small were able to exceed the target accuracy and macro F1-score, while the custom CNN was not able to reach the target even after tuning.

The pretrained MobileNetV3-Small also achieved a 0.049 higher test macro F1-score compared to the model trained from scratch. Based on McNemar's test [6], 73 images were correctly classified only by the pretrained model, while only seven were correctly classified only by the model trained from scratch (p = 5.8e-15).

Among the six gestures, `one` was the weakest class for both custom CNNs and the pretrained MobileNetV3-Small, while `peace` was the weakest for MobileNetV3-Small trained from scratch.

![Confusion matrices](results/evaluation/confusion_matrices.png)

**Robustness Evaluation**

| Perturbation | MobileNetV3-Small (pretrained) | Tuned CNN |
|---|---:|---:|
| Original | 0.993 | 0.715 |
| Dark (0.5×) | 0.989 | 0.572 |
| Bright (1.5×) | 0.961 | 0.616 |
| Blur (σ = 2) | 0.990 | 0.591 |
| Rotation (20°) | 0.984 | 0.624 |

MobileNetV3-Small was able to maintain a relatively high macro F1-score despite the changes made to the images. The tuned CNN, however, was more affected by these changes especially when the images were darkened.

**Confidence Threshold**

Different confidence thresholds were tested on the validation dataset. At 0.70, the pretrained MobileNetV3-Small retained 99.78% of the images with an accuracy of 99.70% among accepted predictions. Since thresholds from 0.60 to 0.95 rejected the same single incorrect prediction, 0.70 was selected as a middle value.

For the tuned CNN, the same threshold only retained 51.85% of the validation images. On the test dataset, MobileNetV3-Small retained 99.56% of the images with an accuracy of 99.55%, rejecting four of its ten incorrect predictions.

### Webcam Evaluation: Zero-Shot

[Notebook 05](notebooks/05_webcam_and_system_evaluation.ipynb)

All four models were evaluated on the webcam dataset without any additional training to determine how well their performance translates to actual webcam inputs.

| Model | Webcam Accuracy | Webcam Macro F1 | HaGRID Macro F1 | F1 Gap |
|---|---:|---:|---:|---:|
| Baseline CNN | 41.60% | 0.385 | 0.569 | 0.185 |
| Tuned CNN | 50.95% | 0.513 | 0.715 | 0.202 |
| MobileNetV3-Small (scratch) | 62.11% | 0.608 | 0.944 | 0.336 |
| **MobileNetV3-Small (pretrained)** | **76.60%** | **0.751** | **0.993** | **0.242** |

Despite the high performance of MobileNetV3-Small on the HaGRID dataset, there was a considerable decrease in its performance when evaluated on the webcam dataset. None of the four models were able to reach the target macro F1-score of 0.80.

**Performance per Participant**

| Participant | Tuned CNN | MobileNetV3-Small (pretrained) |
|---|---:|---:|
| P01 | 0.580 | 0.933 |
| P02 | 0.568 | 0.727 |
| P03 | 0.308 | 0.518 |
| P04 | 0.499 | 0.780 |

Another noticeable observation is the difference in performance between each participant, particularly between P01 and P03. For the brightness analysis, the tuned CNN achieved a macro F1-score of 0.351, 0.528, and 0.458 for dim, medium, and bright images respectively. However, this cannot be attributed to lighting alone since the brightness also varies between participants.

![Webcam errors](results/system/webcam_errors.png)

Upon examining the incorrect predictions, most of the highly confident errors of the tuned CNN were tilted `peace` gestures being classified as `palm`, with confidence scores of 0.99–1.00. Some `fist` gestures were also classified as `palm` or `like`.

### Webcam Evaluation: Leave-One-Participant-Out Fine-Tuning

Since the models were not able to reach the target performance, additional fine-tuning was conducted on the tuned CNN and pretrained MobileNetV3-Small.

For each fold, the data from three participants were used for fine-tuning with an 85:15 training and validation split, while the remaining participant was used for testing. An additional 200 HaGRID training images per class were included as replay data. Each fold started from the original checkpoint.

| Configuration | Tuned CNN | MobileNetV3-Small |
|---|---|---|
| Learning Rate | 1e-4 | 3e-5 |
| Epochs | 12 | 8 |
| Frozen Layers | First 2 convolutional blocks | Stem and first 3 blocks |

| Metric | Tuned CNN | MobileNetV3-Small |
|---|---|---|
| Pooled Accuracy | 50.95% → 48.62% | 76.60% → 86.68% |
| Pooled Macro F1 | 0.513 → 0.471 | 0.751 → 0.862 |
| Mean Fold F1 Change (± SD) | −0.034 ± 0.067 | +0.122 ± 0.110 |
| Corrected / Newly Incorrect Predictions | 572 / 697 | 667 / 127 |
| McNemar's Test | p = 0.0005 | p = 3.5e-89 |
| HaGRID Macro F1 (Fold Mean) | 0.715 → 0.665 | 0.993 → 0.993 |

**Macro F1 per Participant (Before → After)**

| Participant | Tuned CNN | MobileNetV3-Small |
|---|---|---|
| P01 | 0.580 → 0.485 | 0.933 → 0.961 |
| P02 | 0.568 → 0.631 | 0.727 → 0.846 |
| P03 | 0.308 → 0.253 | 0.518 → 0.795 |
| P04 | 0.499 → 0.451 | 0.780 → 0.843 |

Through fine-tuning, MobileNetV3-Small was able to reach the overall target performance without a noticeable decrease in its performance on HaGRID. Although there was an improvement across all participants, P03 was still slightly below the target.

On the other hand, fine-tuning the custom CNN resulted in a decrease in its performance. An earlier experiment where all layers were trained also resulted in a decrease from 0.513 to 0.507 macro F1-score.

After fine-tuning, the weakest classes of MobileNetV3-Small were `no_gesture` (0.713) and `fist` (0.802), with around 27% of the fist gestures being classified as `no_gesture`.

![LOPO curves](results/system/lopo_curves_mobilenet.png)

The final models fine-tuned on all four participants are saved as `models/mobilenet_webcam.pth` and `models/baseline_cnn_webcam.pth`. These are not included in the repository and have not been evaluated on a separate held-out webcam dataset.

### Decision Layer Evaluation

The raw predictions collected from 35 normal sessions and four idle sessions were replayed using different decision layer configurations. During idle sessions, participants were not intentionally performing any gestures, so any one-shot actions performed were considered unintended.

| Configuration | Normal Switches/min | Normal Actions/min | Added Delay (ms) | Idle Switches/min | Idle Actions/min |
|---|---:|---:|---:|---:|---:|
| Raw predictions | 103.3 | 43.6 | 0 | 50.9 | 20.9 |
| Threshold only (0.70) | 116.6 | 16.9 | 18 | 41.7 | 6.5 |
| Smoothing + hold (0.50) | 34.0 | 12.0 | 115 | 8.1 | 2.3 |
| **Smoothing + hold (0.70)** | **35.9** | **11.5** | **151** | **5.1** | **1.5** |
| Smoothing + hold (0.85) | 37.0 | 10.2 | 176 | 2.4 | 0.6 |

The implementation of the decision layer was able to reduce the frequent changes in predictions and unintended actions. Although a higher threshold of 0.85 resulted in less unintended actions, it also introduced a longer delay. The default configuration of 0.70 was retained as a balance between stability and responsiveness.

It should also be noted that all unintended actions during idle sessions came from a single session, which was reduced from 83.6 to 6.1 actions per minute.

**Real-Time Performance**

The following results were obtained from 39 session logs using per-session medians.

| Component | Performance |
|---|---|
| MediaPipe Detection | 9.85–11.42 ms |
| Gesture Classification | 10.17–14.96 ms |
| Camera Pipeline | 27.3–32.1 FPS |
| Application | 59.9–61.0 FPS |

Two sessions did not detect any hands. Despite the additional processes needed for gesture recognition, the application was able to maintain around 60 FPS with the camera pipeline running at around 30 FPS.

**Task Completion**

| Task | P01 Time (s) | P02 Time (s) |
|---|---:|---:|
| T1: Ball on ramp | 28.6 | 39.5 |
| T2: Stack objects | 34.3 | 69.1 |
| T3: Move ball onto platform | 39.8 | 57.6, retry 100.4 |
| T4: Hit target | 15.7 | 71.1 |

Both participants were able to complete all four tasks. However, P02 took longer to complete each of the tasks and needed a retry for T3. Only around one attempt per task was conducted instead of the three initially planned, and the 60-second time limit was not strictly implemented.

### Demo

[Demo Video and Presentation Slides](https://drive.google.com/drive/folders/19BLb52jjm3LLfVoq3eyqx6JbfguHfM0m?usp=sharing)

## Discussion

### Strengths

- **Transfer Learning:** The pretrained MobileNetV3-Small was able to achieve considerably better performance compared to the other models. Despite having more parameters than the custom CNN, their CPU inference latency were relatively close.
- **Webcam Fine-Tuning:** Additional fine-tuning was able to improve MobileNetV3-Small's performance across all four participants without a noticeable decrease in its HaGRID performance.
- **Interaction Reliability:** The decision layer was able to reduce frequent changes in predictions and unintended actions, making the gestures more stable when used in the application.

### Limitations

- **Webcam Data Collection:** Each participant was recorded in a single session with different camera setups and conditions. Since lighting, background, and camera quality were not controlled, it is difficult to determine which factors contributed the most to the difference in performance. The difference between the MediaPipe crops and HaGRID annotation crops may have also affected the results.
- **Correlated Webcam Images:** Although there were 5,360 webcam images collected, most of these are consecutive frames from only four participants. Because of this, the images cannot be considered as completely independent samples and the small p-values may overstate the certainty of the results.
- **Gesture Misclassification:** Some gestures are still difficult to distinguish especially when the hand is tilted. Even after fine-tuning, MobileNetV3-Small still misclassified 5% of palms as peace and 2% of peace gestures as palm. Its largest remaining error was fist being classified as `no_gesture`.
- **Custom CNN Performance:** Fine-tuning the custom CNN did not improve its performance on the webcam dataset, both when freezing some of its layers and when training all layers.
- **Limited System Evaluation:** Only two participants were able to participate in the task completion evaluation. The idle sessions also only involved two participants, with all unintended actions coming from one session.
- **Training Runs:** Each configuration was trained only once using a single random seed.

### Insights

One of the main insights I gained from this project is that having a high accuracy on a publicly available dataset does not necessarily mean that the model would perform just as well when used in an actual application. This was evident in the performance of all four models, especially MobileNetV3-Small.

Another thing I observed is that fine-tuning does not always lead to better results, as seen in the performance of the custom CNN. Aside from the accuracy of the model itself, how the predictions are being handled is also important, especially for applications where a single incorrect prediction can perform an unintended action.

## Ethical Considerations

- **Bias:** The limited number of participants is not enough to determine whether the model performs equally well across different skin tones, hand sizes, ages, and physical abilities.
- **Privacy:** Webcam images were collected with the consent of the participants and stored using anonymous IDs. The images are not included in the repository and the application processes the webcam frames locally.
- **Accessibility:** For users who may have difficulty performing the gestures, keyboard and mouse controls were also implemented as an alternative.
- **Misuse:** Hand tracking technologies may also be used for surveillance or behavior monitoring. The application is limited to tracking a single hand for interaction and only stores numerical logs during normal use.

## Conclusion

The project was able to develop a 2D interactive physics sandbox that makes use of CNN-based hand gesture recognition. Among the four models, the pretrained MobileNetV3-Small performed the best with a macro F1-score of 0.993 on the HaGRID dataset. Although its initial webcam performance was below the target at 0.751, additional fine-tuning was able to improve its pooled macro F1-score to 0.862, with one participant still slightly below the target. The implementation of the decision layer also helped improve the reliability of the gestures when used in the application.

Overall, the results show the potential of using hand gestures as another way of interacting with physics simulations. For future improvements, more participants can be involved in data collection under different and controlled conditions, as well as conducting more task completion attempts to better evaluate the reliability and usability of the application.

## Installation

### Setup

1. Clone the repository.

```bash
git clone https://github.com/karoltacang/tacang-csc173-repository
cd tacang-csc173-repository/final-project
```

2. Install the dependencies using [uv](https://docs.astral.sh/uv/) (Python 3.11, PyTorch CUDA 13.2 wheels).

```bash
uv sync
```

Alternatively, using pip:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

3. The following model weights are already included in the repository:

- `models/mobilenet.pth`
- `models/mobilenet_scratch.pth`
- `models/baseline_cnn.pth`
- `models/baseline_cnn_tuned.pth`

The MediaPipe hand model is downloaded on the first run. The webcam fine-tuned models can be generated through Notebook 05 using the required webcam dataset.

### How to Run the App

```bash
uv run python main.py
uv run python main.py --model tuned_cnn
uv run python main.py --no-camera
uv run python main.py --participant P01-idle
```

Available models: `mobilenet`, `tuned_cnn`, `baseline_cnn`, and `mobilenet_scratch`. The `mobilenet_webcam` option requires the fine-tuned weights.

Other options include `--camera N`, `--threshold 0.70`, `--no-stabilize`, `--camera-alpha 0.25`, and `--no-log`.

Session logs are saved in `results/app_logs/`.

### Application Controls

The application has three modes: Build, Play, and Launcher. Users can switch between modes using keys 1–3 or by hovering the hand cursor over the corresponding dock button for one second.

| Gesture | Build (Add On) | Build (Add Off) | Play | Launcher |
|---|---|---|---|---|
| fist | Create ball | Pick up and move | Grab / move launcher | Aim |
| palm | Create block | — | Release | Fire |
| peace | Create / flip ramp | — | Place launcher | — |
| like | Create platform | — | Enter Launcher mode if launcher exists | Return to Play |
| one | Place object | Cursor | Select | Adjust charge and angle |

- **Ramps and Platforms:** Perform the corresponding gesture and move the hand out of view to fix its position. Return with the `one` gesture to adjust the width, pull away again to lock it, then return with `one` to place it. Other gestures cancel the action.
- **Add Toggle:** When enabled, gestures create new objects. When disabled, existing objects can be moved. Drop a carried object on Delete to remove it.
- **Keyboard Controls:** T (Add), R (flip ramp), C (clear), Space (pause), S (stabilization), B (camera backdrop), M (log marker), H (help), F11 (fullscreen), Esc (quit).
- **Keyboard Fallback:** When using `--no-camera`, hold F (fist), A (palm), V (peace), L (like), or O (one). The mouse acts as the hand cursor. Moving it outside the window is equivalent to pulling the hand away.

### Reproducing the Results

Run the following notebooks in order:

1. [Dataset Preparation](notebooks/01_dataset_preparation.ipynb)
2. [Model Training](notebooks/02a_model_training.ipynb)
3. [MobileNetV3-Small from Scratch](notebooks/02b_mobilenet_scratch.ipynb)
4. [Hyperparameter Tuning](notebooks/03_hyperparameter_tuning.ipynb)
5. [Model Evaluation](notebooks/04_model_evaluation.ipynb)
6. [Webcam and System Evaluation](notebooks/05_webcam_and_system_evaluation.ipynb)

The generated results are saved in `results/`. The webcam dataset is not included in the repository for privacy reasons.

## AI-Use Declaration

| Part | AI Contribution | My Contribution and How I Verified It |
|---|---|---|
| Notebooks 01–05 | Helped improve the notebooks I initially wrote through debugging and suggesting improvements. | I ran the notebooks on my own machine and checked if the results presented in the README matches the generated CSV files. |
| Base Application (`main.py`, `src/`) | Helped improve the base application including model loading, hand tracking, decision layer, physics simulation, and the three modes. | I reviewed and tested the application across all three modes, fixed issues encountered during testing, improved the UI and added other control features. |
| Webcam Data Collection | Assisted in drafting the data collection site. | I made the initial site, tested and improved it myself before deployment and collected webcam images from four consenting participants. |
| Documentation | Assisted in improving and organizing the documentation. | I wrote the initial draft and asked AI to improve the structure then rewrote it again. |

All experimental results were obtained by running the code on my own machine. I take responsibility for the final implementation and contents of the project.

## References

[1] Kapitanov, A., Kvanchiani, K., Nagaev, A., Kraynov, R., Makhliarchuk, A. "HaGRID – HAnd Gesture Recognition Image Dataset," WACV, 2024.

[2] Howard, A., et al. "Searching for MobileNetV3," ICCV, 2019.

[3] Deng, J., et al. "ImageNet: A large-scale hierarchical image database," CVPR, 2009.

[4] Zhang, F., et al. "MediaPipe Hands: On-device Real-time Hand Tracking," arXiv:2006.10214, 2020.

[5] Loshchilov, I., Hutter, F. "Decoupled Weight Decay Regularization," ICLR, 2019.

[6] Dietterich, T. G. "Approximate statistical tests for comparing supervised classification learning algorithms," Neural Computation, 10(7), 1895–1923, 1998.

[7] Blomqvist, V. Pymunk (v7.4), https://www.pymunk.org; pygame-ce (v2.5.8), https://pyga.me.

[8] Google AI Edge. "Hand landmarks detection guide for Python," MediaPipe Solutions documentation, https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python.