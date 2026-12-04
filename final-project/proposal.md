# CSC173 Deep Computer Vision Project Proposal

**Student:** Karol Maeve L. Tacang, 2023-0107  
**Date:** December 4, 2026

## 1. Project Title

**Physics Playground: A CNN-Based Hand Gesture-Controlled Interactive Physics Sandbox**

## 2. Problem Statement

Learning physics concepts often benefits from interactive experimentation, but physical lab equipment may be unavailable and most digital simulations rely on mouse and keyboard. This project addresses the computer vision problem of recognizing hand gestures accurately and in real time, using only a standard webcam, to control a virtual physics environment. The system is meant as a supplementary tool for exploring gravity, collisions, and projectile motion.

## 3. Objectives

- Fine-tune a deep model for hand gesture classification, targeting at least 90% accuracy and 0.90 macro F1 on the public test set, and at least 80% accuracy and 0.80 macro F1 on an independent webcam set.
- Build a reproducible training pipeline covering data acquisition, preprocessing, augmentation, training, validation, and evaluation.
- Compare fine-tuned MobileNetV3-Small against a custom CNN trained from scratch in accuracy and efficiency.
- Build a 2D physics sandbox with gesture-based object creation, manipulation, and projectile launching across three modes (property sliders as a stretch goal).
- Evaluate real-world recognition, robustness, latency, and interaction reliability, including the gap between public and webcam performance.

## 4. Dataset Plan

**Source:** HaGRID (Hand Gesture Recognition Image Dataset)

- Official dataset: https://github.com/hukenovs/hagrid
- Reduced-resolution dataset: https://huggingface.co/datasets/cj-mills/hagrid-sample-250k-384p
- Size: about 9,000 public samples plus 600 independent webcam samples. The public subset may be reduced to 500–800 per class if time or storage is limited.

**Classes:**

| HaGRID Label | Gesture | Target Samples |
|---|---|---:|
| `fist` | Closed fist | 1,500 |
| `palm` | Open palm | 1,500 |
| `peace` | Victory sign | 1,500 |
| `like` | Thumbs up | 1,500 |
| `one` | Index finger pointing | 1,500 |
| `no_gesture` | Neutral/other | 1,500 |
| **Total** | | **9,000** |

**Acquisition:** A balanced subset is taken from HaGRID using the reduced-resolution images and annotations. The 600 webcam samples come from five consenting participants (20 per gesture each). The `no_gesture` webcam samples include realistic idle poses, such as resting or partially visible hands.

**Preprocessing:**

- Crop hand regions using bounding-box annotations.
- Resize to 224 × 224 with aspect-ratio padding, then normalize for the pretrained model.
- Augment training data only: moderate rotation, translation, scaling, brightness, and horizontal flipping.
- Filter invalid, ambiguous, and mislabeled samples.

**Dataset Partitioning:**

| Subset | Percentage | Target Samples |
|---|---:|---:|
| Training | 70% | 6,300 |
| Validation | 15% | 1,350 |
| Testing | 15% | 1,350 |
| Independent webcam evaluation | — | 600 |
| **Total** | | **9,600** |

Public splits are separated by subject ID to prevent leakage. Webcam samples are never used for training or tuning, and results are reported in aggregate and per participant.

## 5. Technical Approach

### Architecture Sketch

```text
Webcam Input
     |
     v
MediaPipe Hand Landmarker
     |
     +--------------------+
     |                    |
     v                    v
Hand Crop            Hand Landmarks
     |                    |
     v                    v
MobileNetV3-Small    Cursor Tracking
     |                    |
     v                    |
Temporal Stabilization    |
     |                    |
     +---------+----------+
               |
               v
Context-Aware Gesture Controller <--- Mode Selector (keys / buttons)
               |
               v
2D Physics Simulation (Physics Playground)
```

### Model

- **Proposed:** MobileNetV3-Small fine-tuned from ImageNet weights, with the final layer replaced for six classes. It is lightweight and suited to real-time use.
- **Baseline:** A custom CNN trained from scratch (convolutional, pooling, and fully connected layers).
- Both models share the same splits and preprocessing for a fair comparison.
- **Why a CNN:** Landmark rules alone could classify these gestures. A CNN learns from appearance instead, which lets the project study transfer learning, the public-to-webcam gap, and the accuracy-versus-efficiency trade-off. An optional landmark-based classifier may be added as a third comparison.

| Parameter | Configuration |
|---|---|
| Input / classes | 224 × 224 × 3 / 6 |
| Optimizer | AdamW, learning rate 0.0001 |
| Batch size / epochs | 32 / 10–15 |
| Loss | Cross-entropy |
| Model selection | Validation macro F1 |

Hyperparameters may be adjusted based on validation results.

### Application Functionality

MediaPipe supplies hand landmarks for cursor control, and the CNN classifies the gesture. A controller (a lookup table from mode and gesture to action) maps each gesture to an action in the active mode. Modes are switched with keyboard keys (1 = Build, 2 = Play, 3 = Launcher) or on-screen buttons, so all six gestures stay free for actions.

| Gesture | Build Mode | Play Mode | Launcher Mode |
|---|---|---|---|
| Closed fist | Create ball | Grab object | Charge launcher |
| Open palm | Create block | Release object | Launch projectile |
| Peace sign | Create ramp | Spawn launcher | — |
| Thumbs up | Create platform | Confirm action | Confirm action |
| Pointing | Position cursor | Select object | Aim launcher |
| Neutral/other | No action | No action | No action |

To limit accidental actions, gestures must be held for several frames, low-confidence predictions count as no gesture, and one-shot actions fire only on gesture transitions with a cooldown. The current mode and detected gesture are shown on screen. The physics environment supports gravity, collisions, projectile motion, and default mass and size. Contextual property sliders are a stretch goal.

### Tools

- **PyTorch and Torchvision:** model development, transfer learning, and inference.
- **MediaPipe and OpenCV:** hand landmarks, webcam capture, and preprocessing.
- **Scikit-learn and Matplotlib:** evaluation metrics and plots.
- **Pymunk, Pygame CE, and pygame_gui:** physics, graphics, and interface controls.
- **Hardware:** local machine with an NVIDIA RTX 3060 and a standard webcam, with CPU inference as a fallback.

### Evaluation

| Metric | Purpose |
|---|---|
| Accuracy, macro F1, precision, recall | Overall and per-class recognition performance |
| Confusion matrix | Commonly misclassified gestures |
| Training and validation loss | Convergence and overfitting |
| Training time, model size, inference latency | Computational efficiency |
| Frames per second | Real-time responsiveness |
| Task completion rate | Interaction reliability |
| Unintended activation rate | Accidental or incorrect actions |

Robustness tests vary lighting, hand orientation, camera distance, and user. Temporal stabilization is evaluated by comparing runs with and without it. Task completion is measured with scripted tasks, such as building a ramp and rolling a ball down it, or launching a projectile at a block.

### Feasibility and Timeline

The project relies on transfer learning, a pretrained landmark extractor, and an existing physics engine, with scope limited to six predefined gestures and 2D rigid-body simulation. The system is built in layers (Build, Play, Launcher, then sliders) so a working demo exists at each stage. If time runs short, sliders are dropped first, then Launcher Mode.

| Date | Planned Activity |
|---|---|
| December 4–5 | Environment setup, dataset acquisition, and preprocessing |
| December 6–7 | Baseline CNN training and MobileNetV3 fine-tuning |
| December 8 | Model evaluation and real-time gesture recognition |
| December 9–10 | Physics simulation, Build Mode, and Play Mode |
| December 11–12 | Launcher Mode, temporal stabilization, integration, and sliders (stretch goal) |
| December 13 | Independent webcam evaluation and robustness testing |
| December 14 | Error analysis, debugging, and refinement |
| December 15 | Documentation, repository, and presentation (target completion) |
| December 16 | Final submission and demonstration (buffer day) |

Progress, configurations, and results will be recorded in an experiment log.

## 6. Expected Challenges & Mitigations

| Challenge | Proposed Solution |
|---|---|
| Limited data and overfitting | Use a balanced public subset, transfer learning, augmentation, and validation-based model selection. |
| Similar-looking gestures | Analyze errors and apply confidence thresholds and temporal stabilization. |
| Ambiguous `no_gesture` class | Inspect public `no_gesture` images and include realistic idle poses in webcam samples. |
| Lighting, orientation, and distance variation | Use augmentation and run robustness tests. |
| Public-to-webcam domain gap | Use consistent cropping and preprocessing, and evaluate on independent webcam data. |
| Dataset bias across skin tones, hand sizes, and lighting | Report per-participant and per-lighting results, noting that five participants cannot fully characterize bias. |
| Users who cannot form the gestures | Keep keyboard and mouse input as a fallback. |
| Unintended or repeated activation | Use transition detection, cooldowns, and mode-based controls. |
| Hand-tracking failure or occlusion | Suspend gesture actions when detection is unreliable. |
| Real-time performance | Use a lightweight CNN, run inference in a separate thread or every few frames. |
| Limited development time | Build in layers, prioritize core features, and treat sliders and air drawing as optional. |
| Data privacy | Obtain consent, process frames locally, use anonymous IDs, and keep only hand-region images. |
| Reproducibility | Document splits, random seeds, dependencies, configurations, and evaluation procedures. |