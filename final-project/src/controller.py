"""Decision layer: confidence rejection, temporal stabilization and the
context-aware gesture-to-action controller."""
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import config


class Stabilizer:
    """Turns noisy per-frame probabilities into a stable gesture.

    1. Probabilities are averaged over the last `window` frames
    2. If the averaged top probability is below `threshold`, the frame counts as no_gesture (confidence rejection)
    3. A gesture becomes stable only after it has won `hold` consecutive frames.
    4. If the hand is lost for `grace` frames, the state resets to no_gesture

    With enabled=False every frame's argmax is used directly (the "raw"
    condition for the stabilization experiment).
    """

    def __init__(self, window=config.SMOOTHING_WINDOW, threshold=config.CONFIDENCE_THRESHOLD, hold=config.HOLD_FRAMES, grace=config.NO_HAND_GRACE_FRAMES, enabled=True):
        self.window, self.threshold, self.hold, self.grace = window, threshold, hold, grace
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.window)
        self.candidate = config.NEUTRAL
        self.count = 0
        self.missing = 0
        self.stable = config.NEUTRAL
        self.confidence = 0.0

    def update(self, hand_present, probs):
        if not hand_present or probs is None:
            self.missing += 1
            if self.missing >= (self.grace if self.enabled else 1):
                self.history.clear()
                self.candidate, self.count = config.NEUTRAL, 0
                self.stable, self.confidence = config.NEUTRAL, 0.0
            return self.stable
        self.missing = 0

        if not self.enabled:
            idx = int(np.argmax(probs))
            self.stable, self.confidence = config.CLASSES[idx], float(probs[idx])
            return self.stable

        self.history.append(np.asarray(probs, dtype=np.float32))
        avg = np.mean(self.history, axis=0)
        idx = int(np.argmax(avg))
        label, conf = config.CLASSES[idx], float(avg[idx])
        if conf < self.threshold:
            label = config.NEUTRAL
        if label == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = label, 1
        if self.count >= self.hold:
            self.stable, self.confidence = self.candidate, conf
        return self.stable


class GestureController:
    """Maps (mode, stable gesture) to actions.

    One-shot actions fire once on the transition into a gesture, subject to a
    cooldown. Continuous actions (cursor, grab, aim, charge) are active while
    the gesture is held.
    """

    def __init__(self, cooldown=config.ACTION_COOLDOWN_S, enabled=True):
        self.cooldown = cooldown
        self.enabled = enabled
        self.previous = config.NEUTRAL
        self.last_fire = -1e9

    def update(self, mode, gesture, now=None):
        """Return (one_shot_actions, continuous_action)."""
        now = time.monotonic() if now is None else now
        action = config.ACTIONS[mode].get(gesture)
        fired = []
        if gesture != self.previous and action in config.ONE_SHOT:
            if not self.enabled or now - self.last_fire >= self.cooldown:
                fired.append(action)
                self.last_fire = now
        self.previous = gesture
        continuous = action if action and action not in config.ONE_SHOT else None
        return fired, continuous


class SessionLogger:
    """Per-frame CSV log for offline evaluation.

    Each row stores the raw probabilities, so the same recording can be
    replayed through Stabilizer with different settings (raw vs stabilized)
    in the evaluation notebook.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['time', 'mode', 'hand_present', 'raw_label', 'raw_conf', 'stable',
                              'actions', 'continuous', 'detect_ms', 'classify_ms', 'camera_fps',
                              'app_fps', 'marker'] + [f'p_{c}' for c in config.CLASSES])

    def log(self, frame, mode, stable, actions, continuous, app_fps, marker=''):
        probs = frame.probs if frame.probs is not None else [np.nan] * len(config.CLASSES)
        self.writer.writerow([f'{frame.timestamp:.4f}', mode, int(frame.hand_present), frame.raw_label or '',
                              f'{frame.raw_conf:.4f}', stable, '|'.join(actions), continuous or '',
                              f'{frame.detect_ms:.2f}', f'{frame.classify_ms:.2f}', f'{frame.camera_fps:.1f}',
                              f'{app_fps:.1f}', marker] + [f'{p:.5f}' for p in probs])

    def close(self):
        self.file.close()
