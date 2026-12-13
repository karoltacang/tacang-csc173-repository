"""Webcam capture, MediaPipe hand localization and CNN gesture classification.

The pipeline runs in a background thread so that the physics window keeps a
steady frame rate. The UI reads only the most recent result.
"""
import threading
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import torch

from . import config
from .models import load_classifier
from .preprocessing import crop_hand, landmark_box, to_tensor

# Landmarks used for the cursor: wrist and the four finger bases (palm centre).
# The palm centre stays put when the hand changes from "one" to "fist", so
# grabbing does not make the cursor jump.
PALM_POINTS = (0, 5, 9, 13, 17)
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


@dataclass
class GestureFrame:
    """One processed camera frame."""
    timestamp: float
    hand_present: bool = False
    probs: np.ndarray | None = None          # softmax over config.CLASSES
    cursor: tuple[float, float] | None = None  # normalized 0..1 screen position
    landmarks: list | None = None            # normalized (x, y) for drawing
    preview: np.ndarray | None = None        # small mirrored RGB frame
    background: np.ndarray | None = None     # full mirrored RGB frame for the backdrop
    crop: np.ndarray | None = None           # 224x224 crop fed to the CNN
    detect_ms: float = 0.0
    classify_ms: float = 0.0
    camera_fps: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def raw_label(self):
        if self.probs is None:
            return None
        return config.CLASSES[int(np.argmax(self.probs))]

    @property
    def raw_conf(self):
        return 0.0 if self.probs is None else float(np.max(self.probs))


def ensure_hand_model():
    """Download the MediaPipe hand landmarker model once."""
    path = config.HAND_MODEL
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print('Downloading MediaPipe hand landmarker to', path)
        urllib.request.urlretrieve(config.HAND_MODEL_URL, path)
    return path


def map_cursor(nx, ny, margin=config.CURSOR_MARGIN):
    """Map the central region of the camera frame onto the full screen."""
    span = 1 - 2 * margin
    return (min(1.0, max(0.0, (nx - margin) / span)),
            min(1.0, max(0.0, (ny - margin) / span)))


class GestureEngine(threading.Thread):
    """Background thread: camera -> MediaPipe -> crop -> CNN -> GestureFrame."""

    def __init__(self, model_name=config.DEFAULT_MODEL, camera=0, width=640, height=480,
                 preview_width=256):
        super().__init__(daemon=True)
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.cv2, self.mp = cv2, mp
        self.model, self.device = load_classifier(model_name)
        self.model_name = model_name
        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open camera {camera}; try --camera 1 or --no-camera')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.preview_width = preview_width
        self._latest = GestureFrame(timestamp=time.time())
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t0 = time.perf_counter()
        self._cursor = None

    # Public API -----------------------------------------------------------
    def latest(self):
        with self._lock:
            return self._latest

    def stop(self):
        self._stop.set()

    # Processing ------------------------------------------------------------
    @torch.inference_mode()
    def classify(self, crop):
        x = to_tensor(crop).to(self.device)
        return torch.softmax(self.model(x).float(), 1)[0].cpu().numpy()

    def process(self, frame_bgr):
        cv2 = self.cv2
        frame = cv2.cvtColor(cv2.flip(frame_bgr, 1), cv2.COLOR_BGR2RGB)  # mirror view
        H, W = frame.shape[:2]
        out = GestureFrame(timestamp=time.time())

        t = time.perf_counter()
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
        ts_ms = int((time.perf_counter() - self._t0) * 1000)
        result = self.landmarker.detect_for_video(mp_image, ts_ms)
        out.detect_ms = (time.perf_counter() - t) * 1000

        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            out.landmarks = [(p.x, p.y) for p in lms]
            crop = crop_hand(frame, landmark_box(lms, W, H))
            if crop is not None:
                t = time.perf_counter()
                out.probs = self.classify(crop)
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                out.classify_ms = (time.perf_counter() - t) * 1000
                out.crop = np.asarray(crop)
                out.hand_present = True
                cx = float(np.mean([lms[i].x for i in PALM_POINTS]))
                cy = float(np.mean([lms[i].y for i in PALM_POINTS]))
                target = map_cursor(cx, cy)
                if self._cursor is None:
                    self._cursor = target
                a = config.CURSOR_SMOOTHING
                self._cursor = (self._cursor[0] + a * (target[0] - self._cursor[0]),
                                self._cursor[1] + a * (target[1] - self._cursor[1]))
                out.cursor = self._cursor
        else:
            self._cursor = None

        scale = self.preview_width / W
        out.preview = cv2.resize(frame, (self.preview_width, int(H * scale)))
        out.background = frame
        return out

    def run(self):
        last = time.perf_counter()
        fps = 0.0
        try:
            while not self._stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                out = self.process(frame)
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - last)) if fps else 1.0 / max(1e-6, now - last)
                last = now
                out.camera_fps = fps
                with self._lock:
                    self._latest = out
        finally:
            self.cap.release()
            self.landmarker.close()
