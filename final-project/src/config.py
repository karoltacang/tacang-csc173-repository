"""Shared settings for the Physics Playground application."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'models'
DATA = ROOT / 'datasets'
LOGS = ROOT / 'results' / 'app_logs'

# Class order must match datasets/class_mapping.json (ImageFolder order).
_mapping_file = DATA / 'class_mapping.json'
if _mapping_file.is_file():
    _mapping = json.loads(_mapping_file.read_text())
    CLASSES = sorted(_mapping, key=_mapping.get)
else:
    CLASSES = ['fist', 'like', 'no_gesture', 'one', 'palm', 'peace']
NEUTRAL = 'no_gesture'

# Classifier checkpoints that the app can load: name -> (architecture, file).
CHECKPOINTS = {
    'mobilenet': ('mobilenet', 'mobilenet.pth'),
    'tuned_cnn': ('baseline_cnn', 'baseline_cnn_tuned.pth'),
    'baseline_cnn': ('baseline_cnn', 'baseline_cnn.pth'),
    'mobilenet_scratch': ('mobilenet', 'mobilenet_scratch.pth'),
    'mobilenet_webcam': ('mobilenet', 'mobilenet_webcam.pth'),
    'tuned_cnn_webcam': ('baseline_cnn', 'baseline_cnn_webcam.pth'),
}
DEFAULT_MODEL = 'mobilenet'

# Preprocessing; must match Notebook 01 and 02.
IMAGE_SIZE = 224
CROP_PAD = 0.15            # context margin used for HaGRID crops
LANDMARK_EXPAND = 0.10     # landmark boxes are tighter than HaGRID boxes
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# MediaPipe hand landmarker.
HAND_MODEL = MODELS / 'hand_landmarker.task'
HAND_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
                  'hand_landmarker/float16/latest/hand_landmarker.task')
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Decision layer: confidence rejection and temporal stabilization.
CONFIDENCE_THRESHOLD = 0.70   # below this the prediction counts as no_gesture
SMOOTHING_WINDOW = 5          # frames of probabilities averaged
HOLD_FRAMES = 4               # frames a gesture must persist to become stable
ACTION_COOLDOWN_S = 0.6       # minimum time between two one-shot actions
NO_HAND_GRACE_FRAMES = 3      # frames without a hand before actions are suspended

# Cursor mapping: the central part of the camera frame covers the whole screen.
CURSOR_MARGIN = 0.12
CURSOR_SMOOTHING = 0.35       # exponential moving average weight of the new point

# Camera feed shown behind the sandbox (0 = off). B cycles through the levels.
CAMERA_ALPHA_LEVELS = [0.0, 0.25, 0.5]
CAMERA_ALPHA = 0.25

# Window and physics.
SCREEN_W, SCREEN_H = 1280, 720
DOCK_H = 100                  # height of the button dock under the play area
SIDEBAR_W = 280               # camera, probabilities and help live in this right column

# Ramps and platforms: snapping keeps small hand movements from nudging them.
SNAP_GRID = 20                # positions and widths snap to this many pixels
SNAP_FLOOR = 30               # closer than this to the floor = sits on the floor
SNAP_JOIN = 40                # ramp top this close to a platform end = they join
WIDTH_RANGE = (100, 600)      # min and max width when resizing
# Ramps and platforms: pulling the hand out of view is the step between gestures.
AWAY_S = 0.3                  # hand gone this long = pulled away (shorter = tracking glitch)
REWIND_S = 0.2                # on pull-away, use where the hand was this long before it left
REENTRY_S = 0.2               # ignore gestures this long after the hand comes back
FPS = 60
GRAVITY = (0, 900)            # pixels / s^2, y grows downwards
LAUNCH_MIN_SPEED = 300
LAUNCH_MAX_SPEED = 1400
CHARGE_SPAN_PX = 400         # hand movement (right = more) from empty to full launcher power
AIM_SPAN_PX = 300            # hand movement (up = higher) that tilts the barrel 90 degrees

MODES = ['Build', 'Play', 'Launcher']

# Gesture that confirms placing a new object in Build mode (Add ON).
PLACE_GESTURE = 'one'

# Seconds the hand cursor must rest on an on-screen button to press it.
DWELL_S = 1.0

# Gesture -> action for each mode (the context-aware controller).
# Build mode has two sub-modes switched by the Add toggle:
#   'Build'      (Add ON)  the gesture picks a shape; it follows the hand and
#                          is placed when the gesture is released.
#   'Build-move' (Add OFF) a fist picks up an existing object; releasing the
#                          fist puts it down at the new position.
ACTIONS = {
    'Build': {
        'fist': 'create_ball',
        'palm': 'create_block',
        'peace': 'create_ramp',
        'like': 'create_platform',
        'one': 'place',
    },
    'Build-move': {
        'fist': 'move',
        'one': 'cursor',
    },
    'Play': {
        'fist': 'grab',
        'palm': 'release',
        'peace': 'spawn_launcher',
        'like': 'confirm',
        'one': 'select',
    },
    'Launcher': {
        'fist': 'aim',
        'palm': 'launch',
        'like': 'confirm',
        'one': 'charge',
    },
}
# Actions that fire once when the gesture starts; the rest act while held.
ONE_SHOT = {'create_ball', 'create_block', 'create_ramp', 'create_platform',
            'release', 'spawn_launcher', 'confirm', 'launch'}