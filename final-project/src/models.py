"""Gesture classifier architectures and checkpoint loading (same as Notebook 02)."""
import torch
from torch import nn
from torchvision import models

from . import config


class BaselineCNN(nn.Module):
    """Three-block CNN trained from scratch (Notebook 02 baseline)."""

    def __init__(self, num_classes=6):
        super().__init__()
        blocks = []
        for cin, cout in [(3, 32), (32, 64), (64, 128)]:
            blocks.extend([nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                           nn.ReLU(inplace=True), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128, 128), nn.ReLU(inplace=True),
                                        nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch, num_classes=len(config.CLASSES)):
    if arch == 'baseline_cnn':
        return BaselineCNN(num_classes)
    if arch == 'mobilenet':
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    raise ValueError(f'Unknown architecture: {arch}')


def load_classifier(name=config.DEFAULT_MODEL, device=None):
    """Load a trained checkpoint by its short name (see config.CHECKPOINTS)."""
    if name not in config.CHECKPOINTS:
        raise ValueError(f'Unknown model {name!r}; choose from {list(config.CHECKPOINTS)}')
    arch, filename = config.CHECKPOINTS[name]
    path = config.MODELS / filename
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found; train it in Notebook 02/03 first')
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(arch)
    # weights_only avoids executing arbitrary pickled code.
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(device).eval(), device
