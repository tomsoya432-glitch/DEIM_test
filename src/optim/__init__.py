"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from .ema import ModelEMA
from .optim import (
    AdamW,
    SGD,
    Adam,
    MultiStepLR,
    CosineAnnealingLR,
    OneCycleLR,
    LambdaLR,
)
from .amp import GradScaler
from .warmup import Warmup, LinearWarmup
from .lr_scheduler import FlatCosineLRScheduler
