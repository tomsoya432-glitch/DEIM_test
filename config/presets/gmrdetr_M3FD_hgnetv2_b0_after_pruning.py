"""Fine-tune preset for structured-pruned GMR-DETR M3FD (hgnetv2_b0).

模型结构、数据集不变，只覆盖剪枝后微调相关的设置：
  - 更低的 lr（约原始训练的 1/5）与独立 output_dir
  - 适配短周期的 flat-cosine schedule（默认 12 epoch）
  - 关闭 Mosaic / MixUp / 多尺度训练，仅保留 Resize + Flip
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .gmrdetr_M3FD_hgnetv2_b0 import TrainingConfig as _BaseConfig


@dataclass
class TrainingConfig(_BaseConfig):
    # 微调从剪枝 checkpoint 初始化，不再需要原始预训练路径
    backbone_pretrained: Optional[Dict[str, Any]] = None
    encoder_decoder_pretrained: Optional[Dict[str, Any]] = None

    epoches: int = 12
    output_dir: str = './outputs/gmrdetr_hgnetv2_b0_m3fd_after_pruning'

    # lr 约为原始训练的 1/5，保持 ir/vis backbone 的 lr 比例
    optimizer_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "lr": 0.00005,
        "betas": [0.9, 0.999],
        "weight_decay": 0.0001,
    })
    param_groups: List[Dict[str, Any]] = field(default_factory=lambda: [
        {
            "params": r"^(?=.*ir_backbone)(?!.*(?:norm|bn)).*$",
            "lr": 0.00002,
        },
        {
            "params": r"^(?=.*vis_backbone)(?!.*(?:norm|bn)).*$",
            "lr": 0.000005,
        },
        {
            "params": r"^(?=.*(?:norm|bn)).*$",
            "weight_decay": 0.0,
        },
    ])

    # FlatCosineLR: 100 iter warmup, epoch 0~2 flat, 2~10 cosine decay,
    # 最后 2 epoch no-aug 且保持 min lr
    custom_lr_scheduler: Optional[str] = "flatcosine"
    lr_gamma: float = 0.1
    warmup_iter: int = 100
    warmup_duration: int = 100
    flat_epoch: int = 2
    no_aug_epoch: int = 2

    ema_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "decay": 0.999,
        "warmups": 200,
        "start": 0,
    })

    # 轻量增强：去掉 Mosaic / RandomPhotometricDistort / RandomZoomOut / RandomIoUCrop
    train_transforms: List[Dict[str, Any]] = field(default_factory=lambda: [
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "RandomHorizontalFlip"},
        {"type": "Resize", "size": [640, 640]},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
    ])
    train_transforms_policy: Optional[Dict[str, Any]] = None
    mosaic_prob: float = -0.1

    # 关闭 MixUp 和多尺度训练
    train_collate_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "base_size": 640,
        "base_size_repeat": None,
        "stop_epoch": None,
        "ema_restart_decay": 0.9999,
        "mixup_prob": 0.0,
        "mixup_epochs": [0, 0],
    })


def get_config() -> TrainingConfig:
    return TrainingConfig()
