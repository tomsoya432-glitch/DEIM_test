from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrainingConfig:
    """GMR-DETR M3FD preset, expanded from the original DEIM-S configuration."""

    # ============================================================
    # 1. Model architecture
    # ============================================================
    model_type: str = "GMRDETR"
    backbone_type: str = "HGNetv2"

    # ---------------- Backbone ----------------
    backbone_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "name": "B0",
        "use_lab": True,
        "return_idx": [1, 2, 3],
        "freeze_at": -1,
        "freeze_norm": False,
        "pretrained": False,
    })
    backbone_ir_kwargs: Dict[str, Any] = field(default_factory=dict)
    backbone_pretrained: Optional[Dict[str, Any]] = field(default_factory=lambda: {
        "path": "/scratch/jzchen/workspace/det/DEIM_test/weights/dfine_s_coco.pth",
        "checkpoint_key": "model",
        "prefix": "backbone.",
    })
    encoder_decoder_pretrained: Optional[Dict[str, Any]] = field(default_factory=lambda: {
        "path": "/scratch/jzchen/workspace/det/DEIM_test/weights/dfine_s_coco.pth",
        "checkpoint_key": "model",
    })

    # ---------------- Dual encoder ----------------
    encoder_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "in_channels": [256, 512, 1024],
        "feat_strides": [8, 16, 32],
        "hidden_dim": 256,
        "nhead": 8,
        "dim_feedforward": 1024,
        "dropout": 0.0,
        "expansion": 0.5,
        "depth_mult": 0.34,
        "act": "silu",
    })
    dual_encoder_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "bgf_reduction": 16,
        "pe_temperature": 10000.0,
    })

    # ---------------- DFINE decoder ----------------
    decoder_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "feat_channels": [256, 256, 256],
        "feat_strides": [8, 16, 32],
        "hidden_dim": 256,
        "num_levels": 3,
        "num_layers": 3,
        "eval_idx": -1,
        "num_queries": 300,
        "num_denoising": 100,
        "label_noise_ratio": 0.5,
        "box_noise_scale": 1.0,
        "reg_max": 32,
        "reg_scale": 4.0,
        "layer_scale": 1,
        "num_points": [3, 6, 3],
        "cross_attn_method": "default",
        "query_select_method": "default",
        "activation": "silu",
        "mlp_act": "silu",
    })

    # ============================================================
    # 2. Loss / criterion / matcher
    # ============================================================
    num_classes: int = 6
    use_focal_loss: bool = True
    eval_spatial_size: Tuple[int, int] = (640, 640)
    remap_mscoco_category: bool = False
    use_dataset_category_mapping: bool = True
    label2category: Optional[Dict[int, int]] = None

    criterion_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "weight_dict": {
            "loss_mal": 1,
            "loss_vfl": 1,
            "loss_bbox": 5,
            "loss_giou": 2,
            "loss_fgl": 0.15,
            "loss_ddf": 1.5,
        },
        "losses": ["mal", "boxes", "local"],
        "alpha": 0.75,
        "gamma": 1.5,
        "reg_max": 32,
    })
    matcher_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "weight_dict": {
            "cost_class": 2,
            "cost_bbox": 5,
            "cost_giou": 2,
        },
        "alpha": 0.25,
        "gamma": 2.0,
    })

    # ============================================================
    # 3. Postprocessor
    # ============================================================
    postprocessor_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "num_top_queries": 300,
    })

    # ============================================================
    # 4. Training schedule
    # ============================================================
    epoches: int = 132
    clip_max_norm: float = 0.1
    use_amp: bool = True
    use_ema: bool = True
    ema_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "decay": 0.999,
        "warmups": 1000,
        "start": 0,
    })
    scaler_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
    })
    checkpoint_freq: int = 4

    # ============================================================
    # 5. Optimizer
    # ============================================================
    optimizer_type: str = "AdamW"
    optimizer_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "lr": 0.00025,
        "betas": [0.9, 0.999],
        "weight_decay": 0.0001,
    })
    param_groups: List[Dict[str, Any]] = field(default_factory=lambda: [
        {
            "params": r"^(?=.*ir_backbone)(?!.*(?:norm|bn)).*$",
            "lr": 0.0001,
        },
        {
            "params": r"^(?=.*vis_backbone)(?!.*(?:norm|bn)).*$",
            "lr": 0.000025,
        },
        {
            "params": r"^(?=.*(?:norm|bn)).*$",
            "weight_decay": 0.0,
        },
    ])

    # ============================================================
    # 6. Learning rate scheduler
    # ============================================================
    lr_scheduler_type: str = "MultiStepLR"
    lr_scheduler_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "milestones": [500],
        "gamma": 0.1,
    })
    warmup_duration: int = 500
    custom_lr_scheduler: Optional[str] = "flatcosine"
    lr_gamma: float = 0.5
    warmup_iter: int = 500
    flat_epoch: int = 64
    no_aug_epoch: int = 12

    # ============================================================
    # 7. Dataset
    # ============================================================
    train_dataset_type: str = "M3FDDataset"
    train_dataset_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "root": "/scratch/jzchen/workspace/det/datasets/M3FD_Detection",
        "split": "train",
        "input_size": [640, 640],
        "train_patch": False,
        "patches_per_epoch": 10000,
        "patch_strategy": "random",
        "min_patch_coverage": 0.0,
    })
    val_dataset_type: str = "M3FDDataset"
    val_dataset_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "root": "/scratch/jzchen/workspace/det/datasets/M3FD_Detection",
        "split": "val",
        "input_size": [640, 640],
    })

    # ============================================================
    # 8. Training transforms
    # ============================================================
    train_transforms: List[Dict[str, Any]] = field(default_factory=lambda: [
        {
            "type": "Mosaic",
            "output_size": 320,
            "rotation_range": 10,
            "translation_range": [0.1, 0.1],
            "scaling_range": [0.5, 1.5],
            "probability": 1.0,
            "fill_value": 0,
            "use_cache": False,
            "max_cached_images": 50,
            "random_pop": True,
        },
        {"type": "RandomPhotometricDistort", "p": 0.5},
        {"type": "RandomZoomOut", "fill": 0},
        {"type": "RandomIoUCrop", "p": 0.8},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "RandomHorizontalFlip"},
        {"type": "Resize", "size": [640, 640]},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
    ])
    train_transforms_policy: Optional[Dict[str, Any]] = field(default_factory=lambda: {
        "name": "stop_epoch",
        "epoch": [4, 64, 120],
        "ops": ["Mosaic", "RandomPhotometricDistort", "RandomZoomOut", "RandomIoUCrop"],
    })
    mosaic_prob: float = 0.5

    # ============================================================
    # 9. Validation transforms
    # ============================================================
    val_transforms: List[Dict[str, Any]] = field(default_factory=lambda: [
        {"type": "Resize", "size": [640, 640]},
    ])

    # ============================================================
    # 10. Dataloader / collate
    # ============================================================
    train_collate_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        "base_size": 640,
        "base_size_repeat": 20,
        "stop_epoch": 120,
        "ema_restart_decay": 0.9999,
        "mixup_prob": 0.5,
        "mixup_epochs": [4, 64],
    })
    val_collate_kwargs: Dict[str, Any] = field(default_factory=dict)
    train_total_batch_size: int = 16
    val_total_batch_size: int = 16
    train_num_workers: int = 8
    val_num_workers: int = 8
    train_drop_last: bool = True
    val_drop_last: bool = False
    train_shuffle: bool = True
    val_shuffle: bool = False

    # ============================================================
    # 11. Runtime
    # ============================================================
    output_dir: str = "./outputs/gmrdetr_hgnetv2_b0_m3fd"
    summary_dir: Optional[str] = None
    resume: Optional[str] = None
    tuning: Optional[str] = None
    device: str = ""
    sync_bn: bool = True
    find_unused_parameters: bool = False
    seed: Optional[int] = None
    last_epoch: int = -1
    print_freq: int = 100
    print_method: str = "builtin"
    print_rank: int = 0


def get_config() -> TrainingConfig:
    return TrainingConfig()
