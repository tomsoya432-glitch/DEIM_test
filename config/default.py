from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrainingConfig:
    model_type: str = 'DEIM'
    backbone_type: str = 'HGNetv2'
    backbone_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'pretrained': True,
        'local_model_dir': '../RT-DETR-main/D-FINE/weight/hgnetv2/',
    })
    backbone_ir_kwargs: Dict[str, Any] = field(default_factory=dict)
    dual_encoder_kwargs: Dict[str, Any] = field(default_factory=dict)
    backbone_pretrained: Optional[Dict[str, Any]] = None
    encoder_decoder_pretrained: Optional[Dict[str, Any]] = None
    encoder_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'in_channels': [512, 1024, 2048],
        'feat_strides': [8, 16, 32],
        'hidden_dim': 256,
        'use_encoder_idx': [2],
        'num_encoder_layers': 1,
        'nhead': 8,
        'dim_feedforward': 1024,
        'dropout': 0.,
        'enc_act': 'gelu',
        'expansion': 1.0,
        'depth_mult': 1,
        'act': 'silu',
    })
    decoder_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'feat_channels': [256, 256, 256],
        'feat_strides': [8, 16, 32],
        'hidden_dim': 256,
        'num_levels': 3,
        'num_layers': 6,
        'eval_idx': -1,
        'num_queries': 300,
        'num_denoising': 100,
        'label_noise_ratio': 0.5,
        'box_noise_scale': 1.0,
        'reg_max': 32,
        'reg_scale': 4.,
        'layer_scale': 1,
        'num_points': [3, 6, 3],
        'cross_attn_method': 'default',
        'query_select_method': 'default',
    })

    num_classes: int = 80
    use_focal_loss: bool = True
    eval_spatial_size: Tuple[int, int] = (640, 640)
    remap_mscoco_category: bool = True
    use_dataset_category_mapping: bool = False
    label2category: Optional[Dict[int, int]] = None
    criterion_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'weight_dict': {'loss_vfl': 1, 'loss_bbox': 5, 'loss_giou': 2, 'loss_fgl': 0.15, 'loss_ddf': 1.5},
        'losses': ['vfl', 'boxes', 'local'],
        'alpha': 0.75,
        'gamma': 2.0,
        'reg_max': 32,
    })
    matcher_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'weight_dict': {'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2},
        'alpha': 0.25,
        'gamma': 2.0,
    })
    postprocessor_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'num_top_queries': 300,
    })

    epoches: int = 72
    clip_max_norm: float = 0.1
    use_amp: bool = False
    use_ema: bool = False
    ema_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'decay': 0.9999,
        'warmups': 1000,
        'start': 0,
    })
    scaler_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
    })
    checkpoint_freq: int = 12

    optimizer_type: str = 'AdamW'
    optimizer_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'lr': 0.00025,
        'betas': [0.9, 0.999],
        'weight_decay': 0.000125,
    })
    param_groups: List[Dict[str, Any]] = field(default_factory=lambda: [
        {'params': '^(?=.*backbone)(?!.*norm).*$', 'lr': 0.0000125},
        {'params': '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn)).*$', 'weight_decay': 0.},
    ])
    lr_scheduler_type: str = 'MultiStepLR'
    lr_scheduler_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'milestones': [500],
        'gamma': 0.1,
    })
    warmup_duration: int = 500
    custom_lr_scheduler: Optional[str] = 'flatcosine'
    lr_gamma: float = 1
    warmup_iter: int = 500
    flat_epoch: int = 4000000
    no_aug_epoch: int = 0

    train_dataset_type: str = 'CocoDetection'
    train_dataset_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'img_folder': '/datassd/COCO/train2017/',
        'ann_file': '/datassd/COCO/annotations/instances_train2017.json',
        'return_masks': False,
    })
    val_dataset_type: str = 'CocoDetection'
    val_dataset_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'img_folder': '/datassd/COCO/val2017/',
        'ann_file': '/datassd/COCO/annotations/instances_val2017.json',
        'return_masks': False,
    })
    train_transforms: List[Dict[str, Any]] = field(default_factory=lambda: [
        {'type': 'RandomPhotometricDistort', 'p': 0.5},
        {'type': 'RandomZoomOut', 'fill': 0},
        {'type': 'RandomIoUCrop', 'p': 0.8},
        {'type': 'SanitizeBoundingBoxes', 'min_size': 1},
        {'type': 'RandomHorizontalFlip'},
        {'type': 'Resize', 'size': [640, 640]},
        {'type': 'SanitizeBoundingBoxes', 'min_size': 1},
        {'type': 'ConvertPILImage', 'dtype': 'float32', 'scale': True},
        {'type': 'ConvertBoxes', 'fmt': 'cxcywh', 'normalize': True},
    ])
    train_transforms_policy: Dict[str, Any] = field(default_factory=lambda: {
        'name': 'stop_epoch',
        'epoch': 72,
        'ops': ['Mosaic', 'RandomPhotometricDistort', 'RandomZoomOut', 'RandomIoUCrop'],
    })
    mosaic_prob: float = -0.1
    val_transforms: List[Dict[str, Any]] = field(default_factory=lambda: [
        {'type': 'Resize', 'size': [640, 640]},
        {'type': 'ConvertPILImage', 'dtype': 'float32', 'scale': True},
    ])
    train_collate_kwargs: Dict[str, Any] = field(default_factory=lambda: {
        'base_size': 640,
        'base_size_repeat': 3,
        'stop_epoch': 72,
    })
    val_collate_kwargs: Dict[str, Any] = field(default_factory=dict)
    train_total_batch_size: int = 32
    val_total_batch_size: int = 64
    train_num_workers: int = 4
    val_num_workers: int = 4
    train_drop_last: bool = True
    val_drop_last: bool = False
    train_shuffle: bool = True
    val_shuffle: bool = False

    output_dir: str = './logs'
    summary_dir: Optional[str] = None
    resume: Optional[str] = None
    tuning: Optional[str] = None
    device: str = ''
    sync_bn: bool = True
    find_unused_parameters: bool = False
    seed: Optional[int] = None
    last_epoch: int = -1
    print_freq: int = 100
    print_method: str = 'builtin'
    print_rank: int = 0
