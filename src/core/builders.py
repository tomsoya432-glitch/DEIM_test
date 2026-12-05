import re

import torch
import torch.optim as optim


def _get_transform_types():
    from ..data.transforms._transforms import (
        RandomPhotometricDistort, RandomZoomOut, RandomHorizontalFlip,
        Resize, SanitizeBoundingBoxes, RandomIoUCrop, ConvertPILImage,
        ConvertBoxes, PadToSize, RandomCrop, Normalize, EmptyTransform,
    )
    from ..data.transforms.mosaic import Mosaic
    return {
        'RandomPhotometricDistort': RandomPhotometricDistort,
        'RandomZoomOut': RandomZoomOut,
        'RandomHorizontalFlip': RandomHorizontalFlip,
        'Resize': Resize,
        'SanitizeBoundingBoxes': SanitizeBoundingBoxes,
        'RandomIoUCrop': RandomIoUCrop,
        'ConvertPILImage': ConvertPILImage,
        'ConvertBoxes': ConvertBoxes,
        'PadToSize': PadToSize,
        'RandomCrop': RandomCrop,
        'Normalize': Normalize,
        'Mosaic': Mosaic,
        'EmptyTransform': EmptyTransform,
    }


def build_transforms(specs, policy=None, mosaic_prob=-0.1):
    from ..data.transforms.container import Compose
    if specs is None:
        return Compose(transforms=None, policy=policy, mosaic_prob=mosaic_prob)
    transform_types = _get_transform_types()
    transforms = []
    for spec in specs:
        spec = dict(spec)
        name = spec.pop('type')
        transforms.append(transform_types[name](**spec))
    return Compose(transforms=transforms, policy=policy, mosaic_prob=mosaic_prob)


def _build_backbone(cfg, overrides=None):
    from ..models.backbone import HGNetv2

    if cfg.backbone_type != 'HGNetv2':
        raise ValueError(f'Unknown backbone_type: {cfg.backbone_type}')
    kwargs = dict(cfg.backbone_kwargs)
    kwargs.update(overrides or {})
    return HGNetv2(**kwargs)


def _build_detector(cfg, backbone, encoder, decoder, ir_backbone=None):
    from ..models import DEIM, gmrdetr

    if cfg.model_type == 'DEIM':
        return DEIM(backbone=backbone, encoder=encoder, decoder=decoder)
    if cfg.model_type == 'GMRDETR':
        if ir_backbone is None:
            raise ValueError('GMRDETR 需要独立的 IR backbone。')
        return gmrdetr(
            vis_backbone=backbone,
            ir_backbone=ir_backbone,
            encoder=encoder,
            decoder=decoder,
        )
    raise ValueError(f'Unknown model_type: {cfg.model_type}')


def _checkpoint_state_dict(path, checkpoint_key=None, prefix=''):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint
    for key in (checkpoint_key or '').split('.'):
        if key:
            state = state[key]
    if prefix:
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    return {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}


def _load_backbone_pretrained(cfg, backbone, ir_backbone=None):
    spec = cfg.backbone_pretrained
    if not spec:
        return
    state = _checkpoint_state_dict(spec['path'], spec.get('checkpoint_key'), spec.get('prefix', ''))
    for name, module in (('VIS', backbone), ('IR', ir_backbone)):
        if module is None:
            continue
        model_state = module.state_dict()
        compatible = {
            k: v for k, v in state.items()
            if k in model_state and model_state[k].shape == v.shape
        }
        if not compatible:
            raise ValueError(f'{spec["path"]} 中没有可加载到 {name} backbone 的权重。')
        module.load_state_dict(compatible, strict=False)
        print(f'{name} backbone pretrained: {len(compatible)}/{len(model_state)}')


def _load_encoder_decoder_pretrained(cfg, model):
    spec = cfg.encoder_decoder_pretrained
    if not spec:
        return
    state = _checkpoint_state_dict(spec['path'], spec.get('checkpoint_key'), spec.get('prefix', ''))
    model_state = model.state_dict()

    def checkpoint_key(key):
        if key in state:
            return key
        if key.startswith('encoder.downsample_convs.'):
            parts = key.split('.')
            parts.insert(3, '0')
            key = '.'.join(parts)
        key = key.replace('.path1.', '.conv1.').replace('.path2.', '.conv2.')
        key = key.replace('.blocks.', '.bottlenecks.')
        key = key.replace('.branch3.', '.conv1.').replace('.branch1.', '.conv2.')
        return key.replace('.pointwise.', '.cv1.').replace('.depthwise.', '.cv2.')

    compatible = {}
    for key, value in model_state.items():
        if not (key.startswith('encoder.') or key.startswith('decoder.')):
            continue
        source_key = checkpoint_key(key)
        if source_key in state and state[source_key].shape == value.shape:
            compatible[key] = state[source_key]
    if not compatible:
        raise ValueError(f'{spec["path"]} 中没有可加载的 encoder/decoder 权重。')
    model.load_state_dict(compatible, strict=False)
    encoder_keys = [k for k in model_state if k.startswith('encoder.')]
    decoder_keys = [k for k in model_state if k.startswith('decoder.')]
    print(
        f'Encoder pretrained: {sum(k in compatible for k in encoder_keys)}/{len(encoder_keys)}; '
        f'Decoder pretrained: {sum(k in compatible for k in decoder_keys)}/{len(decoder_keys)}'
    )


def build_model(cfg):
    from ..models.encoder import DualHybridEncoder, HybridEncoder
    from ..models.decoder import DFINETransformer

    if cfg.model_type not in ('DEIM', 'GMRDETR'):
        raise ValueError(f'Unknown model_type: {cfg.model_type}')

    backbone = _build_backbone(cfg)
    ir_backbone = None
    if cfg.model_type == 'GMRDETR':
        ir_backbone = _build_backbone(cfg, cfg.backbone_ir_kwargs)
        encoder_kwargs = {
            'in_channels': cfg.encoder_kwargs['in_channels'],
            'feat_strides': cfg.encoder_kwargs['feat_strides'],
            'hidden_dim': cfg.encoder_kwargs['hidden_dim'],
            'nhead': cfg.encoder_kwargs.get('nhead', 8),
            'dim_feedforward': cfg.encoder_kwargs.get('dim_feedforward', 1024),
            'dropout': cfg.encoder_kwargs.get('dropout', 0.0),
            'expansion': cfg.encoder_kwargs.get('expansion', 1.0),
            'depth_mult': cfg.encoder_kwargs.get('depth_mult', 1.0),
            'act': cfg.encoder_kwargs.get('act', 'silu'),
        }
        encoder_kwargs.update(cfg.dual_encoder_kwargs)
        encoder = DualHybridEncoder(**encoder_kwargs)
    else:
        encoder = HybridEncoder(eval_spatial_size=cfg.eval_spatial_size, **cfg.encoder_kwargs)

    decoder = DFINETransformer(
        num_classes=cfg.num_classes,
        eval_spatial_size=cfg.eval_spatial_size,
        **cfg.decoder_kwargs,
    )
    model = _build_detector(cfg, backbone, encoder, decoder, ir_backbone)
    _load_backbone_pretrained(cfg, backbone, ir_backbone)
    _load_encoder_decoder_pretrained(cfg, model)
    return model


def build_criterion(cfg):
    from ..models.criterion import DEIMCriterion, HungarianMatcher

    matcher = HungarianMatcher(
        weight_dict=cfg.matcher_kwargs['weight_dict'],
        use_focal_loss=cfg.use_focal_loss,
        alpha=cfg.matcher_kwargs.get('alpha', 0.25),
        gamma=cfg.matcher_kwargs.get('gamma', 2.0),
    )
    return DEIMCriterion(matcher=matcher, num_classes=cfg.num_classes, **cfg.criterion_kwargs)


def build_postprocessor(cfg, label2category=None):
    from ..models.postprocessor import PostProcessor
    mapping = cfg.label2category if label2category is None else label2category
    return PostProcessor(
        num_classes=cfg.num_classes,
        use_focal_loss=cfg.use_focal_loss,
        remap_mscoco_category=cfg.remap_mscoco_category,
        label2category=mapping,
        **cfg.postprocessor_kwargs,
    )


def build_deploy_model(cfg, checkpoint=None, with_postprocessor=True):
    from torch import nn

    cfg.backbone_kwargs['pretrained'] = False
    cfg.backbone_ir_kwargs['pretrained'] = False
    model = build_model(cfg)
    postprocessor = build_postprocessor(cfg) if with_postprocessor else None
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        weights = state['ema']['module'] if 'ema' in state else state['model']
        model.load_state_dict(weights)

    class DeployModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model.deploy()
            self.postprocessor = postprocessor.deploy() if postprocessor is not None else None

        def forward(self, images, orig_target_sizes=None):
            outputs = self.model(images)
            if self.postprocessor is None:
                return outputs['pred_logits'], outputs['pred_boxes']
            return self.postprocessor(outputs, orig_target_sizes)

    return DeployModel().eval()


def get_optim_params(param_groups_specs, model):
    param_groups = []
    visited = []
    for spec in param_groups_specs:
        group = dict(spec)
        pattern = group.pop('params')
        params = {
            name: value for name, value in model.named_parameters()
            if value.requires_grad and len(re.findall(pattern, name)) > 0
        }
        group['params'] = list(params.values())
        param_groups.append(group)
        visited.extend(params.keys())

    names = [name for name, value in model.named_parameters() if value.requires_grad]
    if len(visited) < len(names):
        unseen = set(names) - set(visited)
        params = {
            name: value for name, value in model.named_parameters()
            if value.requires_grad and name in unseen
        }
        param_groups.append({'params': list(params.values())})
        visited.extend(params.keys())

    assert len(visited) == len(names)
    return param_groups


def build_optimizer(cfg, model):
    params = get_optim_params(cfg.param_groups, model)
    if cfg.optimizer_type == 'AdamW':
        return optim.AdamW(params, **cfg.optimizer_kwargs)
    if cfg.optimizer_type == 'SGD':
        return optim.SGD(params, **cfg.optimizer_kwargs)
    if cfg.optimizer_type == 'Adam':
        return optim.Adam(params, **cfg.optimizer_kwargs)
    raise ValueError(f'Unknown optimizer_type: {cfg.optimizer_type}')


def build_lr_scheduler(cfg, optimizer):
    if cfg.lr_scheduler_type == 'MultiStepLR':
        return optim.lr_scheduler.MultiStepLR(optimizer, **cfg.lr_scheduler_kwargs)
    if cfg.lr_scheduler_type == 'CosineAnnealingLR':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, **cfg.lr_scheduler_kwargs)
    if cfg.lr_scheduler_type == 'OneCycleLR':
        return optim.lr_scheduler.OneCycleLR(optimizer, **cfg.lr_scheduler_kwargs)
    if cfg.lr_scheduler_type == 'LambdaLR':
        return optim.lr_scheduler.LambdaLR(optimizer, **cfg.lr_scheduler_kwargs)
    raise ValueError(f'Unknown lr_scheduler_type: {cfg.lr_scheduler_type}')


def build_lr_warmup(cfg, lr_scheduler):
    from ..optim import LinearWarmup
    return LinearWarmup(lr_scheduler, warmup_duration=cfg.warmup_duration)


def build_ema(cfg, model):
    if not cfg.use_ema:
        return None
    from ..optim import ModelEMA
    return ModelEMA(model, **cfg.ema_kwargs)


def build_scaler(cfg):
    if not cfg.use_amp:
        return None
    if hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', **cfg.scaler_kwargs)
    from ..optim import GradScaler
    return GradScaler(**cfg.scaler_kwargs)


def _build_dataset(cfg, split, transforms):
    if split == 'train':
        dataset_type = cfg.train_dataset_type
        kwargs = dict(cfg.train_dataset_kwargs)
    else:
        dataset_type = cfg.val_dataset_type
        kwargs = dict(cfg.val_dataset_kwargs)

    if dataset_type == 'CocoDetection':
        from ..data.dataset import CocoDetection
        return CocoDetection(
            transforms=transforms,
            remap_mscoco_category=cfg.remap_mscoco_category,
            **kwargs,
        )
    if dataset_type == 'VOCDetection':
        from ..data.dataset import VOCDetection
        return VOCDetection(transforms=transforms, **kwargs)
    if dataset_type in ('FLIRDataset', 'LLVIPDataset', 'M3FDDataset'):
        from ..data.dataset import FLIRDataset, LLVIPDataset, M3FDDataset
        dataset_types = {
            'FLIRDataset': FLIRDataset,
            'LLVIPDataset': LLVIPDataset,
            'M3FDDataset': M3FDDataset,
        }
        return dataset_types[dataset_type](transforms=transforms, **kwargs)
    raise ValueError(f'Unknown dataset type: {dataset_type}')


def _make_dataloader(cfg, split, transforms, collate_kwargs):
    from ..data.dataloader import BatchImageCollateFunction, DataLoader
    from ..utils import dist_utils

    dataset = _build_dataset(cfg, split, transforms)
    collate_fn = BatchImageCollateFunction(**collate_kwargs)
    if split == 'train':
        total_batch_size = cfg.train_total_batch_size
        num_workers = cfg.train_num_workers
        drop_last = cfg.train_drop_last
        shuffle = cfg.train_shuffle
    else:
        total_batch_size = cfg.val_total_batch_size
        num_workers = cfg.val_num_workers
        drop_last = cfg.val_drop_last
        shuffle = cfg.val_shuffle

    assert total_batch_size % dist_utils.get_world_size() == 0, \
        'total_batch_size should be divisible by world size'
    loader = DataLoader(
        dataset=dataset,
        batch_size=total_batch_size // dist_utils.get_world_size(),
        num_workers=num_workers,
        drop_last=drop_last,
        collate_fn=collate_fn,
        shuffle=shuffle,
    )
    loader.shuffle = shuffle
    return loader


def build_train_dataloader(cfg):
    transforms = build_transforms(cfg.train_transforms, cfg.train_transforms_policy, cfg.mosaic_prob)
    return _make_dataloader(cfg, 'train', transforms, cfg.train_collate_kwargs)


def build_val_dataloader(cfg):
    transforms = build_transforms(cfg.val_transforms)
    return _make_dataloader(cfg, 'val', transforms, cfg.val_collate_kwargs)


def build_evaluator(cfg, val_dataloader):
    from ..data.dataset import CocoEvaluator, get_coco_api_from_dataset
    coco_gt = get_coco_api_from_dataset(val_dataloader.dataset)
    return CocoEvaluator(coco_gt=coco_gt, iou_types=['bbox'])
