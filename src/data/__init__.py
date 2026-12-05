"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from ._misc import convert_to_tv_tensor
from .dataloader import (
    BaseCollateFunction,
    BatchImageCollateFunction,
    DataLoader,
    batch_image_collate_fn,
)
from .dataset import (
    CocoDetection,
    CocoEvaluator,
    VOCDetection,
    VOCEvaluator,
    get_coco_api_from_dataset,
    mscoco_category2label,
    mscoco_category2name,
    mscoco_label2category,
)
from .transforms import (
    Compose,
    ConvertBoxes,
    ConvertPILImage,
    EmptyTransform,
    Mosaic,
    Normalize,
    PadToSize,
    RandomCrop,
    RandomHorizontalFlip,
    RandomIoUCrop,
    RandomPhotometricDistort,
    RandomZoomOut,
    Resize,
    SanitizeBoundingBoxes,
)

__all__ = [
    'BaseCollateFunction',
    'BatchImageCollateFunction',
    'CocoDetection',
    'CocoEvaluator',
    'Compose',
    'ConvertBoxes',
    'ConvertPILImage',
    'DataLoader',
    'EmptyTransform',
    'Mosaic',
    'Normalize',
    'PadToSize',
    'RandomCrop',
    'RandomHorizontalFlip',
    'RandomIoUCrop',
    'RandomPhotometricDistort',
    'RandomZoomOut',
    'Resize',
    'SanitizeBoundingBoxes',
    'VOCDetection',
    'VOCEvaluator',
    'batch_image_collate_fn',
    'convert_to_tv_tensor',
    'get_coco_api_from_dataset',
    'mscoco_category2label',
    'mscoco_category2name',
    'mscoco_label2category',
]
