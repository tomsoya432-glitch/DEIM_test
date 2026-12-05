"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from .coco_dataset import (
    CocoDetection,
    mscoco_category2label,
    mscoco_category2name,
    mscoco_label2category,
)
from .coco_eval import CocoEvaluator
from .coco_utils import get_coco_api_from_dataset
from .voc_detection import VOCDetection
from .voc_eval import VOCEvaluator
from .irvis_dataset import FLIRDataset, LLVIPDataset, M3FDDataset

__all__ = [
    'CocoDetection',
    'CocoEvaluator',
    'FLIRDataset',
    'LLVIPDataset',
    'M3FDDataset',
    'VOCDetection',
    'VOCEvaluator',
    'get_coco_api_from_dataset',
    'mscoco_category2label',
    'mscoco_category2name',
    'mscoco_label2category',
]
