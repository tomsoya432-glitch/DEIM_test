"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""


try:
    from torch.amp import GradScaler
except ImportError:
    from torch.cuda.amp import GradScaler


__all__ = ['GradScaler']
