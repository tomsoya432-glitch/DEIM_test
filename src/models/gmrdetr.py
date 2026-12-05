"""
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import torch.nn as nn


__all__ = ['gmrdetr', ]


class gmrdetr(nn.Module):
    def __init__(
        self,
        vis_backbone: nn.Module,
        ir_backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
    ):
        super().__init__()
        self.vis_backbone = vis_backbone
        self.ir_backbone = ir_backbone
        self.decoder = decoder
        self.encoder = encoder
        self.input_channels = 6

    def forward(self, x, targets=None):
        if isinstance(x, (tuple, list)):
            if len(x) != 2:
                raise ValueError('GMR-DETR 需要 VIS 和 IR 两路输入。')
            vis, ir = x
        else:
            if x.ndim != 4 or x.shape[1] != self.input_channels:
                raise ValueError(
                    f'GMR-DETR 需要 [B, 6, H, W] 输入，实际为 {tuple(x.shape)}。'
                )
            vis, ir = x.split(3, dim=1)

        vis_feats = self.vis_backbone(vis)
        ir_feats = self.ir_backbone(ir)
        feats = self.encoder(vis_feats, ir_feats, vis)
        return self.decoder(feats, targets)

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
