"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import argparse

import torch
import torch.nn as nn
from calflops import calculate_flops

from config import load_preset
from src.core.builders import build_model

def custom_repr(self):
    return f'{{Tensor:{tuple(self.shape)}}} {original_repr(self)}'
original_repr = torch.Tensor.__repr__
torch.Tensor.__repr__ = custom_repr

def main(args, ):
    """main
    """
    cfg = load_preset(args.preset)
    cfg.backbone_kwargs['pretrained'] = False
    cfg.backbone_ir_kwargs['pretrained'] = False
    class Model_for_flops(nn.Module):
        def __init__(self, ) -> None:
            super().__init__()
            self.model = build_model(cfg).deploy()

        def forward(self, images):
            outputs = self.model(images)
            return outputs

    model = Model_for_flops().eval()
    input_channels = getattr(model.model, 'input_channels', 3)

    flops, macs, _ = calculate_flops(model=model,
                                     input_shape=(1, input_channels, 640, 640),
                                     output_as_string=True,
                                     output_precision=4)
    params = sum(p.numel() for p in model.parameters())
    print("Model FLOPs:%s   MACs:%s   Params:%s \n" %(flops, macs, params))


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', type=str, required=True)
    args = parser.parse_args()

    main(args)
