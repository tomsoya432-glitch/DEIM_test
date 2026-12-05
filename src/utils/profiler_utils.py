"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import copy
from typing import Tuple

from .dist_utils import de_model


def stats(
    model,
    base_size: int = 640,
    ) -> Tuple[int, dict]:

    from calflops import calculate_flops

    input_channels = getattr(de_model(model), 'input_channels', 3)
    input_shape = (1, input_channels, base_size, base_size)
    model_for_info = copy.deepcopy(de_model(model)).deploy()

    flops, macs, _ = calculate_flops(model=model_for_info,
                                        input_shape=input_shape,
                                        output_as_string=True,
                                        output_precision=4,
                                        print_detailed=False)
    params = sum(p.numel() for p in model_for_info.parameters())
    del model_for_info

    return params, {"Model FLOPs:%s   MACs:%s   Params:%s" %(flops, macs, params)}
