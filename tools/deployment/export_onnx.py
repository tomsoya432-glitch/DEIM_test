"""
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import torch

from config import load_preset
from src.core.builders import build_deploy_model


def convert_precision(path, precision):
    """把 FP32 的 onnx 原地转换为目标精度。"""
    if precision == 'fp32':
        return

    if precision == 'int8':
        # 动态量化，无需校准数据，最简单
        from onnxruntime.quantization import quantize_dynamic, QuantType
        tmp = path + '.tmp'
        quantize_dynamic(path, tmp, weight_type=QuantType.QInt8)
        os.replace(tmp, path)
        return

    import onnx
    from onnxconverter_common import float16
    model = onnx.load(path)
    model = float16.convert_float_to_float16(
        model,
        keep_io_types=True,               # 输入输出保持 FP32，调用方无需改喂数据
        use_bfloat16=(precision == 'bf16'),
    )
    onnx.save(model, path)


def main(args):
    cfg = load_preset(args.preset)
    model = build_deploy_model(
        cfg, args.resume, with_postprocessor=not args.deploy
    )

    data = torch.rand(1, 6, 640, 640)
    size = torch.tensor([[640, 640]])
    model.eval()
    with torch.no_grad():
        model(data) if args.deploy else model(data, size)

    if args.deploy:
        output_file = args.output or (
            args.resume.rsplit('.', 1)[0] + '_deploy.onnx'
            if args.resume else 'model_deploy.onnx'
        )
        inputs = (data,)
        input_names = ['images']
        output_names = ['logits', 'boxes']
        dynamic_axes = None
        input_shapes = {'images': tuple(data.shape)}
    else:
        output_file = args.output or (
            args.resume.replace('.pth', '.onnx') if args.resume else 'model.onnx'
        )
        inputs = (data, size)
        input_names = ['images', 'orig_target_sizes']
        output_names = ['labels', 'boxes', 'scores']
        dynamic_axes = {'images': {0: 'N'}, 'orig_target_sizes': {0: 'N'}}
        input_shapes = {'images': data.shape, 'orig_target_sizes': size.shape}

    torch.onnx.export(
        model,
        inputs,
        output_file,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        verbose=False,
        do_constant_folding=True,
    )

    if args.check:
        import onnx
        onnx_model = onnx.load(output_file)
        onnx.checker.check_model(onnx_model)
        print('Check export onnx model done...')

    if args.simplify:
        import onnx
        import onnxsim
        onnx_model_simplify, check = onnxsim.simplify(
            output_file, test_input_shapes=input_shapes
        )
        onnx.save(onnx_model_simplify, output_file)
        print(f'Simplify onnx model {check}...')

    # 精度转换放在 simplify 之后：FP32 上做 simplify 更稳
    if args.precision != 'fp32':
        convert_precision(output_file, args.precision)
        print(f'Converted to {args.precision}...')

    print(f'Exported model: {output_file}')


if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', type=str, required=True)
    parser.add_argument('--resume', '-r', type=str, )
    parser.add_argument('--output', '-o', type=str,
                        help='output ONNX path')
    parser.add_argument('--deploy', action='store_true', help='export single-input images and raw logits/boxes')
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--check',  action='store_true', default=True,)
    parser.add_argument('--simplify',  action='store_true', default=True,)
    parser.add_argument('--precision', type=str, default='fp32',
                        choices=['fp32', 'fp16', 'bf16', 'int8'],
                        help='导出精度: fp32 / fp16 / bf16 / int8(动态量化)')
    args = parser.parse_args()
    main(args)