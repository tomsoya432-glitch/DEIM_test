"""Build an INT8 RKNN model (no GridSample: backbone / neck only).

Calibration list: one sample per line, the vis and ir paths separated by a
space, e.g.

    /data/M3FD_Detection/train/vis/00001.png /data/M3FD_Detection/train/inf/00001.png
"""
import argparse
import os
import sys

from rknn.api import RKNN


def parse_args():
    p = argparse.ArgumentParser(description="RKNN 2.5 INT8 build")
    p.add_argument('onnx')
    p.add_argument('out')
    p.add_argument('--dataset', required=True,
                   help='calibration list: one sample per line, vis/ir paths '
                        'separated by a space')
    p.add_argument('--platform', default='rk3588')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--opt-level', type=int, default=0)
    p.add_argument('--disable-rules', default='squeeze_nd_mul,fuse_mul_into_gemm')
    p.add_argument('--quantized-dtype', default='w8a8')
    p.add_argument('--quantized-method', default='channel')
    p.add_argument('--inputs', default='vis,ir',
                   help="comma separated ONNX input names")
    p.add_argument('--input-sizes', default='',
                   help='comma separated "NxCxHxW" per input')
    p.add_argument('--custom-string', default='',
                   help='build id stored in the model (checked by the runtime '
                        'when chaining backbone + decoder)')
    return p.parse_args()


def main():
    args = parse_args()

    inputs = [s for s in args.inputs.split(',') if s]
    if args.input_sizes:
        input_sizes = [[int(v) for v in s.split('x')]
                       for s in args.input_sizes.split(';') if s]
    else:
        input_sizes = [[1, 3, args.imgsz, args.imgsz] for _ in inputs]

    rules = [r for r in args.disable_rules.split(',') if r]
    rknn = RKNN(verbose=True)
    kwargs = dict(
        # 模型吃 [0,1]，板端喂 0~255 原始像素，由 NPU 除以 255；每个输入一组
        mean_values=[[0, 0, 0] for _ in inputs],
        std_values=[[255, 255, 255] for _ in inputs],
        target_platform=args.platform,
        optimization_level=args.opt_level,
        quantized_dtype=args.quantized_dtype,
        quantized_method=args.quantized_method,
    )
    if args.custom_string:
        kwargs['custom_string'] = args.custom_string
    if rules:
        kwargs['disable_rules'] = rules
    if rknn.config(**kwargs) != 0:
        print('config failed')
        return 1

    if rknn.load_onnx(model=args.onnx, inputs=inputs,
                      input_size_list=input_sizes) != 0:
        print('load_onnx failed')
        return 1

    # do_quantization=True 表示量化到 int8，需要结合校准集进行校准
    #  PTQ（Post-Training Quantization，训练后量化）
    if rknn.build(do_quantization=True, dataset=args.dataset) != 0:
        print('build failed')
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if rknn.export_rknn(args.out) != 0:
        print('export failed')
        return 1
    print('BUILD OK ->', args.out, os.path.getsize(args.out), 'bytes')
    rknn.release()
    return 0


if __name__ == '__main__':
    sys.exit(main())
