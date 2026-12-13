"""把 GMR-DETR 的 pth 导出成 RKNN 友好的 ONNX。

与 tools/deployment/export_onnx.py 的区别：
  - 输入拆成 vis / ir 两路 3 通道，不带后处理，形状全部静态
  - deformable attention 的采样网格在 4 维上计算

第二条是必须的：RKNN 2.5 在 disable_rules 含 squeeze_nd_mul 时，会把 ND(>4)
的广播 Mul 编译成全 0，decoder 静默出错（见 issues/rknn-6d-mul/）。
这里把 (bs, q, H, P, 2) * (bs, q, 1, 1, 2) 改成 (bs, q, H*P, 2) * (bs, q, 1, 2)，
数学结果不变。

用法：
  python export_transpose_opt.py --preset gmrdetr_M3FD_hgnetv2_b0 \
      -r outputs/gmrdetr_hgnetv2_b0_m3fd/best_stg2.pth \
      -o model/gmrdetr_m3fd_4d.onnx
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../..'))

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import load_preset
from src.core.builders import build_deploy_model
from src.models.decoder.dfine_decoder import MSDeformableAttention


def msda_forward_4d(self, query, reference_points, value, value_spatial_shapes, value_mask=None):
    """MSDeformableAttention.forward，采样网格全程 4 维。

    head 折进一个轴，所以逐元素运算都落在 4 维上；模型自带的 deploy_4d 路径是
    按 head 拆开的，会多出 8 倍的 GridSample 调用。
    """
    bs, len_q = query.shape[:2]
    heads = self.num_heads
    points = sum(self.num_points_list)

    attention_weights = F.softmax(
        self.attention_weights(query).reshape(bs, len_q, heads, points), dim=-1)

    offsets = self.sampling_offsets(query).reshape(bs, len_q, heads * points, 2)
    scale = (self.num_points_scale.to(offsets.dtype) * self.offset_scale)
    offsets = offsets * scale.view(1, points, 1).expand(heads, points, 1).reshape(1, 1, heads * points, 1)

    # reference_points 是 (bs, q, 1, 4)，层数不为 1 时 reshape 会直接报错
    ref = reference_points.reshape(bs, len_q, 1, 4)
    grids = 2 * (ref[..., :2] + offsets * ref[..., 2:]) - 1
    grids = grids.reshape(bs, len_q, heads, points, 2).permute(0, 2, 1, 3, 4)
    grids = grids.reshape(bs * heads, len_q, points, 2).split(self.num_points_list, dim=2)

    dim = value[0].shape[2]
    sampled = [
        F.grid_sample(value[level].reshape(bs * heads, dim, h, w), grids[level],
                      mode='bilinear', padding_mode='zeros', align_corners=False)
        for level, (h, w) in enumerate(value_spatial_shapes)
    ]
    weights = attention_weights.permute(0, 2, 1, 3).reshape(bs * heads, 1, len_q, points)
    out = (torch.concat(sampled, dim=-1) * weights).sum(-1)
    return out.reshape(bs, heads * dim, len_q).permute(0, 2, 1)


class DeployModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, vis, ir):
        out = self.model((vis, ir))
        return out['pred_logits'], out['pred_boxes']


def main(args):
    MSDeformableAttention.forward = msda_forward_4d

    cfg = load_preset(args.preset)
    model = DeployModel(build_deploy_model(cfg, args.resume, with_postprocessor=False).model)
    model.eval()

    vis = torch.rand(1, 3, 640, 640)
    ir = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        model(vis, ir)

    output_file = args.output or args.resume.replace('.pth', '.onnx')
    torch.onnx.export(
        model,
        (vis, ir),
        output_file,
        input_names=['vis', 'ir'],
        output_names=['pred_logits', 'pred_boxes'],
        opset_version=args.opset,
        verbose=False,
        do_constant_folding=True,
    )

    if args.check:
        import onnx
        onnx.checker.check_model(onnx.load(output_file))
        print('Check export onnx model done...')

    if args.simplify:
        import onnx
        import onnxsim
        model_simplify, check = onnxsim.simplify(
            output_file, test_input_shapes={'vis': vis.shape, 'ir': ir.shape}
        )
        onnx.save(model_simplify, output_file)
        print(f'Simplify onnx model {check}...')

    print(f'Exported model: {output_file}')


if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', type=str, required=True)
    parser.add_argument('--resume', '-r', type=str, required=True)
    parser.add_argument('--output', '-o', type=str, help='output ONNX path')
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--check', action='store_true', default=True)
    parser.add_argument('--simplify', action='store_true', default=True)
    args = parser.parse_args()
    main(args)
