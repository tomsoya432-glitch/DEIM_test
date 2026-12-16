"""非结构化权重剪枝：按 |w| 置零 Conv2d / Linear 的单个权重。"""
import argparse
import re

import torch
import torch.nn as nn

from common import count_params, load_model, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description='Magnitude unstructured weight pruning')
    p.add_argument('--preset', default='gmrdetr_M3FD_hgnetv2_b0')
    p.add_argument('--checkpoint', '-c', required=True)
    p.add_argument('--output', '-o', required=True, help='output .pth')
    p.add_argument('--ratio', type=float, default=0.1, help='fraction of weights to zero')
    p.add_argument('--scope', choices=['global', 'local'], default='global',
                   help='global: one threshold over all tensors; local: per tensor')
    p.add_argument('--exclude-regex', default='',
                   help='skip Conv2d/Linear modules whose name matches')
    return p.parse_args()

# 只针对二维卷积层和全连接层。容器模块（Sequential、ModuleList）
# 归一化层（BatchNorm2d、LayerNorm）、激活函数、注意力里的独立 nn.Parameter、以及 Embedding 等都会直接跳过。
def apply_weight_pruning(model, ratio, scope, exclude_regex=''):
    pattern = re.compile(exclude_regex) if exclude_regex else None
    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, (nn.Conv2d, nn.Linear)):
            continue
        if pattern and pattern.search(name):
            continue
        if mod.weight.numel() == 0:
            continue
        targets.append((name, mod))
    if not targets:
        raise SystemExit('没有可剪枝的 Conv2d/Linear 模块')

    with torch.no_grad():
        if scope == 'global':
            absvals = torch.cat([m.weight.abs().reshape(-1) for _, m in targets])
            n_prune = int(absvals.numel() * ratio)
            if 0 < n_prune < absvals.numel():
                threshold = absvals.kthvalue(n_prune).values
                for _, m in targets:
                    m.weight.mul_((m.weight.abs() > threshold).to(m.weight.dtype))
        else:
            for _, m in targets:
                absvals = m.weight.abs().reshape(-1)
                n_prune = int(absvals.numel() * ratio)
                if 0 < n_prune < absvals.numel():
                    threshold = absvals.kthvalue(n_prune).values
                    m.weight.mul_((m.weight.abs() > threshold).to(m.weight.dtype))

    total = sum(m.weight.numel() for _, m in targets)
    zeros = sum(int((m.weight == 0).sum().item()) for _, m in targets)
    print(f'[weight-prune] modules={len(targets)} scope={scope} '
          f'ratio={ratio:.3f} sparsity={zeros}/{total} ({zeros / total:.2%})')
    return zeros, total


def main():
    args = parse_args()
    if not 0.0 < args.ratio < 1.0:
        raise SystemExit('--ratio 必须在 (0, 1) 内')
    model = load_model(args.preset, args.checkpoint)
    print(f'[weight-prune] params before: {count_params(model) / 1e6:.3f}M')
    apply_weight_pruning(model, args.ratio, args.scope, args.exclude_regex)
    save_checkpoint(args.output, model)
    print(f'[weight-prune] params after:  {count_params(model) / 1e6:.3f}M')
    print(f'[weight-prune] saved -> {args.output}')


if __name__ == '__main__':
    main()
