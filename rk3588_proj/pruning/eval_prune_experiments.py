"""评估剪枝微调实验的 best checkpoint，并与原始 best_stg2.pth 对比。

输出：每个模型的 mAP50 / mAP75 / mAP / 参数量 / FLOPs，以及汇总 JSON 和 Markdown 表格。
"""
import argparse
import contextlib
import glob
import io
import json
import os
import re
import sys
import warnings

warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from config import load_preset
from src.core.builders import (
    build_criterion,
    build_evaluator,
    build_model,
    build_postprocessor,
    build_val_dataloader,
)
from src.solver.det_engine import evaluate
from src.utils.profiler_utils import stats as model_stats
import train_after_pruning as tap


def load_weights(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state.get('ema'), dict) and 'module' in state['ema']:
        weights = state['ema']['module']
    elif 'model' in state:
        weights = state['model']
    else:
        weights = state
    return {k[7:] if k.startswith('module.') else k: v for k, v in weights.items()}


def _parse_g(text, key):
    m = re.search(rf'{key}:\s*([\d.]+)\s*([KMGT]?)(?:FLOPS|MACs)', text)
    if not m:
        raise ValueError(f'cannot parse {key} from {text}')
    return float(m.group(1)) * {'K': 1e-6, 'M': 1e-3, 'G': 1.0, 'T': 1e3, '': 1e-9}[m.group(2)]


def eval_one(cfg, ckpt, device, val_loader, criterion, postprocessor, evaluator):
    weights = load_weights(ckpt)
    with contextlib.redirect_stdout(io.StringIO()):
        model = tap.rebuild_and_load(build_model(cfg), weights)
        model = model.to(device).eval()
        test_stats, _ = evaluate(model, criterion, postprocessor, val_loader, evaluator, device)
        raw_params = sum(p.numel() for p in model.parameters())
        with contextlib.redirect_stdout(io.StringIO()):
            deploy_params, info = model_stats(model, cfg.eval_spatial_size[0])
    info_text = next(iter(info))
    flops_g = _parse_g(info_text, 'FLOPs')
    macs_g = _parse_g(info_text, 'MACs')
    v = test_stats['coco_eval_bbox']
    return {
        'map50': v[1] * 100.0,
        'map75': v[2] * 100.0,
        'map': v[0] * 100.0,
        'params_m': raw_params / 1e6,
        'deploy_params_m': deploy_params / 1e6,
        'flops_g': flops_g,
        'macs_g': macs_g,
        'ckpt': ckpt,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', default='gmrdetr_M3FD_hgnetv2_b0_after_pruning')
    parser.add_argument('--baseline',
                        default='outputs/gmrdetr_hgnetv2_b0_m3fd/best_stg2.pth')
    parser.add_argument('--exp-root',
                        default='outputs/gmrdetr_hgnetv2_b0_m3fd/prune_finetune')
    parser.add_argument('--out-json',
                        default='outputs/gmrdetr_hgnetv2_b0_m3fd/prune_finetune/eval_results.json')
    parser.add_argument('--out-md',
                        default='outputs/gmrdetr_hgnetv2_b0_m3fd/prune_finetune/comparison_table.md')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg = load_preset(args.preset)
    cfg.backbone_pretrained = None
    cfg.encoder_decoder_pretrained = None
    cfg.backbone_kwargs['pretrained'] = False
    cfg.backbone_ir_kwargs['pretrained'] = False

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    val_loader = build_val_dataloader(cfg)
    if cfg.use_dataset_category_mapping:
        cfg.label2category = dict(val_loader.dataset.label2category)
    criterion = build_criterion(cfg).to(device)
    postprocessor = build_postprocessor(cfg).to(device)
    evaluator = build_evaluator(cfg, val_loader)

    jobs = [('original (best_stg2)', args.baseline)]
    for target in ('linear', 'conv', 'both'):
        for ratio in ('0.5', '0.3', '0.2'):
            ft_dir = os.path.join(args.exp_root, f'{target}_r{ratio}', 'finetune')
            ckpt = os.path.join(ft_dir, 'best_stg2.pth')
            if not os.path.exists(ckpt):
                ckpt = os.path.join(ft_dir, 'best_stg1.pth')
            if not os.path.exists(ckpt):
                print(f'[skip] missing checkpoint for {target} r{ratio}')
                continue
            jobs.append((f'{target} r={ratio}', ckpt))

    results = {}
    for label, ckpt in jobs:
        print(f'[eval] {label}: {ckpt}', flush=True)
        r = eval_one(cfg, ckpt, device, val_loader, criterion, postprocessor, evaluator)
        results[label] = r
        print(f'  mAP50={r["map50"]:.2f} mAP75={r["map75"]:.2f} mAP={r["map"]:.2f} '
              f'params={r["params_m"]:.3f}M (deploy {r["deploy_params_m"]:.3f}M) '
              f'FLOPs={r["flops_g"]:.3f}G MACs={r["macs_g"]:.3f}G', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    lines = [
        '| 模型 | mAP50 (%) | mAP75 (%) | mAP (%) | 参数量 (M) | FLOPs (G) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for label, r in results.items():
        lines.append(
            f'| {label} | {r["map50"]:.2f} | {r["map75"]:.2f} | {r["map"]:.2f} | '
            f'{r["params_m"]:.2f} | {r["flops_g"]:.2f} |')
    md = '\n'.join(lines) + '\n'
    with open(args.out_md, 'w') as f:
        f.write(md)
    print('\n' + md)
    print(f'saved: {args.out_json}\n       {args.out_md}')


if __name__ == '__main__':
    main()
