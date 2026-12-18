"""加载 structured_prune.py 产出的剪枝 checkpoint 并微调（独立入口）。

固定流程：
  1) structured_prune.py --checkpoint best_stg2.pth --output pruned.pth ...
  2) train_after_pruning.py --preset ... --checkpoint pruned.pth ...

脚本根据剪枝 checkpoint 里的 state_dict 形状重建被剪过的 Linear / Conv2d /
BatchNorm2d 层，然后 strict 加载权重，复用 train.py 的 DetSolver 流程训练。
"""
import argparse
import os
import sys
import warnings
from functools import partial

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated.*")
warnings.filterwarnings("ignore", category=UserWarning, message="The default value of the antialias parameter.*")

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn

from config import load_preset
from src.core.builders import (
    build_criterion,
    build_ema,
    build_evaluator,
    build_lr_scheduler,
    build_lr_warmup,
    build_model,
    build_optimizer,
    build_postprocessor,
    build_scaler,
    build_train_dataloader,
    build_val_dataloader,
)
from src.solver import DetSolver
from src.utils import dist_utils


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', type=str, required=True, help='config preset name')
    parser.add_argument('--checkpoint', '-c', type=str, default='',
                        help='structured_prune.py 输出的剪枝 .pth（--resume 时可省略）')
    parser.add_argument('-r', '--resume', type=str, help='resume 剪枝后的训练 checkpoint')
    parser.add_argument('-d', '--device', type=str, help='device')
    parser.add_argument('--seed', type=int, help='experiment reproducibility')
    parser.add_argument('--use-amp', action='store_true', help='auto mixed precision training')
    parser.add_argument('--output-dir', type=str, help='output directory')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summary directory')
    parser.add_argument('--epoches', type=int, help='override epoch count')
    parser.add_argument('--test-only', action='store_true', default=False)
    parser.add_argument('--print-method', type=str, default='builtin', help='print method')
    parser.add_argument('--print-rank', type=int, default=0, help='print rank id')
    parser.add_argument('--local-rank', type=int, help='local rank id')
    return parser.parse_args()


def _load_state_dict(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'model' in state:
        weights = state['model']
    elif 'ema' in state:
        weights = state['ema']['module']
    else:
        weights = state
    return {k[7:] if k.startswith('module.') else k: v for k, v in weights.items()}


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _rebuild_module(name, mod, state_dict):
    """若 checkpoint 中该模块形状与原始结构不同，返回重建后的模块。"""
    if isinstance(mod, nn.Linear):
        w = state_dict.get(f'{name}.weight')
        if w is None or tuple(w.shape) == tuple(mod.weight.shape):
            return None
        return nn.Linear(w.shape[1], w.shape[0],
                         bias=f'{name}.bias' in state_dict)
    if isinstance(mod, nn.Conv2d):
        w = state_dict.get(f'{name}.weight')
        if w is None or tuple(w.shape) == tuple(mod.weight.shape):
            return None
        new_out = w.shape[0]
        if mod.groups == 1:
            new_in, new_groups = w.shape[1], 1
        elif mod.groups == mod.in_channels == mod.out_channels and w.shape[1] == 1:
            # depthwise conv：in/out/groups 同步变化
            new_in = new_out
            new_groups = new_out
        else:
            raise RuntimeError(f'不支持的剪枝卷积: {name} groups={mod.groups}')
        return nn.Conv2d(
            new_in, new_out, mod.kernel_size, stride=mod.stride,
            padding=mod.padding, dilation=mod.dilation, groups=new_groups,
            bias=f'{name}.bias' in state_dict, padding_mode=mod.padding_mode,
        )
    if isinstance(mod, nn.BatchNorm2d):
        ref = state_dict.get(f'{name}.weight')
        if ref is None:
            ref = state_dict.get(f'{name}.running_mean')
        if ref is None or ref.shape[0] == mod.num_features:
            return None
        return nn.BatchNorm2d(
            ref.shape[0], eps=mod.eps, momentum=mod.momentum,
            affine=mod.affine, track_running_stats=mod.track_running_stats,
        )
    return None


def rebuild_and_load(model, state_dict):
    before = count_params(model)
    rebuilt = 0
    for name, mod in list(model.named_modules()):
        if not name:
            continue
        new_mod = _rebuild_module(name, mod, state_dict)
        if new_mod is None:
            continue
        parent_name, _, attr = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        new_mod.train(mod.training)
        setattr(parent, attr, new_mod)
        rebuilt += 1

    model.load_state_dict(state_dict, strict=True)
    after = count_params(model)
    print(f'[train-after-prune] rebuilt {rebuilt} layers, '
          f'params: {before / 1e6:.3f}M -> {after / 1e6:.3f}M')
    if rebuilt == 0:
        print('[train-after-prune] 警告：checkpoint 未改变任何层形状，可能不是剪枝模型')
    return model


def main(args):
    if not args.checkpoint and not args.resume:
        raise SystemExit('需要 --checkpoint（剪枝后的 .pth）或 --resume')

    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    cfg = load_preset(args.preset)
    for key in ['resume', 'device', 'output_dir', 'summary_dir']:
        value = getattr(args, key)
        if value is not None:
            setattr(cfg, key, value)
    cfg.tuning = None
    if args.seed is not None:
        cfg.seed = args.seed
    if args.use_amp:
        cfg.use_amp = True
    if args.epoches is not None:
        cfg.epoches = args.epoches

    # 避免 preset 里指向不存在路径的预训练权重
    cfg.backbone_pretrained = None
    cfg.encoder_decoder_pretrained = None
    cfg.backbone_kwargs['pretrained'] = False
    cfg.backbone_ir_kwargs['pretrained'] = False

    state_dict = _load_state_dict(args.checkpoint or args.resume)
    model = rebuild_and_load(build_model(cfg), state_dict)

    criterion = build_criterion(cfg)
    val_dataloader = build_val_dataloader(cfg)
    if cfg.use_dataset_category_mapping:
        cfg.label2category = dict(val_dataloader.dataset.label2category)
    postprocessor = build_postprocessor(cfg)
    train_dataloader = None if args.test_only else build_train_dataloader(cfg)

    solver = DetSolver(
        cfg,
        model,
        criterion,
        postprocessor,
        train_dataloader,
        val_dataloader,
        optimizer_builder=partial(build_optimizer, cfg),
        lr_scheduler_builder=partial(build_lr_scheduler, cfg),
        lr_warmup_builder=partial(build_lr_warmup, cfg),
        ema_builder=partial(build_ema, cfg),
        scaler_builder=partial(build_scaler, cfg),
        evaluator_builder=partial(build_evaluator, cfg),
    )

    if args.test_only:
        solver.val()
    else:
        solver.fit()
    dist_utils.cleanup()


if __name__ == '__main__':
    main(parse_args())
