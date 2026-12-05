"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""
import argparse
import os
import warnings
from functools import partial

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated.*")
warnings.filterwarnings("ignore", category=UserWarning, message="The default value of the antialias parameter.*")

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


def main(args) -> None:
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    assert not all([args.tuning, args.resume]), \
        'Only support from_scratch or resume or tuning at one time'

    cfg = load_preset(args.preset)
    for key in ['resume', 'tuning', 'device', 'output_dir', 'summary_dir']:
        value = getattr(args, key)
        if value is not None:
            setattr(cfg, key, value)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.use_amp:
        cfg.use_amp = True
    if args.epoches is not None:
        cfg.epoches = args.epoches
    if args.resume or args.tuning:
        cfg.backbone_kwargs['pretrained'] = False
        cfg.backbone_ir_kwargs['pretrained'] = False

    # print('cfg: ', cfg)
    model = build_model(cfg)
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', type=str, required=True, help='config preset name')
    parser.add_argument('-r', '--resume', type=str, help='resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, help='initialize weights from checkpoint')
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
    args = parser.parse_args()
    main(args)
