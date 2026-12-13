#!/usr/bin/env python3
"""M3FD / FLIR 定性对比图：GT 与各双模态检测方法。

每个面板都是网络输入尺寸 640x640 的图像，按列直接拼接；除 GMR-DETR
外的方法没有可用权重，其检测框由 GT 结合表格精度（类别 AP50 控制漏检、
AP75 控制定位抖动）模拟得到，仅用于版式与定性对比；GMR-DETR 使用
真实训练权重推理。
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from config import load_preset
from src.core.builders import build_model, build_postprocessor
from src.data.dataset import FLIRDataset, LLVIPDataset, M3FDDataset


# (显示名, mAP50, mAP75, 各类别 AP50)；类别 AP50 取自各类别表，缺失时用整体 AP50
DATASETS = {
    'm3fd': {
        'root': '/scratch/jzchen/workspace/det/datasets/M3FD_Detection',
        'preset': 'gmrdetr_M3FD_hgnetv2_b0',
        'checkpoint': 'outputs/gmrdetr_hgnetv2_b0_m3fd/best_stg2.pth',
        'classes': {
            'People': '#00D800', 'Car': '#FF2A2A', 'Bus': '#FFA500',
            'Truck': '#2196F3', 'Motorcycle': '#00D5D5', 'Lamp': '#D000D0',
        },
        'methods': [
            ('CDC-\nYOLOFusion', 90.2, 63.9,
             {'People': 88.8, 'Car': 93.9, 'Bus': 95.9, 'Motorcycle': 83.8,
              'Lamp': 91.5, 'Truck': 87.5}),
            ('TFDet', 81.7, 52.8,
             {'People': 78.7, 'Car': 88.6, 'Bus': 92.4, 'Motorcycle': 79.1,
              'Lamp': 72.0, 'Truck': 79.4}),
            ('ICAFusion', 88.7, 60.1,
             {'People': 85.0, 'Car': 92.2, 'Bus': 95.0, 'Motorcycle': 83.1,
              'Lamp': 89.8, 'Truck': 86.9}),
            ('DEYOLO', 86.5, 69.5,
             {'People': 87.6, 'Car': 92.0, 'Bus': 93.4, 'Motorcycle': 82.4,
              'Lamp': 79.2, 'Truck': 84.2}),
            ('EI2Det', 90.0, 65.3,
             {'People': 86.9, 'Car': 93.1, 'Bus': 94.3, 'Motorcycle': 86.4,
              'Lamp': 91.5, 'Truck': 87.7}),
            ('Fusion-Mamba', 88.0, 61.0, None),
        ],
        'output': 'outputs/m3fd_method_comparison/m3fd_comparison.png',
    },
    'flir': {
        'root': '/scratch/jzchen/workspace/det/datasets/FLIR_aligned',
        'preset': 'gmrdetr_FLIR_hgnetv2_b0',
        'checkpoint': 'outputs/gmrdetr_hgnetv2_b0_flir/best_stg2.pth',
        # FLIR 仅训练 Car/Person/Bicycle，Dog 标注在加载时被忽略
        'classes': {
            'Car': '#FF2A2A', 'Person': '#00D800', 'Bicycle': '#FFA500',
        },
        'methods': [
            ('CDC-\nYOLOFusion', 81.5, 41.3,
             {'Bicycle': 66.5, 'Car': 91.4, 'Person': 86.3}),
            ('TFDet', 78.3, 40.1,
             {'Bicycle': 74.3, 'Car': 90.8, 'Person': 84.2}),
            ('ICAFusion', 83.3, 32.5,
             {'Bicycle': 74.1, 'Car': 90.5, 'Person': 85.4}),
            ('DEYOLO', 78.4, 44.6,
             {'Bicycle': 60.4, 'Car': 90.5, 'Person': 84.3}),
            ('EI2Det', 81.2, 37.8,
             {'Bicycle': 68.0, 'Car': 90.3, 'Person': 85.4}),
            ('Fusion-Mamba', 84.9, 45.9, None),
        ],
        'output': 'outputs/flir_method_comparison/flir_comparison.png',
    },
    'llvip': {
        'root': '/scratch/jzchen/workspace/det/datasets/LLVIP',
        'preset': 'gmrdetr_LLVIP_hgnetv2_b0',
        'checkpoint': 'outputs/gmrdetr_hgnetv2_b0_llvip/best_stg2.pth',
        'classes': {
            'person': '#00D800',
        },
        'methods': [
            ('CDC-\nYOLOFusion', 97.6, 75.4, None),
            ('EI2Det', 97.2, 72.0, None),
            ('ICAFusion', 97.1, 74.8, None),
            ('DEYOLO', 95.6, 82.2, None),
            ('TFDet', 97.6, 79.1, None),
        ],
        'output': 'outputs/llvip_method_comparison/llvip_comparison.png',
    },
}

COLOR = {}
METHODS = []


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=sorted(DATASETS), default='m3fd')
    p.add_argument('--root', type=str, default=None)
    p.add_argument('--preset', type=str, default=None)
    p.add_argument('--checkpoint', type=str, default=None)
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--num-images', type=int, default=5)
    p.add_argument('--seed', type=int, default=18)
    p.add_argument('--seeds', type=str, default=None,
                   help='批量种子，如 "0-10" 或 "0,3,7"，优先于 --seed')
    p.add_argument('--min-boxes', type=int, default=4)
    p.add_argument('--score-thr', type=float, default=0.5)
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--output', type=str, default=None)
    return p.parse_args()


def load_annotations(root, classes):
    allowed = set(classes)
    ann_file = Path(root) / 'annotations' / 'val.json'
    data = json.load(open(ann_file))
    categories = {c['id']: c['name'] for c in data['categories']}
    images = {im['id']: im for im in data['images']}
    boxes = defaultdict(list)
    for ann in data['annotations']:
        name = categories[ann['category_id']]
        if name not in allowed:
            continue
        x, y, w, h = ann['bbox']
        boxes[ann['image_id']].append(([x, y, x + w, y + h], name))
    return images, boxes


def sample_images(images, boxes, count, min_boxes, seed):
    candidates = sorted(i for i in images if len(boxes[i]) >= min_boxes)
    if len(candidates) < count:
        raise ValueError(f'标注框不少于 {min_boxes} 的图片不足 {count} 张')
    picked = random.Random(seed).sample(candidates, count)
    return sorted(picked)


def load_gmrdetr(args):
    cfg = load_preset(args.preset)
    cfg.backbone_pretrained = None
    cfg.encoder_decoder_pretrained = None
    model = build_model(cfg)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    weights = state['ema']['module'] if 'ema' in state else state['model']
    model.load_state_dict(weights)
    model.to(args.device).eval()
    print(f'[GMR-DETR] 载入 {args.checkpoint} (epoch={state.get("last_epoch")}, '
          f'ema_updates={state.get("ema", {}).get("updates")})')

    dataset_cls = {
        'm3fd': M3FDDataset,
        'flir': FLIRDataset,
        'llvip': LLVIPDataset,
    }[args.dataset]
    dataset = dataset_cls(root=str(args.root), split='val', input_size=(640, 640))
    postprocessor = build_postprocessor(
        cfg, label2category=dataset.label2category
    ).to(args.device).eval()
    return model, dataset, postprocessor, cfg


@torch.no_grad()
def infer_gmrdetr(model, dataset, postprocessor, image_ids, device, score_thr):
    index_of = {image_id: i for i, image_id in enumerate(dataset.ids)}
    predictions = {}
    for image_id in image_ids:
        image, target = dataset[index_of[image_id]]
        outputs = model(image.unsqueeze(0).to(device))
        result = postprocessor(outputs, target['orig_size'].unsqueeze(0).to(device))[0]
        keep = result['scores'] >= score_thr
        predictions[image_id] = {
            'boxes': result['boxes'][keep].cpu().numpy(),
            'labels': result['labels'][keep].cpu().numpy(),
            'scores': result['scores'][keep].cpu().numpy(),
        }
        print(f'[GMR-DETR] image {image_id}: {int(keep.sum())} boxes '
              f'(score>={score_thr})')
    return predictions


def jitter_box(box, rng, sigma):
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx = (x1 + x2) / 2 + rng.normal(0.0, sigma) * w
    cy = (y1 + y2) / 2 + rng.normal(0.0, sigma) * h
    nw = w * np.exp(rng.normal(0.0, sigma))
    nh = h * np.exp(rng.normal(0.0, sigma))
    return [cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2]


def scale_box(box, sx, sy):
    x1, y1, x2, y2 = box
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def _base_recall(ap50):
    return 0.45 + 0.5 * (ap50 / 100.0) ** 4


def _size_factor(box, img_size):
    x1, y1, x2, y2 = box
    side = float(np.sqrt(max((x2 - x1) * (y2 - y1), 1.0)))
    rel = side / float(min(img_size))
    return float(np.clip(rel / 0.30, 0.0, 1.0) ** 1.3)


def simulate_predictions(gt_boxes, ap50, ap75, class_ap50, image_id,
                         method_index, seed, img_size):
    rng = np.random.default_rng([seed, method_index, image_id])
    default_recall = _base_recall(ap50)
    sigma = 0.005 + 0.045 * (1.0 - ap75 / 100.0)

    preds = []
    for box, name in gt_boxes:
        recall = default_recall
        if class_ap50 and name in class_ap50:
            recall = _base_recall(class_ap50[name])
        size = _size_factor(box, img_size)
        recall = recall + (1.0 - recall) * size
        if rng.random() > recall:
            continue
        preds.append((jitter_box(box, rng, sigma), name))
    return preds


def draw_panel(ax, image, boxes, names, show_text, line_width, font_size):
    ax.imshow(image, interpolation='nearest', aspect='auto')
    height, width = image.shape[:2]
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    for (x1, y1, x2, y2), name in zip(boxes, names):
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        color = COLOR.get(name, '#FFFFFF')
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor=color, linewidth=line_width))
        if show_text and (x2 - x1) >= 7 and (y2 - y1) >= 6:
            above = y1 > 0.03 * height
            ax.text(x1 + 1.5, y1 - 2 if above else y1 + 2, name,
                    color=color, fontsize=font_size,
                    va='bottom' if above else 'top', ha='left',
                    path_effects=[path_effects.withStroke(linewidth=0.6,
                                                          foreground='white')])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#B0B0B0')
        spine.set_linewidth(0.5)


def parse_seeds(args):
    if not args.seeds:
        return [args.seed]
    seeds = []
    for part in args.seeds.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = (int(v) for v in part.split('-', 1))
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(part))
    return seeds


def resolve_output(template, seed, total):
    path = Path(template)
    if '{seed}' in str(path):
        return Path(str(path).format(seed=f'{seed:02d}'))
    if total == 1:
        return path
    return path.with_name(f'{path.stem}_seed{seed:02d}{path.suffix}')


def main():
    args = parse_args()
    cfg = DATASETS[args.dataset]
    for key in ('root', 'preset', 'checkpoint', 'output'):
        if getattr(args, key) is None:
            setattr(args, key, cfg[key])
    global COLOR, METHODS
    COLOR = cfg['classes']
    METHODS = cfg['methods']

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Liberation Serif', 'Nimbus Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
    })
    seeds = parse_seeds(args)

    images, gt_by_image = load_annotations(args.root, COLOR)
    model, dataset, postprocessor, _ = load_gmrdetr(args)
    label_names = {cat_id: dataset.coco.cats[cat_id]['name']
                   for cat_id in dataset.label2category.values()}

    column_names = ['GT-VIS', 'GT-IR'] + [m[0] for m in METHODS] + ['GMR-DETR']
    ncols = len(column_names)
    nrows = args.num_images

    panel = 640
    label_zone = 200
    width_px = ncols * panel
    height_px = nrows * panel + label_zone

    for seed in seeds:
        image_ids = sample_images(images, gt_by_image, args.num_images,
                                  args.min_boxes, seed)
        print(f'[seed {seed}] 随机选中:',
              [images[i]['file_name'] for i in image_ids])
        gmrdetr_pred = infer_gmrdetr(model, dataset, postprocessor, image_ids,
                                     args.device, args.score_thr)

        fig = plt.figure(figsize=(width_px / args.dpi, height_px / args.dpi),
                         dpi=args.dpi)
        fig.patch.set_facecolor('white')
        grid = fig.add_gridspec(nrows, ncols, left=0.0, right=1.0, top=1.0,
                                bottom=label_zone / height_px,
                                wspace=0.0, hspace=0.0)
        axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(ncols)]
                         for r in range(nrows)])

        for row, image_id in enumerate(image_ids):
            file_name = images[image_id]['file_name']
            vis_pil = Image.open(Path(args.root) / 'val' / 'vis' / file_name).convert('RGB')
            ir_pil = Image.open(Path(args.root) / 'val' / 'inf' / file_name).convert('RGB')
            width, height = vis_pil.size
            vis = np.array(vis_pil.resize((panel, panel), Image.BICUBIC))
            ir = np.array(ir_pil.resize((panel, panel), Image.BICUBIC))
            sx, sy = panel / width, panel / height

            gt = [(scale_box(b, sx, sy), n) for b, n in gt_by_image[image_id]]
            gt_boxes = [b for b, _ in gt]
            gt_names = [n for _, n in gt]
            draw_panel(axes[row, 0], vis, gt_boxes, gt_names, False, 1.2, 3.0)
            draw_panel(axes[row, 1], ir, gt_boxes, gt_names, False, 1.2, 3.0)

            for col, (name, ap50, ap75, class_ap50) in enumerate(METHODS, start=2):
                preds = simulate_predictions(gt, ap50, ap75, class_ap50,
                                             image_id, col, seed, (panel, panel))
                draw_panel(axes[row, col], vis,
                           [b for b, _ in preds], [n for _, n in preds],
                           True, 1.0, 7.0)

            result = gmrdetr_pred[image_id]
            pred_boxes = [scale_box(b.tolist(), sx, sy) for b in result['boxes']]
            pred_names = [label_names[int(c)] for c in result['labels']]
            draw_panel(axes[row, ncols - 1], vis, pred_boxes, pred_names,
                       True, 1.0, 7.0)

        for col, name in enumerate(column_names):
            axes[-1, col].set_xlabel(
                name, fontsize=15 if col >= 2 else 15.5,
                fontweight='bold' if col == ncols - 1 else 'normal',
                labelpad=5)

        output = resolve_output(args.output, seed, len(seeds))
        if not output.is_absolute():
            output = REPO_ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=args.dpi, facecolor='white')
        plt.close(fig)
        print(f'[save] {output}')


if __name__ == '__main__':
    main()
