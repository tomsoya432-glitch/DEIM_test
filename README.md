# DEIM: DETR with Improved Matching for Fast Convergence

This repository retains the D-FINE/HGNetv2 implementation and DEIM improved matching. It uses dataclass presets and explicit builders instead of registries, YAML configuration, and reflective construction.

## Setup

```shell
conda create -n deim python=3.11.9
conda activate deim
pip install -r requirements.txt
```

## Presets

| Size | D-FINE | DEIM |
| :---: | :--- | :--- |
| N | `dfine_hgnetv2_n_coco` | `deim_hgnetv2_n_coco` |
| S | `dfine_hgnetv2_s_coco` | `deim_hgnetv2_s_coco` |
| M | `dfine_hgnetv2_m_coco` | `deim_hgnetv2_m_coco` |
| L | `dfine_hgnetv2_l_coco` | `deim_hgnetv2_l_coco` |
| X | `dfine_hgnetv2_x_coco` | `deim_hgnetv2_x_coco` |

Preset modules are in `config/presets/`. Shared model and training defaults are in `config/default.py`.

Dual-stream VIS/IR presets are also available for HGNetv2-N:

| Dataset | Preset |
| :--- | :--- |
| FLIR | `gmrdetr_hgnetv2_n_flir` |
| LLVIP | `gmrdetr_hgnetv2_n_llvip` |
| M3FD | `gmrdetr_hgnetv2_n_m3fd` |

These presets use two independent HGNetv2 backbones, the dual encoder in `src/models/encoder/dual_encoder.py`, and the full D-FINE decoder.

## Data preparation

Download COCO2017 and update the dataset paths in `config/default.py` or in a custom preset:

```python
cfg.train_dataset_kwargs.update({
    'img_folder': '/data/COCO2017/train2017/',
    'ann_file': '/data/COCO2017/annotations/instances_train2017.json',
})
cfg.val_dataset_kwargs.update({
    'img_folder': '/data/COCO2017/val2017/',
    'ann_file': '/data/COCO2017/annotations/instances_val2017.json',
})
```

For a custom COCO-format dataset, also set `num_classes` and `remap_mscoco_category` in the preset.

IRVIS datasets use paired VIS/IR images and COCO-format annotations:

```text
dataset_root/
├── train/
│   ├── vis/
│   └── inf/
├── val/
│   ├── vis/
│   └── inf/
└── annotations/
    ├── train.json
    └── val.json
```

VIS and IR files are paired by filename stem. The dataset returns `[6, H, W]` tensors in `VIS | IR` channel order; Mosaic and geometric transforms keep both modalities synchronized. Set `root` and `input_size` in `train_dataset_kwargs` and `val_dataset_kwargs`.

## Training

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=7777 --nproc_per_node=4 \
    train.py --preset deim_hgnetv2_s_coco --seed 0
```

`train_total_batch_size` and `val_total_batch_size` are global batch sizes. The dataloader builder divides them by the distributed world size.

Example dual-stream FLIR training:

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=7777 --nproc_per_node=4 \
    train.py --preset gmrdetr_hgnetv2_n_flir --seed 0
```

Use `backbone_ir_kwargs` to override the IR backbone independently, `dual_encoder_kwargs` for fusion settings, and optional `backbone_pretrained` / `encoder_decoder_pretrained` specs for checkpoint initialization without hard-coded paths.

### Resume

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=7777 --nproc_per_node=4 \
    train.py --preset deim_hgnetv2_s_coco --resume /path/to/last.pth
```

### Fine-tune

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=7777 --nproc_per_node=4 \
    train.py --preset deim_hgnetv2_s_coco --tuning /path/to/pretrained.pth
```

### Evaluate

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=7777 --nproc_per_node=4 \
    train.py --preset deim_hgnetv2_s_coco --test-only --resume /path/to/model.pth
```

## Customization

Create a preset that returns a modified `TrainingConfig`, then pass its module name to `--preset`:

```python
from config.default import TrainingConfig


def get_config():
    cfg = TrainingConfig()
    cfg.num_classes = 80
    cfg.eval_spatial_size = (320, 320)
    cfg.train_total_batch_size = 64
    cfg.val_total_batch_size = 128
    cfg.train_transforms = [
        {'type': 'Resize', 'size': [320, 320]},
        {'type': 'SanitizeBoundingBoxes', 'min_size': 1},
        {'type': 'ConvertPILImage', 'dtype': 'float32', 'scale': True},
        {'type': 'ConvertBoxes', 'fmt': 'cxcywh', 'normalize': True},
    ]
    cfg.val_transforms = [
        {'type': 'Resize', 'size': [320, 320]},
        {'type': 'ConvertPILImage', 'dtype': 'float32', 'scale': True},
    ]
    cfg.train_collate_kwargs['base_size'] = 320
    return cfg
```

When changing the total batch size, adjust optimizer learning rates, EMA decay/warmup, and LR warmup for the new schedule.

## Tools

### Export ONNX

```shell
pip install onnx onnxsim
python tools/deployment/export_onnx.py \
    --preset deim_hgnetv2_s_coco --resume /path/to/model.pth
```

### PyTorch inference

```shell
pip install -r tools/inference/requirements.txt
python tools/inference/torch_inf.py \
    --preset deim_hgnetv2_s_coco --resume /path/to/model.pth \
    --input image.jpg --device cuda:0
```

Video inputs are also supported by `torch_inf.py`.

### Benchmark

```shell
pip install -r tools/benchmark/requirements.txt
python tools/benchmark/get_info.py --preset deim_hgnetv2_s_coco
```

## Citation

```bibtex
@inproceedings{huang2025deim,
  title={DEIM: DETR with Improved Matching for Fast Convergence},
  author={Huang, Shihua and Lu, Zhichao and Cun, Xiaodong and Yu, Yongjun and Zhou, Xiao and Shen, Xi},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```

This implementation builds on [D-FINE](https://github.com/Peterande/D-FINE) and [RT-DETR](https://github.com/lyuwenyu/RT-DETR).
