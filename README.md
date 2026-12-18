# GMR-DETR: Brightness-Guided Multimodal RGB-T Object Detection

**GMR-DETR** is a dual-stream Visible–Infrared (VIS/IR) object detection framework built on **DEIM** (DETR with Improved Matching) and **D-FINE / HGNetv2**. It pairs two independent `HGNetv2` backbones with a brightness-guided multimodal encoder (`BrightnessPrior`, `BrightnessGuidedFusion` / `BGF`, `CrossGateFormer` / `CGF`, and `CCFF` in `src/models/encoder/dual_encoder.py`) and the D-FINE FDR decoder.

This repository uses dataclass presets (`config/presets/`) and explicit builders instead of registries, YAML configuration, and reflective construction. Shared model and training defaults are defined in `config/default.py`.

## Setup

```shell
conda create -n deim python=3.11.9
conda activate deim
pip install -r requirements.txt
