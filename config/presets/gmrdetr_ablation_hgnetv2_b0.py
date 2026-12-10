import importlib
import os


_DATASET_PRESETS = {
    "m3fd": "gmrdetr_M3FD_hgnetv2_b0",
    "llvip": "gmrdetr_LLVIP_hgnetv2_b0",
    "flir": "gmrdetr_FLIR_hgnetv2_b0",
}
_LOW_FUSION_CHOICES = ("bgf", "mean")
_HIGH_FUSION_CHOICES = ("cgf", "mean")


def get_config():
    dataset = os.environ.get("GMR_ABLATION_DATASET", "m3fd").lower()
    low_fusion = os.environ.get("GMR_LOW_FUSION", "bgf").lower()
    high_fusion = os.environ.get("GMR_HIGH_FUSION", "cgf").lower()

    if dataset not in _DATASET_PRESETS:
        raise ValueError(f"GMR_ABLATION_DATASET 必须为 {tuple(_DATASET_PRESETS)}。")
    if low_fusion not in _LOW_FUSION_CHOICES:
        raise ValueError(f"GMR_LOW_FUSION 必须为 {_LOW_FUSION_CHOICES}。")
    if high_fusion not in _HIGH_FUSION_CHOICES:
        raise ValueError(f"GMR_HIGH_FUSION 必须为 {_HIGH_FUSION_CHOICES}。")

    module = importlib.import_module(f"config.presets.{_DATASET_PRESETS[dataset]}")
    cfg = module.get_config()
    cfg.dual_encoder_kwargs.update({
        "low_fusion": low_fusion,
        "high_fusion": high_fusion,
    })
    cfg.output_dir = (
        f"./outputs/ablation/encoder_b0/{dataset}/{low_fusion}_{high_fusion}"
    )
    return cfg
