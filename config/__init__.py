import importlib

from .default import TrainingConfig


def load_preset(name: str) -> TrainingConfig:
    module = importlib.import_module(f'config.presets.{name}')
    return module.get_config()


__all__ = ['TrainingConfig', 'load_preset']
