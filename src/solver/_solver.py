import atexit
from datetime import datetime
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

from ..utils import dist_utils


def to(module: nn.Module, device: str):
    return module.to(device) if module is not None and hasattr(module, 'to') else module


def remove_module_prefix(state_dict):
    return {
        key[7:] if key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }


class BaseSolver:
    def __init__(
        self,
        cfg,
        model,
        criterion,
        postprocessor,
        train_dataloader,
        val_dataloader,
        optimizer_builder,
        lr_scheduler_builder,
        lr_warmup_builder,
        ema_builder,
        scaler_builder,
        evaluator_builder,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.criterion = criterion
        self.postprocessor = postprocessor
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer_builder = optimizer_builder
        self.lr_scheduler_builder = lr_scheduler_builder
        self.lr_warmup_builder = lr_warmup_builder
        self.ema_builder = ema_builder
        self.scaler_builder = scaler_builder
        self.evaluator_builder = evaluator_builder

    def _setup(self):
        cfg = self.cfg
        device = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.device = device

        # Tuning weights must be loaded before the EMA copy is created.
        if cfg.tuning:
            print(f'Tuning checkpoint from {cfg.tuning}')
            self.load_tuning_state(cfg.tuning)

        self.model = dist_utils.warp_model(
            self.model.to(device),
            sync_bn=cfg.sync_bn,
            find_unused_parameters=cfg.find_unused_parameters,
        )
        self.criterion = to(self.criterion, device)
        self.postprocessor = to(self.postprocessor, device)
        self.ema = to(self.ema_builder(self.model), device)
        self.scaler = self.scaler_builder()
        self.last_epoch = cfg.last_epoch

        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        summary_dir = Path(cfg.summary_dir) if cfg.summary_dir else self.output_dir / 'summary'
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(str(summary_dir))
        atexit.register(self.writer.close)
        if dist_utils.is_main_process():
            self.writer.add_text('config', repr(cfg), 0)

    def cleanup(self):
        if self.writer:
            atexit.register(self.writer.close)

    def train(self):
        self._setup()
        self.optimizer = self.optimizer_builder(self.model)
        self.lr_scheduler = self.lr_scheduler_builder(self.optimizer)
        self.lr_warmup_scheduler = self.lr_warmup_builder(self.lr_scheduler)
        self.train_dataloader = dist_utils.warp_loader(
            self.train_dataloader, shuffle=self.train_dataloader.shuffle,
        )
        self.val_dataloader = dist_utils.warp_loader(
            self.val_dataloader, shuffle=self.val_dataloader.shuffle,
        )
        self.evaluator = self.evaluator_builder(self.val_dataloader)

        if self.cfg.resume:
            print(f'Resume checkpoint from {self.cfg.resume}')
            self.load_resume_state(self.cfg.resume)

    def eval(self):
        self._setup()
        self.val_dataloader = dist_utils.warp_loader(
            self.val_dataloader, shuffle=self.val_dataloader.shuffle,
        )
        self.evaluator = self.evaluator_builder(self.val_dataloader)

        if self.cfg.resume:
            print(f'Resume checkpoint from {self.cfg.resume}')
            self.load_resume_state(self.cfg.resume)

    def state_dict(self):
        state = {'date': datetime.now().isoformat(), 'last_epoch': self.last_epoch}
        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict'):
                state[key] = dist_utils.de_parallel(value).state_dict()
        return state

    def load_state_dict(self, state):
        if 'last_epoch' in state:
            self.last_epoch = state['last_epoch']
            print('Load last_epoch')

        for key, value in self.__dict__.items():
            if not hasattr(value, 'load_state_dict'):
                continue
            if key in state:
                dist_utils.de_parallel(value).load_state_dict(state[key])
                print(f'Load {key}.state_dict')
            elif key == 'ema':
                model = getattr(self, 'model', None)
                if model is not None:
                    model_state_dict = remove_module_prefix(model.state_dict())
                    dist_utils.de_parallel(value).load_state_dict({'module': model_state_dict})
                    print('Load ema.state_dict from model.state_dict')
            else:
                print(f'Not load {key}.state_dict')

    def load_resume_state(self, path: str):
        if path.startswith('http'):
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu')
        else:
            state = torch.load(path, map_location='cpu')
        self.load_state_dict(state)

    def load_tuning_state(self, path: str):
        if path.startswith('http'):
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu')
        else:
            state = torch.load(path, map_location='cpu')
        module = dist_utils.de_parallel(self.model)
        pretrain_state_dict = state['ema']['module'] if 'ema' in state else state['model']
        matched_state, infos = self._matched_state(module.state_dict(), pretrain_state_dict)
        module.load_state_dict(matched_state, strict=False)
        print(f'Load model.state_dict, {infos}')

    @staticmethod
    def _matched_state(state: Dict[str, torch.Tensor], params: Dict[str, torch.Tensor]):
        missed_list = []
        unmatched_list = []
        matched_state = {}
        for key, value in state.items():
            if key not in params:
                missed_list.append(key)
            elif value.shape == params[key].shape:
                matched_state[key] = params[key]
            else:
                unmatched_list.append(key)
        return matched_state, {'missed': missed_list, 'unmatched': unmatched_list}

    def fit(self):
        raise NotImplementedError

    def val(self):
        raise NotImplementedError
