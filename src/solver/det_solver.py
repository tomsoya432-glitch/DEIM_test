"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""

import datetime
import json
import time

import torch

from ..optim.lr_scheduler import FlatCosineLRScheduler
from ..utils import dist_utils, stats
from ._solver import BaseSolver
from .det_engine import evaluate, train_one_epoch


def _prune_epoch_checkpoints(output_dir, keep=5):
    if not dist_utils.is_main_process():
        return
    checkpoints = sorted(output_dir.glob('checkpoint[0-9][0-9][0-9][0-9].pth'))
    for checkpoint in checkpoints[:-keep]:
        checkpoint.unlink()


class DetSolver(BaseSolver):
    def fit(self):
        self.train()
        cfg = self.cfg

        _, model_stats = stats(self.model, cfg.eval_spatial_size[0])
        print(model_stats)
        print('-' * 42 + 'Start training' + '-' * 43)

        self.self_lr_scheduler = False
        if cfg.custom_lr_scheduler is not None:
            iter_per_epoch = len(self.train_dataloader)
            print(f'     ## Using Self-defined Scheduler-{cfg.custom_lr_scheduler} ## ')
            self.lr_scheduler = FlatCosineLRScheduler(
                self.optimizer,
                cfg.lr_gamma,
                iter_per_epoch,
                total_epochs=cfg.epoches,
                warmup_iter=cfg.warmup_iter,
                flat_epochs=cfg.flat_epoch,
                no_aug_epochs=cfg.no_aug_epoch,
            )
            self.self_lr_scheduler = True

        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'number of trainable parameters: {n_parameters}')

        top1 = 0
        best_stat = {'epoch': -1}
        if self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, _ = evaluate(
                module, self.criterion, self.postprocessor, self.val_dataloader,
                self.evaluator, self.device,
            )
            for key in test_stats:
                best_stat['epoch'] = self.last_epoch
                best_stat[key] = test_stats[key][0]
                top1 = test_stats[key][0]
                print(f'best_stat: {best_stat}')

        best_stat_print = best_stat.copy()
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        for epoch in range(start_epoch, cfg.epoches):
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            if epoch == self.train_dataloader.collate_fn.stop_epoch:
                last_epoch = self.last_epoch
                self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                self.last_epoch = last_epoch
                self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay
                top1 = 0
                best_stat = {'epoch': -1}
                best_stat_print = {'epoch': -1}
                print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')

            train_stats = train_one_epoch(
                self.self_lr_scheduler,
                self.lr_scheduler,
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=cfg.clip_max_norm,
                print_freq=cfg.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
            )

            if not self.self_lr_scheduler:
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()

            self.last_epoch += 1

            if self.output_dir:
                checkpoint_path = self.output_dir / f'checkpoint{epoch:04}.pth'
                dist_utils.save_on_master(self.state_dict(), checkpoint_path)
                _prune_epoch_checkpoints(self.output_dir, keep=5)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module, self.criterion, self.postprocessor, self.val_dataloader,
                self.evaluator, self.device,
            )

            for key in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for index, value in enumerate(test_stats[key]):
                        self.writer.add_scalar(f'Test/{key}_{index}', value, epoch)

                if key in best_stat:
                    best_stat['epoch'] = epoch if test_stats[key][0] > best_stat[key] else best_stat['epoch']
                    best_stat[key] = max(best_stat[key], test_stats[key][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[key] = test_stats[key][0]

                if best_stat[key] > top1:
                    best_stat_print['epoch'] = epoch
                    top1 = best_stat[key]
                    if self.output_dir:
                        filename = 'best_stg2.pth' if epoch >= self.train_dataloader.collate_fn.stop_epoch else 'best_stg1.pth'
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / filename)

                best_stat_print[key] = max(best_stat[key], top1)
                print(f'best_stat: {best_stat_print}')

                if best_stat['epoch'] == epoch and self.output_dir:
                    if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                        if test_stats[key][0] > top1:
                            top1 = test_stats[key][0]
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                    else:
                        top1 = max(test_stats[key][0], top1)
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')

            log_stats = {
                **{f'train_{key}': value for key, value in train_stats.items()},
                **{f'test_{key}': value for key, value in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters,
            }

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / 'log.txt').open('a') as file:
                    file.write(json.dumps(log_stats) + '\n')

                if coco_evaluator is not None:
                    eval_dir = self.output_dir / 'eval'
                    eval_dir.mkdir(exist_ok=True)
                    if 'bbox' in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for filename in filenames:
                            torch.save(coco_evaluator.coco_eval['bbox'].eval, eval_dir / filename)

        total_time = time.time() - start_time
        print(f'Training time {datetime.timedelta(seconds=int(total_time))}')

    def val(self):
        self.eval()
        module = self.ema.module if self.ema else self.model
        _, coco_evaluator = evaluate(
            module, self.criterion, self.postprocessor, self.val_dataloader,
            self.evaluator, self.device,
        )
        if self.output_dir:
            dist_utils.save_on_master(coco_evaluator.coco_eval['bbox'].eval, self.output_dir / 'eval.pth')
