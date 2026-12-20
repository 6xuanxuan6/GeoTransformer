import argparse
import time

import torch
import torch.distributed as dist
import torch.optim as optim

from geotransformer.engine import EpochBasedTrainer

from config import make_cfg
from dataset import train_valid_data_loader
from model import create_model
from loss import OverallLoss, Evaluator


class Trainer(EpochBasedTrainer):
    def __init__(self, cfg):
        parser = argparse.ArgumentParser()
        parser.add_argument(
            '--max-epoch', type=int, default=cfg.optim.max_epoch,
            help='last epoch to train in this run (inclusive)',
        )
        parser.add_argument(
            '--activation-checkpointing', action='store_true',
            help='recompute geometric embedding and Transformer activations during backward',
        )
        super().__init__(cfg, max_epoch=cfg.optim.max_epoch, parser=parser)
        self.max_epoch = self.args.max_epoch
        if self.max_epoch < 1:
            parser.error('--max-epoch must be positive')
        self.logger.info('Training target epoch for this run: {}.'.format(self.max_epoch))
        cfg.geotransformer.activation_checkpointing = self.args.activation_checkpointing
        self.logger.info('Activation checkpointing: {}.'.format(self.args.activation_checkpointing))
        self.logger.info('Lite shared geometric self-attention: {}.'.format(cfg.geotransformer.use_lite))

        # dataloader
        start_time = time.time()
        train_loader, val_loader, neighbor_limits = train_valid_data_loader(cfg, self.distributed)
        loading_time = time.time() - start_time
        message = 'Data loader created: {:.3f}s collapsed.'.format(loading_time)
        self.logger.info(message)
        message = 'Calibrate neighbors: {}.'.format(neighbor_limits)
        self.logger.info(message)
        self.register_loader(train_loader, val_loader)

        # model, optimizer, scheduler
        model = create_model(cfg).cuda()
        model = self.register_model(model)
        optimizer = optim.Adam(model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
        self.register_optimizer(optimizer, scale_lr_with_world_size=cfg.optim.get('scale_lr_with_world_size', True))
        scheduler = optim.lr_scheduler.StepLR(optimizer, cfg.optim.lr_decay_steps, gamma=cfg.optim.lr_decay)
        self.register_scheduler(scheduler)

        # loss function, evaluator
        self.loss_func = OverallLoss(cfg).cuda()
        self.evaluator = Evaluator(cfg).cuda()

    def prepare_snapshot(self, state_dict):
        model = self.model.module if self.distributed else self.model
        converted = model.transformer.initialize_shared_projection(state_dict['model'], prefix='transformer.')
        if converted:
            if self.args.resume:
                raise ValueError('Use --snapshot to initialize Lite from a standard-model checkpoint.')
            state_dict.pop('optimizer', None)
            state_dict.pop('scheduler', None)
            self.logger.info('Lite shared projection initialized from the mean of the pretrained self-attention projections.')
        return state_dict

    def before_train_epoch(self, epoch):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.epoch_start_time = time.perf_counter()

    def after_train_epoch(self, epoch):
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.epoch_start_time
        local_stats = torch.tensor(
            [elapsed, torch.cuda.max_memory_allocated() / 1024**2, torch.cuda.max_memory_reserved() / 1024**2],
            dtype=torch.float64, device='cuda',
        )
        if self.distributed:
            rank_stats = [torch.zeros_like(local_stats) for _ in range(self.world_size)]
            dist.all_gather(rank_stats, local_stats)
        else:
            rank_stats = [local_stats]

        if self.local_rank == 0:
            for rank, stats in enumerate(rank_stats):
                seconds, allocated, reserved = stats.cpu().tolist()
                self.logger.info(
                    f'Epoch {epoch}, GPU rank {rank}: train_seconds={seconds:.3f}, '
                    f'peak_allocated_mib={allocated:.2f}, peak_reserved_mib={reserved:.2f}'
                )

    def train_step(self, epoch, iteration, data_dict):
        output_dict = self.model(data_dict)
        loss_dict = self.loss_func(output_dict, data_dict)
        result_dict = self.evaluator(output_dict, data_dict)
        loss_dict.update(result_dict)
        return output_dict, loss_dict

    def val_step(self, epoch, iteration, data_dict):
        output_dict = self.model(data_dict)
        loss_dict = self.loss_func(output_dict, data_dict)
        result_dict = self.evaluator(output_dict, data_dict)
        loss_dict.update(result_dict)
        return output_dict, loss_dict


def main():
    cfg = make_cfg()
    trainer = Trainer(cfg)
    trainer.run()


if __name__ == '__main__':
    main()
