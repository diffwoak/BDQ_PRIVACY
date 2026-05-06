#!/usr/bin/env python3
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import time
import sys
import random
import csv

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torch.multiprocessing as mp
from torch.optim import lr_scheduler

# 引入 tqdm
from tqdm import tqdm
# 引入混合精度训练模块 (AMP)
from torch.amp import autocast, GradScaler

from models.threed_models.CSPNet import CDAFBackbone
from utils.utils import build_dataflow, get_augmentor
from utils.video_dataset import VideoDataSet
from utils.dataset_config import get_dataset_config
from opts import arg_parser


def set_seed(seed=3407):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)


class Logger(object):
    def __init__(self, path, header):
        self.log_file = open(path, 'w')
        self.logger = csv.writer(self.log_file, delimiter='\t')
        self.logger.writerow(header)
        self.header = header

    def __del__(self):
        self.log_file.close()

    def log(self, values):
        write_values = []
        for col in self.header:
            assert col in values
            write_values.append(values[col])
        self.logger.writerow(write_values)
        self.log_file.flush()


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1, 2)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def train_action(data_loader, model_target, optimizer, train_criterion, epoch,
                 clip_gradient=None, gpu_id=None, rank=0, scaler=None, accumulation_steps=4):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    if dist.is_initialized():
        data_loader.sampler.set_epoch(epoch)

    model_target.train()
    end = time.time()
    num_batch = 0

    # 初始清空梯度
    optimizer.zero_grad()

    pbar = tqdm(data_loader, desc=f"Train Epoch {epoch}", disable=(rank != 0))

    for i, (images, target_actor, target_action) in enumerate(pbar):
        data_time.update(time.time() - end)

        images = images.cuda(gpu_id, non_blocking=True)
        target_action = target_action.cuda(gpu_id, non_blocking=True)

        B, C_T, H, W = images.shape
        num_image = C_T // 3
        images = images.reshape(B, num_image, 3, H, W)
        images = torch.transpose(images, 1, 2)

        # 1. 损失缩放：除以累积步数
        with autocast('cuda', enabled=scaler is not None):
            output = model_target(images)
            loss = train_criterion(output, target_action)
            loss_for_backward = loss / accumulation_steps

        # 2. 梯度反向传播（累加）
        if scaler is not None:
            scaler.scale(loss_for_backward).backward()
        else:
            loss_for_backward.backward()

        # 3. 达到累积步数执行更新
        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(data_loader):
            if scaler is not None:
                if clip_gradient is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model_target.parameters(), clip_gradient)
                scaler.step(optimizer)
                scaler.update()
            else:
                if clip_gradient is not None:
                    torch.nn.utils.clip_grad_norm_(model_target.parameters(), clip_gradient)
                optimizer.step()
            
            optimizer.zero_grad() # 更新后清空梯度

        prec1, prec5 = accuracy(output, target_action)
        losses.update(loss.item(), images.size(0))
        top1.update(prec1[0], images.size(0))
        top5.update(prec5[0], images.size(0))

        batch_time.update(time.time() - end)
        end = time.time()
        num_batch += 1

        if rank == 0:
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'Top@1': f'{top1.avg:.2f}',
                'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })

    return top1.avg, top5.avg, losses.avg, batch_time.avg, data_time.avg, num_batch


def validate_action(data_loader, model_target, val_criterion, gpu_id=None, rank=0):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model_target.eval()
    end = time.time()

    pbar = tqdm(data_loader, desc="Validating", leave=False, disable=(rank != 0))

    with torch.no_grad():
        for i, (images, target_actor, target_action) in enumerate(pbar):
            images = images.cuda(gpu_id, non_blocking=True)
            target_action = target_action.cuda(gpu_id, non_blocking=True)

            B, C_T, H, W = images.shape
            num_image = C_T // 3
            images = images.reshape(B, num_image, 3, H, W)
            images = torch.transpose(images, 1, 2)

            output = model_target(images)
            loss = val_criterion(output, target_action)

            prec1, prec5 = accuracy(output, target_action)
            losses.update(loss.item(), images.size(0))
            top1.update(prec1[0], images.size(0))
            top5.update(prec5[0], images.size(0))
            batch_time.update(time.time() - end)
            end = time.time()
            
            if rank == 0:
                pbar.set_postfix({'Val_Loss': f'{losses.avg:.4f}', 'Top@1': f'{top1.avg:.2f}'})

    return top1.avg, top5.avg, losses.avg, batch_time.avg


def main():
    global args
    parser = arg_parser()
    args = parser.parse_args()
    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    ngpus_per_node = torch.cuda.device_count()
    set_seed()
    if args.multiprocessing_distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    cudnn.benchmark = args.cudnn_benchmark
    args.gpu = int(gpu)
    
    num_classes, train_list_name, val_list_name, test_list_name, filename_seperator, image_tmpl, filter_video, label_file = get_dataset_config(
        args.dataset)
    args.num_classes = num_classes

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)

    if args.rank == 0:
        print(f"Using GPU: {args.gpu} for training")

    model_target = CDAFBackbone(num_classes=num_classes)

    if args.pretrained is not None:
        checkpoint = torch.load(args.pretrained, map_location='cpu')
        state_dict = checkpoint.get('state_dict', checkpoint)
        model_target.load_state_dict(state_dict, strict=False)
        del checkpoint
        torch.cuda.empty_cache()

    model_target = model_target.cuda(args.gpu)

    if args.show_model:
        if args.rank == 0:
            print(f'{model_target=}')
        return 0

    train_list = os.path.join(args.datadir, train_list_name)
    val_list = os.path.join(args.datadir, val_list_name)
    
    norm_cfg = {'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5]}
    train_augmentor = get_augmentor(True, args.input_size, scale_range=args.scale_range,
                                    **norm_cfg,
                                    disable_scaleup=args.disable_scaleup,
                                    threed_data=args.threed_data,
                                    is_flow=True,
                                    version='v3')
    
    val_augmentor = get_augmentor(False, args.input_size, scale_range=args.scale_range,
                                  **norm_cfg,
                                  disable_scaleup=args.disable_scaleup,
                                  threed_data=args.threed_data,
                                  is_flow=True,
                                  version='v3')

    train_dataset = VideoDataSet(args.datadir, train_list, args.groups, args.frames_per_group,
                                 num_clips=args.num_clips,
                                 modality=args.modality, image_tmpl=image_tmpl,
                                 dense_sampling=args.dense_sampling,
                                 transform=train_augmentor, is_train=True, test_mode=False,
                                 seperator=filename_seperator, filter_video=filter_video)
    val_dataset = VideoDataSet(args.datadir, val_list, args.groups, args.frames_per_group,
                               num_clips=args.num_clips,
                               modality=args.modality, image_tmpl=image_tmpl,
                               dense_sampling=args.dense_sampling,
                               transform=val_augmentor, is_train=False, test_mode=False,
                               seperator=filename_seperator, filter_video=filter_video)

    train_loader = build_dataflow(train_dataset, is_train=True, batch_size=args.batch_size,
                                  workers=args.workers, is_distributed=args.distributed)
    val_loader = build_dataflow(val_dataset, is_train=False, batch_size=args.batch_size,
                                workers=args.workers, is_distributed=args.distributed)

    if args.evaluate:
        criterion = nn.CrossEntropyLoss().cuda(args.gpu)
        val_top1, val_top5, val_losses, val_speed = validate_action(val_loader, model_target, criterion, gpu_id=args.gpu, rank=args.rank)
        return

    # 训练配置
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1).cuda(args.gpu)
    optimizer = torch.optim.AdamW(model_target.parameters(), args.lr, weight_decay=0.05)
    scaler = GradScaler()

    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)

    save_dest = args.work_dir
    if args.rank == 0 and not os.path.isdir(save_dest):
        os.makedirs(save_dest, exist_ok=True)

    train_logger = Logger(os.path.join(save_dest, 'train.log'), ['epoch', 'prec1', 'loss']) if args.rank == 0 else None
    val_logger = Logger(os.path.join(save_dest, 'val.log'), ['epoch', 'prec1', 'loss']) if args.rank == 0 else None

    best_top1 = 0.0

    for epoch in range(args.start_epoch, args.epochs):
        # 此处设置 accumulation_steps=4，等效 Batch Size = 8 * 4 = 32
        train_top1, _, train_losses, _, _, _ = train_action(
            train_loader, model_target, optimizer, criterion, epoch + 1,
            clip_gradient=args.clip_gradient, gpu_id=args.gpu, rank=args.rank, 
            scaler=scaler, accumulation_steps=2)
        
        if args.distributed:
            dist.barrier()

        val_top1, _, val_losses, _ = validate_action(val_loader, model_target, criterion, gpu_id=args.gpu, rank=args.rank)

        scheduler.step()

        if args.rank == 0:
            train_logger.log({'epoch': epoch + 1, 'prec1': train_top1.item(), 'loss': train_losses})
            val_logger.log({'epoch': epoch + 1, 'prec1': val_top1.item(), 'loss': val_losses})
            
            print(f'Epoch [{epoch+1}/{args.epochs}] Train_Loss: {train_losses:.4f} Val_Prec@1: {val_top1:.2f}')

            is_best = val_top1 > best_top1
            if is_best:
                best_top1 = val_top1
                torch.save({
                    'epoch': epoch,
                    'state_dict': model_target.state_dict(),
                    'acc': val_top1,
                }, os.path.join(save_dest, 'model_target_best.ckpt'))

            torch.save({'state_dict': model_target.state_dict()}, os.path.join(save_dest, 'model_target_last.ckpt'))

        if args.distributed:
            dist.barrier()


if __name__ == '__main__':
    main()