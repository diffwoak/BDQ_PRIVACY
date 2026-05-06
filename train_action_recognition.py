import os
os.environ["CUDA_DEVICE_ORDER"]= "PCI_BUS_ID"
import time
import sys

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
import torch.nn.functional as F
import csv
import torchvision.models as models
from tqdm import tqdm

from models._internally_replaced_utils import load_state_dict_from_url
from models.inflate_from_2d_model import inflate_from_2d_model

from models import build_model
from utils.utils import (build_dataflow, get_augmentor,
                         save_checkpoint)
from utils.video_dataset import VideoDataSet
from utils.dataset_config import get_dataset_config
from opts import arg_parser

from torch.nn.modules.loss import _Loss
import random
import numpy as np


def train_action(data_loader, model_target, optimizer, train_criterion, epoch, display=100, steps_per_epoch=99999999999,  
    clip_gradient=None,  gpu_id=None, rank=0):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # set different random seed every epoch
    if dist.is_initialized():
        data_loader.sampler.set_epoch(epoch)

    model_target.train()

    end = time.time()
    num_batch = 0

    with tqdm(total=len(data_loader)) as t_bar:
        for i, (images, target_actor, target_action) in enumerate(data_loader):
            # measure data loading time
            data_time.update(time.time() - end)

            images = images.cuda(gpu_id, non_blocking=True)
            target_action = target_action.cuda(gpu_id, non_blocking=True)

            optimizer.zero_grad()

            # Reshape images for model_target
            B, C_T, H, W = images.shape
            num_image = C_T // 3
            images = images.reshape(B, num_image, 3, H, W)
            images = torch.transpose(images, 1, 2)  # (B, 3, num_image, H, W)

            output = model_target(images)
            loss = train_criterion(output, target_action)

            loss.backward()
            optimizer.step()

            # measure accuracy and record loss
            prec1, prec5 = accuracy(output, target_action)
            losses.update(loss.item(), images.size(0))
            top1.update(prec1[0], images.size(0))
            top5.update(prec5[0], images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            num_batch += 1
            t_bar.update(1)
            if i > steps_per_epoch:
                break

    return top1.avg, top5.avg, losses.avg, batch_time.avg, data_time.avg, num_batch


def validate_action(data_loader, model_target, val_criterion, gpu_id=None):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model_target.eval()

    with torch.no_grad(), tqdm(total=len(data_loader)) as t_bar:
        end = time.time()

        for i, (images, target_actor, target_action) in enumerate(data_loader):
            images = images.cuda(gpu_id, non_blocking=True)
            target_action = target_action.cuda(gpu_id, non_blocking=True)

            # Reshape images
            B, C_T, H, W = images.shape
            num_image = C_T // 3
            images = images.reshape(B, num_image, 3, H, W)
            images = torch.transpose(images, 1, 2)

            output = model_target(images)
            loss = val_criterion(output, target_action)

            # measure accuracy and record loss
            prec1, prec5 = accuracy(output, target_action)
            losses.update(loss.item(), images.size(0))
            top1.update(prec1[0], images.size(0))
            top5.update(prec5[0], images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            t_bar.update(1)

    return top1.avg, top5.avg, losses.avg, batch_time.avg


class AverageMeter(object):
    """Computes and stores the average and current value"""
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
    """Computes the precision@k for the specified values of k"""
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


def set_seed(seed = 3407):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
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
    print("in main_worker")
    print(args)

    num_classes, train_list_name, val_list_name, test_list_name, filename_seperator, image_tmpl, filter_video, label_file = get_dataset_config(
        args.dataset)
    args.num_classes = num_classes

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)

    if args.modality == 'rgb':
        args.input_channels = 3
    elif args.modality == 'flow':
        args.input_channels = 2 * 5

    # Only build model_target
    args.backbone_net = 'i3d_resnet'  # Use single I3D model
    model, arch_name = build_model(args)
    model_target = model

    model_target = model_target.cuda(args.gpu)

    if args.show_model:
        if args.rank == 0:
            print(f'{model_target=}')
        return 0

    if args.pretrained is not None:
        if args.rank == 0:
            print("=> using pre-trained model")
        checkpoint = torch.load(args.pretrained, map_location='cpu')
        model_target.load_state_dict(checkpoint['state_dict'], strict=False)
        del checkpoint
        torch.cuda.empty_cache()
    else:
        if args.rank == 0:
            print("=> creating model")

    if args.distributed:
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model_target.cuda(args.gpu)
            args.batch_size = int(args.batch_size / args.world_size)
            args.workers = int(args.workers / ngpus_per_node)

            if args.sync_bn:
                process_group = torch.distributed.new_group(list(range(args.world_size)))
                model_target = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_target, process_group)

            model_target = torch.nn.parallel.DistributedDataParallel(model_target, device_ids=[args.gpu])
        else:
            model_target.cuda()
            model_target = torch.nn.parallel.DistributedDataParallel(model_target)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model_target = model_target.cuda(args.gpu)
    else:
        model_target = torch.nn.DataParallel(model_target).cuda()
        args.rank = 0

    # define loss function and optimizer
    train_criterion = nn.CrossEntropyLoss().cuda(args.gpu)
    val_criterion = nn.CrossEntropyLoss().cuda(args.gpu)

    # Data loading code
    val_list = os.path.join(args.datadir, val_list_name)
    norm_value = 255
    val_augmentor = get_augmentor(False, args.input_size, scale_range=args.scale_range, mean=[110.63666788 / norm_value, 103.16065604 / norm_value, 96.29023126 / norm_value],
                                  std=[38.7568578 / norm_value, 37.88248729 / norm_value, 40.02898126 / norm_value], disable_scaleup=args.disable_scaleup,
                                  threed_data=args.threed_data,
                                  is_flow=True if args.modality == 'flow' else False,
                                  version=args.augmentor_ver)
    val_dataset = VideoDataSet(args.datadir, val_list, args.groups, args.frames_per_group,
                               num_clips=args.num_clips,
                               modality=args.modality, image_tmpl=image_tmpl,
                               dense_sampling=args.dense_sampling,
                               transform=val_augmentor, is_train=False, test_mode=False,
                               seperator=filename_seperator, filter_video=filter_video)
    val_loader = build_dataflow(val_dataset, is_train=False, batch_size=args.batch_size,
                                workers=args.workers,
                                is_distributed=args.distributed)

    log_folder = os.path.join(args.logdir, 'action_recognition')
    if args.evaluate:
        if args.rank == 0:
            if not os.path.exists(log_folder):
                os.makedirs(log_folder)
        val_top1, val_top5, val_losses, val_speed = validate_action(val_loader, model_target, val_criterion, gpu_id=args.gpu)
        if args.rank == 0:
            logfile = open(os.path.join(log_folder, 'evaluate_log.log'), 'a')
            print(
                'Val@{}: \tLoss: {:4.4f}\tTop@1: {:.4f}\tTop@5: {:.4f}\tSpeed: {:.2f} ms/batch'.format(
                    args.input_size, val_losses, val_top1, val_top5, val_speed * 1000.0),
                flush=True)
            print(
                'Val@{}: \tLoss: {:4.4f}\tTop@1: {:.4f}\tTop@5: {:.4f}\tSpeed: {:.2f} ms/batch'.format(
                    args.input_size, val_losses, val_top1, val_top5, val_speed * 1000.0),
                flush=True,
                file=logfile)
        return

    train_list = os.path.join(args.datadir, train_list_name)
    train_augmentor = get_augmentor(True, args.input_size, scale_range=args.scale_range, mean=[110.63666788 / norm_value, 103.16065604 / norm_value, 96.29023126 / norm_value],
                                  std=[38.7568578 / norm_value, 37.88248729 / norm_value, 40.02898126 / norm_value],
                                    disable_scaleup=args.disable_scaleup,
                                    threed_data=args.threed_data,
                                    is_flow=True if args.modality == 'flow' else False,
                                    version=args.augmentor_ver)
    train_dataset = VideoDataSet(args.datadir, train_list, args.groups, args.frames_per_group,
                                 num_clips=args.num_clips,
                                 modality=args.modality, image_tmpl=image_tmpl,
                                 dense_sampling=args.dense_sampling,
                                 transform=train_augmentor, is_train=True, test_mode=False,
                                 seperator=filename_seperator, filter_video=filter_video)
    train_loader = build_dataflow(train_dataset, is_train=True, batch_size=args.batch_size,
                                  workers=args.workers, is_distributed=args.distributed)


    
    # if args.backbone_net != 'i3d_pretrained':
    #     resnet50 = models.resnet50(pretrained=True)
    #     state_dict = resnet50.state_dict()
    #     new_model_state_dict = model_target.state_dict()
    #     state_d = inflate_from_2d_model(state_dict, new_model_state_dict, skipped_keys=['fc'])
    #     model_target.load_state_dict(state_d, strict=False)
    # model_target = model_target.cuda(args.gpu)


    total_epochs = args.epochs

    save_dest = args.work_dir
    if not os.path.isdir(save_dest):
        os.mkdir(save_dest)

    train_logger = Logger(save_dest + '/' + 'train.log', ['epoch', 'prec1'])
    val_logger = Logger(save_dest + '/' + 'val.log', ['epoch', 'prec1'])

    params = model_target.parameters()
    optimizer = torch.optim.SGD(params, args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov)
    if args.lr_scheduler == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-7)
    elif args.lr_scheduler == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=int(args.lr_steps[0]), gamma=0.1)
    elif args.lr_scheduler == 'multisteps':
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(x) for x in args.lr_steps], gamma=0.1)
    elif args.lr_scheduler == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
    elif args.lr_scheduler == 'warm_restart':
        scheduler = lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-7)
    else:
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-7)

    best_top1 = None
    best_state = None
    best_epoch = None

    for epoch in range(args.start_epoch, total_epochs):
        print('\n Running Action Recognition Training')

        train_top1, train_top5, train_losses, train_speed, speed_data_loader, train_steps = train_action(train_loader, model_target, optimizer,
                                                                                                         train_criterion, epoch + 1, display=args.print_freq,
                                                                                                         clip_gradient=args.clip_gradient, gpu_id=args.gpu, rank=args.rank)
        train_logger.log({'epoch': epoch, 'prec1': train_top1.item()})

        if args.distributed:
            dist.barrier()

        val_top1, val_top5, val_losses, val_speed = validate_action(val_loader, model_target, val_criterion, gpu_id=args.gpu)

        val_logger.log({'epoch': epoch, 'prec1': val_top1.item()})

        scheduler.step()

        if args.distributed:
            dist.barrier()

        print('Train: [{:03d}/{:03d}]\tLoss: {:4.4f}\tTop@1: {:.4f}\t'
              'Speed: {:.2f} ms/batch\tData loading: {:.2f} ms/batch'.format(
                epoch + 1, total_epochs, train_losses, train_top1, train_speed * 1000.0,
                speed_data_loader * 1000.0), flush=True)

        print('Val  : [{:03d}/{:03d}]\tLoss: {:4.4f}\tTop@1: {:.4f}\t'
              'Speed: {:.2f} ms/batch'.format(epoch + 1, total_epochs, val_losses, val_top1,
                                              val_speed * 1000.0), flush=True)

        if args.lr_scheduler == 'plateau':
            scheduler.step(val_losses)
        else:
            scheduler.step()

        if best_top1 is None or val_top1 > best_top1:
            best_top1 = val_top1
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model_target.state_dict().items()}
            best_path = os.path.join(save_dest, 'model_target_best.ckpt')
            torch.save({
                'net': model_target,
                'epoch': epoch,
                'state_dict': best_state,
                'acc': val_top1,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict()
            }, best_path)

        save_dict = {'net': model_target,
                     'epoch': epoch,
                     'state_dict': model_target.state_dict(),
                     'acc': best_top1,
                     'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict()
                    }

        torch.save(save_dict, save_dest + '/' + 'model_target.ckpt')


if __name__ == '__main__':
    main()