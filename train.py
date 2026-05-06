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

from models._internally_replaced_utils import load_state_dict_from_url
from models.inflate_from_2d_model import inflate_from_2d_model

from models import build_model
from utils.utils import (train, validate, train1, validate1, build_dataflow, get_augmentor,
                         save_checkpoint)
from utils.video_dataset import VideoDataSet
from utils.dataset_config import get_dataset_config
from opts import arg_parser


from torch.nn.modules.loss import _Loss
import random
import numpy as np

def set_seed(seed = 3407):
    torch.manual_seed(seed)
    # 如果你使用 CUDA，还需要设置 CUDA 的随机种子
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多 GPU
    # 设置 Python 的随机种子
    random.seed(seed)

    # 设置 NumPy 的随机种子
    np.random.seed(seed)

class Logger(object):
    def __init__(self, path, header):
        self.log_file = open(path, 'w')
        self.logger = csv.writer(self.log_file, delimiter='\t')
        self.logger.writerow(header)
        self.header = header

    def __del(self):
        self.log_file.close()

    def log(self, values):
        write_values = []
        for col in self.header:
            assert col in values
            write_values.append(values[col])
        self.logger.writerow(write_values)
        self.log_file.flush()


class EntropyLoss(_Loss):
    def __init__(self, size_average=None, reduce=None, reduction='mean'):
        super(EntropyLoss, self).__init__(size_average, reduce, reduction)

    # input is probability distribution of output classes
    def forward(self, input):
        if (input < 0).any() or (input > 1).any():
            raise Exception('Entropy Loss takes probabilities 0<=input<=1')

        input = input + 1e-16  # for numerical stability while taking log
        H = -torch.mean(torch.sum(input * torch.log(input), dim=1))
        return H


def main():
    global args
    parser = arg_parser()
    args = parser.parse_args()
    # from pdb import set_trace
    # set_trace()

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    ngpus_per_node = torch.cuda.device_count()
    set_seed()
    if args.multiprocessing_distributed:
        # Since we have ngpus_per_node processes per node, the total world_size
        # needs to be adjusted accordingly
        args.world_size = ngpus_per_node * args.world_size
        # Use torch.multiprocessing.spawn to launch distributed processes: the
        # main_worker process function
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        # Simply call main_worker function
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
            # For multiprocessing distributed training, rank needs to be the
            # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)

    if args.modality == 'rgb':
        args.input_channels = 3
    elif args.modality == 'flow':
        args.input_channels = 2 * 5

    model, arch_name = build_model(args)

    arch_name = 'privacy_action_recognition'

    # from pdb import set_trace
    # set_trace()

    model_degrad = model[0]  # anonymizer
    model_target = model[1]  # i3d-50
    model_budget = model[2]  # resnet50
    model_target1 = model[3] # i3d-50
    model_budget1 = model[4] # resnet50

    '''
    mean = model.mean(args.modality)
    std = model.std(args.modality)

    # overwrite mean and std if they are presented in command
    if args.mean is not None:
        if args.modality == 'rgb':
            if len(args.mean) != 3:
                raise ValueError("When training with rgb, dim of mean must be three.")
        elif args.modality == 'flow':
            if len(args.mean) != 1:
                raise ValueError("When training with flow, dim of mean must be three.")
        mean = args.mean

    if args.std is not None:
        if args.modality == 'rgb':
            if len(args.std) != 3:
                raise ValueError("When training with rgb, dim of std must be three.")
        elif args.modality == 'flow':
            if len(args.std) != 1:
                raise ValueError("When training with flow, dim of std must be three.")
        std = args.std
    '''
    # from pdb import set_trace
    # set_trace()

    # print(f"Number of available GPUs: {torch.cuda.device_count()}")

    model_degrad = model_degrad.cuda(args.gpu)
    model_target = model_target.cuda(args.gpu)
    model_budget = model_budget.cuda(args.gpu)
    model_target1 = model_target1.cuda(args.gpu)
    model_budget1 = model_budget1.cuda(args.gpu)
    print(model_degrad)

    '''
    model_degrad.eval()
    model_target.eval()
    model_budget.eval()
    model_target1.eval()
    model_budget1.eval()
    '''
    if args.show_model:
        if args.rank == 0:
            print(f'{model_degrad=}')
            print(f'{model_target=}')
            print(f'{model_budget=}')
            print(f'{model_target1=}')
            print(f'{model_budget1=}')
        return 0
    
    
    if args.pretrained is not None:
        if args.rank == 0:
            print("=> using pre-trained model '{}'".format(arch_name))
        checkpoint = torch.load(args.pretrained, map_location='cpu')
        state_dict = checkpoint.get('state_dict', checkpoint)
        if args.backbone_net == 'cspnet':
            model_target.load_state_dict(state_dict, strict=False)
            model_target1.load_state_dict(state_dict, strict=False)
        else:
            model.load_state_dict(state_dict, strict=False)
        del checkpoint  # dereference seems crucial
        torch.cuda.empty_cache()
    else:
        if args.rank == 0:
            print("=> creating model '{}'".format(arch_name))


    if args.distributed:
        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            # When using a single GPU per process and per
            # DistributedDataParallel, we need to divide the batch size
            # ourselves based on the total number of GPUs we have
            # the batch size should be divided by number of nodes as well
            args.batch_size = int(args.batch_size / args.world_size)
            args.workers = int(args.workers / ngpus_per_node)

            if args.sync_bn:
                process_group = torch.distributed.new_group(list(range(args.world_size)))
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model, process_group)

            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        else:
            model.cuda()
            # DistributedDataParallel will divide and allocate batch_size to all
            # available GPUs if device_ids are not set
            model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model_degrad = model_degrad.cuda(args.gpu)
        model_target = model_target.cuda(args.gpu)
        model_budget = model_budget.cuda(args.gpu)
        model_target1 = model_target1.cuda(args.gpu)
        model_budget1 = model_budget1.cuda(args.gpu)
    else:
        # DataParallel will divide and allocate batch_size to all available GPUs
        # assign rank to 0
        model_degrad = torch.nn.DataParallel(model_degrad).cuda()
        model_target = torch.nn.DataParallel(model_target).cuda()
        model_budget = torch.nn.DataParallel(model_budget).cuda()
        model_target1 = torch.nn.DataParallel(model_target1).cuda()
        model_budget1 = torch.nn.DataParallel(model_budget1).cuda()
        args.rank = 0



    # define loss function (criterion) and optimizer
    train_criterion = nn.CrossEntropyLoss().cuda(args.gpu)
    val_criterion = nn.CrossEntropyLoss().cuda(args.gpu)
    train_smoothl1_criterion = nn.SmoothL1Loss(reduction='mean').cuda(args.gpu)
    train_entropy_criterion = EntropyLoss().cuda(args.gpu)
    val_entropy_criterion = EntropyLoss().cuda(args.gpu)
    reconst_criterion = nn.MSELoss().cuda(args.gpu)


    norm_value= 255
    if args.augmentor_ver == 'v3':
        norm_cfg = {'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5]}
        # norm_cfg = {'mean': [110.63666788 / norm_value, 103.16065604 / norm_value, 96.29023126 / norm_value],
        #             'std': [38.7568578 / norm_value, 37.88248729 / norm_value, 40.02898126 / norm_value]}
    else:
        norm_cfg = {'mean': [110.63666788 / norm_value, 103.16065604 / norm_value, 96.29023126 / norm_value],
                    'std': [38.7568578 / norm_value, 37.88248729 / norm_value, 40.02898126 / norm_value]}

    # Data loading code
    val_list = os.path.join(args.datadir, val_list_name)
    val_augmentor = get_augmentor(False, args.input_size, scale_range=args.scale_range, **norm_cfg, disable_scaleup=args.disable_scaleup,
                                  threed_data=args.threed_data,
                                  is_flow=True if args.modality == 'flow' or args.augmentor_ver == 'v3' else False,
                                  version=args.augmentor_ver)
    val_dataset = VideoDataSet(args.datadir, val_list, args.groups, args.frames_per_group, # 采样 groups=16 组 图片，每组 frames_per_group=1 帧
                               num_clips=args.num_clips,
                               modality=args.modality, image_tmpl=image_tmpl,  # image_tmpl 图片格式前缀
                               dense_sampling=args.dense_sampling,
                               transform=val_augmentor, is_train=False, test_mode=False,  # test模式不加载label
                               seperator=filename_seperator, filter_video=filter_video)
    val_loader = build_dataflow(val_dataset, is_train=False, batch_size=len(val_dataset), #args.batch_size,
                                workers=0,#args.workers,
                                is_distributed=False)#args.distributed)

    log_folder = os.path.join(args.logdir, arch_name)
    
    if args.evaluate:
        if args.rank == 0:
            if not os.path.exists(log_folder):
                os.makedirs(log_folder)
        val_top1, val_top5, val_losses, val_speed = validate(val_loader, model, val_criterion,
                                                             gpu_id=args.gpu)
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
    train_augmentor = get_augmentor(False, args.input_size, scale_range=args.scale_range, **norm_cfg,
                                    disable_scaleup=args.disable_scaleup,
                                    threed_data=args.threed_data,
                                    is_flow=True if args.modality == 'flow' or args.augmentor_ver == 'v3' else False,
                                    version=args.augmentor_ver)
    train_dataset = VideoDataSet(args.datadir, train_list, args.groups, args.frames_per_group,
                                 num_clips=args.num_clips,
                                 modality=args.modality, image_tmpl=image_tmpl,
                                 dense_sampling=args.dense_sampling,
                                 transform=train_augmentor, is_train=True, test_mode=False,
                                 seperator=filename_seperator, filter_video=filter_video)
    train_loader = build_dataflow(train_dataset, is_train=True, batch_size=args.batch_size,
                                  workers=args.workers, is_distributed=args.distributed)


    
    sys.stdout.flush()


    # 加载model_target预训练权重
    kinetics_path = "./resnet50-19c8e357.pth"
    if os.path.exists(kinetics_path):
        state_dict = torch.load(kinetics_path)
    else:
        print("Pretrained weights file not found. Loading from torchvision.models.resnet50(pretrained=True)...")
        resnet50 = models.resnet50(pretrained=True)
        state_dict = resnet50.state_dict()
    if args.backbone_net != 'i3d_pretrained':
        new_model_state_dict = model_target.state_dict()
        state_d = inflate_from_2d_model(state_dict, new_model_state_dict,skipped_keys=['fc'])
        model_target.load_state_dict(state_d, strict=False)
    model_target = model_target.cuda(args.gpu)

    if args.backbone_net != 'i3d_pretrained':
        new_model_state_dict = model_target1.state_dict()
        state_d = inflate_from_2d_model(state_dict, new_model_state_dict, skipped_keys=['fc'])
        model_target1.load_state_dict(state_d, strict=False)
    model_target1 = model_target1.cuda(args.gpu)

    # 加载model_budget预训练权重
    sys.stdout.flush()
    imagenet_path = "./resnet50-19c8e357.pth"
    if os.path.exists(imagenet_path):
        checkpoint = torch.load(imagenet_path)
    else:
        print("Pretrained weights file not found. Loading from torchvision.models.resnet50(pretrained=True)...")
        resnet50 = models.resnet50(pretrained=True)
        checkpoint = resnet50.state_dict()
    model_budget.load_state_dict(checkpoint, strict= False)
    model_budget = model_budget.cuda(args.gpu)

    model_budget1.load_state_dict(checkpoint, strict= False)
    model_budget1 = model_budget1.cuda(args.gpu)


    total_epochs= args.epochs

    save_dest = args.work_dir
    if not os.path.isdir(save_dest):
        os.mkdir(save_dest)

    ctr=0
    while ctr<1:
        # ----------------- START OF Adv TRAINING------------------#
        train_logger = Logger(save_dest+'/'+'adv_train_'+str(ctr)+'.log',['epoch','prec1_T', 'prec1_B'])
        val_logger = Logger(save_dest+'/'+'adv_val_'+str(ctr)+'.log',['epoch','prec1_T', 'prec1_B'])
        
        params_t = list(model_target.parameters())+list(model_degrad.parameters())
        params_b = model_budget.parameters()
        optimizer_t = torch.optim.SGD(params_t, args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov)
        optimizer_b = torch.optim.SGD(params_b, args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov)
        scheduler_t = lr_scheduler.CosineAnnealingLR(optimizer_t, T_max=total_epochs, eta_min=1e-7)
        scheduler_b = lr_scheduler.CosineAnnealingLR(optimizer_b, T_max=total_epochs, eta_min=1e-7)

        best_degrad_score = None
        best_degrad_state = None
        best_degrad_epoch = None
        
        for epoch in range(args.start_epoch, total_epochs):
            
            print('\n Running Adv Training Now '+str(ctr))
            trainT_top1, trainT_top5, trainB_top1, trainB_top5, train_losses, train_speed, speed_data_loader, train_steps = train(train_loader, model_degrad, model_target, model_budget, optimizer_t,  
                                                                                                                 optimizer_b, train_criterion, train_entropy_criterion,train_smoothl1_criterion,  epoch + 1, display =  
                                                                                                                 args.print_freq, clip_gradient=args.clip_gradient, gpu_id=args.gpu, rank=args.rank, step='adv', 
                                                                                                                 alp= args.alpha)
            train_logger.log({'epoch': epoch,'prec1_T': trainT_top1.item(), 'prec1_B': trainB_top1.item()})

            if args.distributed:
                dist.barrier()

            valT_top1, valT_top5,  valB_top1, valB_top5, val_losses, val_speed = validate(val_loader, model_degrad, model_target, model_budget, val_criterion, gpu_id= args.gpu)

            val_logger.log({'epoch': epoch,'prec1_T': valT_top1.item(), 'prec1_B': valB_top1.item()})

            scheduler_t.step()
            scheduler_b.step()

            if args.distributed:
                dist.barrier()

            print('Train: [{:03d}/{:03d}]\tLoss: {:4.4f}\tTopT@1: {:.4f}\tTopB@1: {:.4f}\t'
                      'Speed: {:.2f} ms/batch\tData loading: {:.2f} ms/batch'.format(
                        epoch + 1, total_epochs, train_losses, trainT_top1, trainB_top1, train_speed * 1000.0,
                        speed_data_loader * 1000.0), flush=True)
               
            print('Val  : [{:03d}/{:03d}]\tLoss: {:4.4f}\tTopT@1: {:.4f}\tTopB@1: {:.4f}\t'
                      'Speed: {:.2f} ms/batch'.format(epoch + 1, total_epochs, val_losses, valT_top1,
                                                      valB_top1, val_speed * 1000.0),flush=True)

            degrad_score = valT_top1.item() - valB_top1.item()
            if epoch >= 20 and (best_degrad_score is None or degrad_score > best_degrad_score):
                best_degrad_score = degrad_score
                best_degrad_epoch = epoch
                best_degrad_state = {k: v.cpu().clone() for k, v in model_degrad.state_dict().items()}
                best_degrad_path = os.path.join(save_dest, 'model_degrad_best_{}.ckpt'.format(ctr))
                torch.save({
                    'net': model_degrad,
                    'epoch': epoch,
                    'state_dict': best_degrad_state,
                    'acc': valT_top1,
                    'privacy_acc': valB_top1,
                    'optimizer': optimizer_t.state_dict(),
                    'scheduler': scheduler_t.state_dict()
                }, best_degrad_path)

            is_best = valT_top1
            best_top1 = valT_top1

            save_dict = {'net': model_degrad,
                         'epoch': epoch,
                         'state_dict': model_degrad.state_dict(),
                         'acc': best_top1,
                         'optimizer': optimizer_t.state_dict(),
                         'scheduler': scheduler_t.state_dict()
                        }
              
            torch.save(save_dict, save_dest+'/'+ 'model_degrad_'+str(ctr)+'.ckpt')
              
            save_dict = {'net': model_target,
                         'epoch': epoch,
                         'state_dict': model_target.state_dict(),
                         'acc': best_top1,
                         'optimizer': optimizer_t.state_dict(),
                         'scheduler': scheduler_t.state_dict()
                        }

              
            torch.save(save_dict, save_dest+'/'+ 'model_target_'+str(ctr)+'.ckpt')
              
            save_dict = {'net': model_budget,
                         'epoch': epoch,
                         'state_dict': model_budget.state_dict(),
                         'acc': best_top1,
                         'optimizer': optimizer_b.state_dict(),
                         'scheduler': scheduler_b.state_dict()
                        }
            torch.save(save_dict, save_dest+'/'+ 'model_budget_'+str(ctr)+'.ckpt')        
        #----------------- END OF Adv TRAINING------------------#

        # if best_degrad_state is not None:
        #     model_degrad.load_state_dict(best_degrad_state)
        #     print('Loaded best adversarial model_degrad from epoch {} with score {:.4f}'.format(best_degrad_epoch, best_degrad_score))
        

        
        # #----------------- START OF TARGET MODEL TRAINING------------------#
        # # TARGET 评估 , 锁 anonymizer 参数， 只更新 target
        train_logger = Logger(save_dest+'/'+'model_target_train_'+str(ctr)+'.log',['epoch','prec1_T', 'prec1_B'])
        val_logger = Logger(save_dest+'/'+'model_target_val_'+str(ctr)+'.log',['epoch','prec1_T', 'prec1_B'])

        # sys.stdout.flush() # load pretrain
        # checkpoint = torch.load(kinetics_path)
        # model_target1.load_state_dict(checkpoint['state_dict'], strict= False)


        params = model_target1.parameters()
        optimizer = torch.optim.SGD(params, args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max= total_epochs, eta_min=1e-7)

        for epoch in range(args.start_epoch, total_epochs):
            print('\n Running Target Model Now')
            trainT_top1, trainT_top5, trainB_top1, trainB_top5, train_losses, train_speed, speed_data_loader, train_steps = train1(train_loader, model_degrad, model_target1, model_budget1, optimizer,  
                                                                                                                 train_criterion, train_entropy_criterion,  epoch + 1, display =  
                                                                                                                 args.print_freq, clip_gradient=args.clip_gradient, gpu_id= args.gpu, rank=args.rank, step='target', d=ctr)
            train_logger.log({'epoch': epoch,'prec1_T': trainT_top1.item(), 'prec1_B': trainB_top1.item()})
            if args.distributed:
                dist.barrier()
                
            valT_top1, valT_top5,  valB_top1, valB_top5, val_losses, val_speed = validate1(val_loader, model_degrad, model_target1, model_budget1, val_criterion, step='target', gpu_id= args.gpu,  d=ctr)
            val_logger.log({'epoch': epoch,'prec1_T': valT_top1.item(), 'prec1_B': valB_top1.item()})
            scheduler.step()
            if args.distributed:
                dist.barrier()
            
            print('Train: [{:03d}/{:03d}]\tLoss: {:4.4f}\tTopT@1: {:.4f}\tTopB@1: {:.4f}\t'
                      'Speed: {:.2f} ms/batch\tData loading: {:.2f} ms/batch'.format(
                        epoch + 1, total_epochs, train_losses, trainT_top1, trainB_top1, train_speed * 1000.0,
                        speed_data_loader * 1000.0), flush=True)
               
            print('Val  : [{:03d}/{:03d}]\tLoss: {:4.4f}\tTopT@1: {:.4f}\tTopB@1: {:.4f}\t'
                      'Speed: {:.2f} ms/batch'.format(epoch + 1, total_epochs, val_losses, valT_top1,
                                                      valB_top1, val_speed * 1000.0),flush=True)
            is_best = valT_top1
            best_top1 = valT_top1
                 
            save_dict = {'net': model_target1,
                         'epoch': epoch,
                         'state_dict': model_target1.state_dict(),
                         'acc': best_top1,
                         'optimizer': optimizer.state_dict(),
                         'scheduler': scheduler.state_dict()
                        }
            torch.save(save_dict, save_dest+'/'+ 'model_target_'+str(ctr)+'.ckpt')        
        #----------------- END OF TARGET MODEL TRAINING------------------#
        

        #----------------- START OF BUDGET MODEL TRAINING------------------#
        # BUDGET 评估， 锁 anonymizer 参数， 只更新 BUDGET
        train_logger = Logger(save_dest+'/'+'model_budget_train_'+str(ctr)+'.log',['epoch','prec1_T', 'prec1_B'])
        val_logger = Logger(save_dest+'/'+'model_budget_val_'+str(ctr)+'.log',['epoch','prec1_T', 'prec1_B'])
        sys.stdout.flush() 
        # checkpoint = torch.load(imagenet_path)
        # model_budget1.load_state_dict(checkpoint['state_dict'], strict= False)        
        
        params = model_budget1.parameters()
        optimizer = torch.optim.SGD(params, args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max= total_epochs, eta_min=1e-7)

        for epoch in range(args.start_epoch, total_epochs):
            print('\n Running Budget Model Now')
            trainT_top1, trainT_top5, trainB_top1, trainB_top5, train_losses, train_speed, speed_data_loader, train_steps = train1(train_loader, model_degrad, model_target1, model_budget1, optimizer,  
                                                                                                                  train_criterion, train_entropy_criterion,  epoch + 1, display =  
                                                                                                                 args.print_freq, clip_gradient=args.clip_gradient, gpu_id= args.gpu, rank=args.rank, step='budget',  d=ctr)

            train_logger.log({'epoch': epoch,'prec1_T': trainT_top1.item(), 'prec1_B': trainB_top1.item()})

            if args.distributed:
                dist.barrier()
            valT_top1, valT_top5,  valB_top1, valB_top5, val_losses, val_speed = validate1(val_loader, model_degrad, model_target1, model_budget1,val_criterion, step='budget', gpu_id= args.gpu,  d=ctr)
            val_logger.log({'epoch': epoch,'prec1_T': valT_top1.item(), 'prec1_B': valB_top1.item()})
            scheduler.step()

            if args.distributed:
                dist.barrier()
            
            print('Train: [{:03d}/{:03d}]\tLoss: {:4.4f}\tTopT@1: {:.4f}\tTopB@1: {:.4f}\t'
                      'Speed: {:.2f} ms/batch\tData loading: {:.2f} ms/batch'.format(
                        epoch + 1, total_epochs, train_losses, trainT_top1, trainB_top1, train_speed * 1000.0,
                        speed_data_loader * 1000.0), flush=True)            
            print('Val  : [{:03d}/{:03d}]\tLoss: {:4.4f}\tTopT@1: {:.4f}\tTopB@1: {:.4f}\t'
                      'Speed: {:.2f} ms/batch'.format(epoch + 1, total_epochs, val_losses, valT_top1,
                                                      valB_top1, val_speed * 1000.0),flush=True)

            is_best = valT_top1
            best_top1 = valT_top1
            save_dict = {'net': model_budget1,
                         'epoch': epoch,
                         'state_dict': model_budget1.state_dict(),
                         'acc': best_top1,
                         'optimizer': optimizer.state_dict(),
                         'scheduler': scheduler.state_dict()
                        }
            torch.save(save_dict, save_dest+'/'+ 'model_budget_'+str(ctr)+'.ckpt')         
        #----------------- END OF BUDGET MODEL TRAINING------------------#

        ctr+=1
        


if __name__ == '__main__':
    main()
