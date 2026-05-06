import os
os.environ["CUDA_DEVICE_ORDER"]= "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]= "0"
import shutil
import time
import sys
import warnings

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
import tensorboard_logger
import torch.nn.functional as F
import csv

from models._internally_replaced_utils import load_state_dict_from_url

from models import build_model
from utils.utils import (train, validate,train1, validate1, build_dataflow, get_augmentor,
                         save_checkpoint)
from utils.video_dataset import VideoDataSet
from utils.dataset_config import get_dataset_config
from opts import arg_parser


import torch
from  torch.nn.modules.loss import _Loss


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

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    ngpus_per_node = torch.cuda.device_count()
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

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.modality == 'rgb':
        args.input_channels = 3
    num_classes, train_list_name, val_list_name, test_list_name, filename_seperator, image_tmpl, filter_video, label_file = get_dataset_config(
        args.dataset)
    args.num_classes = num_classes

    args.backbone_net = 'i3dBDQ'   # 原始BDQ
    # args.backbone_net = 'i3dBDQ'  # 新的

    model, arch_name = build_model(args, test_mode=True)
    model_degrad= model[0]
    model_degrad.eval()

    # 提前测好的编码和解码时间
    encodec={32:0.3245165109634399,
             64:0.5523311138153076,
             128:1.0454609632492065}  
    decodec={32:0.05876564979553223,
            64:0.0826636791229248,
            128:0.13485138416290282}

    # for frame in [32,64,128]:
        # for batch in [1,4,8]:
    for frame in [128]:
        for batch in [1]:    
            tim = 0
            for i in range(3):
                cur= time.time()
                x = torch.rand(batch,frame*3,720, 480)
                outputs = model_degrad(x)   #
                ans = time.time()-cur
                tim+=ans
            tot = tim/3 + batch *encodec[frame] + batch *decodec[frame]
            print('%.3f(%.1f\%%)'%(tot,ans/tot*100),end="&")
        print()

    # cur= time.time()

# rebuttal实验
#方法推理 128 帧的 720 * 480 帧时的时间消耗：
# 16.454(93.0\%)&

# 方法推理 128 帧的 1280 * 720 帧时的时间消耗：
# 41.144(99.8\%)&



# 1.844(81.2\%)&7.996(77.4\%)&15.217(82.2\%)&
# 3.663(81.7\%)&14.199(82.6\%)&28.686(87.8\%)&
# 7.128(85.1\%)&27.732(84.9\%)&54.331(79.1\%)&
      



# 0.9326095342636108, 1.8052180290222166, 3.2149698257446286,
# 7.054400253295898, 12.950512552261351, 24.63104543685913,
# 14.150245761871338, 25.954551506042478, 48.08611531257629,
# 0.9066965341567993,3.82901611328125,7.7872827529907225,11.64516634941101,15.385441637039184,
# 1.9591057777404783,7.263066720962524,12.663412714004515,21.480839347839357,25.68944888114929,
# 3.586603832244873,12.61040573120117,25.069887018203733,38.47786154747009,52.57940859794616,

    # x = torch.rand(1, 96, 224, 224)
    # # outputs = model_degrad(x)   #

    # # print("use time : " ,time.time()-cur)

    # from thop import profile
    # flops, params = profile(model_degrad, inputs=(x,))

    # print(params)
    # print('FLOPs = ' + str(flops/1000**3) + 'G')
    # print('Params = ' + str(params/1000**2) + 'M')

    # model_degrad = model_degrad.cuda(args.gpu)

    # print(model_degrad)






if __name__ == '__main__':
    main()
