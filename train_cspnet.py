#!/usr/bin/env python3
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
import torch.multiprocessing as mp

from opts import arg_parser
import train


def main():
    parser = arg_parser()
    args = parser.parse_args()
    args.backbone_net = 'cspnet'

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    ngpus_per_node = torch.cuda.device_count()
    train.set_seed()

    if args.multiprocessing_distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(train.main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        train.main_worker(args.gpu, ngpus_per_node, args)


if __name__ == '__main__':
    main()
