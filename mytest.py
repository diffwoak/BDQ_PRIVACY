import os
import time

import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
from tqdm import tqdm

from models import build_model
from utils.utils import build_dataflow, AverageMeter, accuracy
from utils.video_transforms import *
from utils.video_dataset import VideoDataSet
from utils.dataset_config import get_dataset_config
from opts import arg_parser
from torchvision import transforms
 


def eval_a_batch(data, model, num_clips=1, num_crops=1, threed_data=False):
    with torch.no_grad():
        batch_size = data.shape[0]
        if threed_data:
            tmp = torch.chunk(data, num_clips * num_crops, dim=2)
            data = torch.cat(tmp, dim=0)
        else:
            data = data.view((batch_size * num_crops * num_clips, -1) + data.size()[2:])
        result = model(data)

        if threed_data:
            tmp = torch.chunk(result, num_clips * num_crops, dim=0)
            result = None
            for i in range(len(tmp)):
                result = result + tmp[i] if result is not None else tmp[i]
            result /= (num_clips * num_crops)
        else:
            result = result.reshape(batch_size, num_crops * num_clips, -1).mean(dim=1)
    return result


def visual_a_batch(data, model, visual_id):
    # data : torch.Size([1, 48, 480, 640])
    output_dir = f'visual/visual_{visual_id}'
    # output_dir = 'visualMVDBDQ'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with torch.no_grad():
        B, C_T, H, W= data.shape
        num_images= C_T//3
        result, bias = model(data)   

        # result.shape : torch.Size([1, 3, 15, 480, 640])
        toPIL = transforms.ToPILImage() #这个函数可以将张量转为PIL图片，由小数转为0-255之间的像素值
        for i in range(num_images):
            image = data[:, i*3:(i+1)*3, :, :]  # 提取单张图像
            image = torch.squeeze(image)  # 去除多余的维度
            pic = toPIL(image)  # 将张量转换为PIL图像
            pic = pic.resize((640, 480), Image.LANCZOS)  # 调整分辨率为640x480
            pic.save(f'{output_dir}/feature_{i}.png')  # 保存图像

        # 遍历匿名化后的图像并保存
        for i in range(result.size(2)):
            image = result[:, :, i, :, :]  # 提取单张图像
            image = torch.squeeze(image)  # 去除多余的维度
            pic = toPIL(image)  # 将张量转换为PIL图像
            pic = pic.resize((640, 480), Image.LANCZOS)  # 调整分辨率为640x480
            pic.save(f'{output_dir}/myanonync3c_2_{i}.png')  # 保存图像

def main():
    global args
    parser = arg_parser()
    args = parser.parse_args()
    cudnn.benchmark = True

    num_classes, train_list_name, val_list_name, test_list_name, filename_seperator, image_tmpl, filter_video, label_file = get_dataset_config(args.dataset)
    data_list_name = val_list_name

    args.num_classes = num_classes
    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.modality == 'rgb':
        args.input_channels = 3
    elif args.modality == 'flow':
        args.input_channels = 2 * 5

    # args.backbone_net = 'i3dBDQ'
    args.backbone_net = 'i3d'

    model, arch_name = build_model(args, test_mode=True)
    print(model[0])

    model_degrad = model[0]

    # 加载权重
    # anonymizer_path = 'results/Feature_1e_3_BDQ_alpha2_pretrain/model_degrad_0.ckpt'   #  BDQ 用于压缩域信息的 
    # anonymizer_path = 'results/Feature_1e_3_BDQ_alpha6_pretrain/model_degrad_0.ckpt'
    anonymizer_path = 'results/Feature_1e_3_BFDQ2_alpha6_cutoff_0.4_pretrain/model_degrad_0.ckpt'   #  我们用于压缩域信息的 
    # anonymizer_path = 'results/Feature_1e_3_BFDQ2_alpha6_cutoff_0.2_____pretrain/model_degrad_0.ckpt'
    # anonymizer_path = 'results/Feature_1e_3_BFDQ2_alpha2_cutoff_0.2_pretrain/model_degrad_0.ckpt'
    # anonymizer_path = 'results/Origin_1e_3_BDQ_alpha8__pretrain/model_degrad_0.ckpt'                #  BDQ 用于原来的

    state_dict = torch.load(anonymizer_path)
    model_degrad.load_state_dict(state_dict['state_dict'])
    print(torch.load(anonymizer_path)['state_dict'])


    model_degrad = model_degrad.cuda(args.gpu)
    
    norm_value= 255
    mean = mean=[110.63666788 / norm_value, 103.16065604 / norm_value, 96.29023126 / norm_value]
    std=[38.7568578 / norm_value, 37.88248729 / norm_value, 40.02898126 / norm_value]

    '''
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

    # model.to(torch.device('cuda:0'))
    # model = torch.nn.DataParallel(model).cuda()
    model_degrad.eval()

    # augmentor
    if args.disable_scaleup:
        scale_size = args.input_size
    else:
        scale_size = int(args.input_size / 0.875 + 0.5)

    augments = []
    if args.num_crops == 1:
        augments += [
            # transforms.Resize((224, 224)),
            GroupScale(scale_size),
            GroupCenterCrop(args.input_size)
        ]
    else:
        flip = True if args.num_crops == 10 else False
        augments += [
            GroupOverSample(args.input_size, scale_size, num_crops=args.num_crops, flip=flip),
        ]
    augments += [
        Stack(threed_data=args.threed_data),
        ToTorchFormatTensor(num_clips_crops=args.num_clips * args.num_crops),
        # GroupNormalize(mean=mean, std=std, threed_data=args.threed_data)
    ]
    augmentor = transforms.Compose(augments)
    print(augmentor)

    # Data loading code
    data_list = os.path.join(args.datadir, data_list_name)
    # sample_offsets = list(range(-args.num_clips // 2 + 1, args.num_clips // 2 + 1))

    print("Image is scaled to {} and crop {}".format(scale_size, args.input_size))
    print("Number of crops: {}".format(args.num_crops))
    print("Number of clips: {}".format(args.num_clips))

    val_dataset = VideoDataSet(args.datadir, data_list, args.groups, args.frames_per_group,
                                 num_clips=args.num_clips, modality=args.modality,
                                 image_tmpl=image_tmpl, dense_sampling=args.dense_sampling,
                                #  fixed_offset=not args.random_sampling,
                                 transform=augmentor, is_train=False, test_mode=False,
                                 seperator=filename_seperator, filter_video=filter_video)

    data_loader = build_dataflow(val_dataset, is_train=False, batch_size=args.batch_size,
                                 workers=args.workers)

    # outputs = np.zeros((len(data_loader) * args.batch_size, num_classes))
    # switch to evaluate mode
    tmp = [17,19]
    for visual_id in tmp:
        with torch.no_grad():
            data_list = list(data_loader)
            # 直接通过下标访问
            video, _, _ = data_list[visual_id]  # index 是你想访问的下标
            video = video.cuda(args.gpu, non_blocking=True)
            visual_a_batch(video, model_degrad, visual_id)


if __name__ == '__main__':
    main()
