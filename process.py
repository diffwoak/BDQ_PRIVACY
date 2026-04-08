import os
import cv2
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from models import build_model
from opts import arg_parser
from utils.dataset_config import get_dataset_config


global args
parser = arg_parser()
args = parser.parse_args()
num_classes, train_list_name, val_list_name, test_list_name, filename_seperator, image_tmpl, filter_video, label_file = get_dataset_config(
    args.dataset)
args.num_classes = num_classes


model, arch_name = build_model(args)
model_degrad = model[0]

anonymizer_path = 'results/Feature_1e_3_BFDQ2_alpha6_cutoff_0.4_pretrain/model_degrad_0.ckpt'
state_dict = torch.load(anonymizer_path)
model_degrad.load_state_dict(state_dict['state_dict'])
print(torch.load(anonymizer_path)['state_dict'])
  # 加载你的模型
model_degrad.eval()  # 设置为推理模式

# 定义预处理和后处理函数
def preprocess_image(image_path):
    """将图片加载并预处理为模型输入格式"""
    image = Image.open(image_path).convert("RGB")  # 加载图片并转换为RGB格式
    norm_value=255

    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # 调整图片大小
        transforms.ToTensor(),  # 转换为Tensor
        # transforms.Normalize(
        #     mean=[110.63666788 / norm_value, 103.16065604 / norm_value, 96.29023126 / norm_value],std=[38.7568578 / norm_value, 37.88248729 / norm_value, 40.02898126 / norm_value]
        #     # mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            
        #     )  # 归一化    
    ])
    image = transform(image)  # 转换为Tensor
    return image

def postprocess_image(output_tensor):
    """将模型输出转换为图片格式"""
    # 从 (1, 3, 1, 224, 224) 转换为 (1, 3, 224, 224)        
    toPIL = transforms.ToPILImage() #这个函数可以将张量转为PIL图片，由小数转为0-255之间的像素值
    output_tensor = torch.squeeze(output_tensor)
    # 反归一化并转换为0-255范围
    pic = toPIL(output_tensor)
    return pic

def process_video_directory(video_dir, output_dir):
    """处理单个视频目录中的所有图片"""
    os.makedirs(output_dir, exist_ok=True)  # 创建输出目录
    image_files = sorted([f for f in os.listdir(video_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])  # 获取所有图片文件
    num_frames = len(image_files)

    frames = []
    for j in range(num_frames):
        image_path = os.path.join(video_dir, image_files[j])
        frame = preprocess_image(image_path)
        frames.append(frame)

    # 将帧按通道堆叠
    input_tensor = torch.cat(frames, dim=0)  # 形状为 (C_T, H, W)
    input_tensor = input_tensor.unsqueeze(0)  # 增加 batch 维度，形状为 (1, C_T, H, W)
    # print(input_tensor.shape)

    # from pdb import set_trace
    # set_trace()

    # 使用模型推理
    with torch.no_grad():
        output_tensor,_ = model_degrad(input_tensor)
    # print(output_tensor.shape) torch.Size([1, 3, 44, 224, 224])
    # 后处理并保存结果

    for j in range(num_frames-1):
        output_image = postprocess_image(output_tensor[:, : , j , :, :])  # 提取每帧的输出
        output_path = os.path.join(output_dir, image_files[j])
        output_image.save(output_path)

def process_root_directory(root_dir, output_root_dir):
    """遍历根目录下的所有视频目录并处理"""
    video_dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]  # 获取所有视频目录

    for video_dir in video_dirs:
        video_path = os.path.join(root_dir, video_dir)
        output_dir = os.path.join(output_root_dir, video_dir)
        process_video_directory(video_path, output_dir)

if __name__ == "__main__":
    # 设置输入和输出根目录
    input_root_dir = "/data/zhengqingfeng/SBU_/feature_map_dir/mvd_filter"  # 替换为你的输入根目录
    output_root_dir = "/data/zhengqingfeng/SBU_/outdata"  # 替换为你的输出根目录

    # 处理所有视频目录
    process_root_directory(input_root_dir, output_root_dir)