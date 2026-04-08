import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from degradNet import FreqRemovalModule

def calPara():
    from degradNet import Anonymizer_constructor,BDQ_constructor
# from .unet_model import Anonymizer_constructor
    mymodel = Anonymizer_constructor()
    total_params = sum(p.numel() for p in mymodel.parameters())
    # for p in mymodel.parameters():
    #     print(f"{p=}")
    print(total_params)

    myBDQ = BDQ_constructor()

    # for p in myBDQ.parameters():
    #     print(f"{p=}")
    total_params = sum(p.numel() for p in myBDQ.parameters())

    print(total_params)
    print("----------------------------------")

def calFlops():
    # 定义输入
    x = torch.rand(1, 96, 224, 224)  # 32 帧 3 通道输入
    # 统计 FLOPs 和参数量
    from thop import profile
    from degradNet import Anonymizer_constructor,BDQ_constructor

    mymodel = Anonymizer_constructor()
    myBDQ = BDQ_constructor()

    flops, params = profile(mymodel, inputs=(x,))
    print(f"my FLOPs: {flops}")
    print(f"my Params: {params}")

    flops, params = profile(myBDQ, inputs=(x,))
    print(f"BDQ FLOPs: {flops}")
    print(f"BDQ Params: {params}")

    print("----------------------------------")
    from ptflops import get_model_complexity_info
    macs, params = get_model_complexity_info(mymodel, (96, 224, 224), as_strings=True, print_per_layer_stat=True)
    macs_m = float(macs.replace("GMac", "")) * 1000  # 将 GMac 转换为 MMac
    print(f"my  FLOPs: {macs_m:.2f} MMac")
    print(f"my  Params: {params}")

    # 计算 myBDQ 的复杂度
    macs, params = get_model_complexity_info(myBDQ, (96, 224, 224), as_strings=True, print_per_layer_stat=True)
    macs_m = float(macs.replace("GMac", "")) * 1000  # 将 GMac 转换为 MMac
    print(f"BDQ FLOPs: {macs_m:.2f} MMac")
    print(f"BDQ Params: {params}")

#  似乎都无法估计出 频域模块的 FLOPs  单独估算   32 帧的
#  差分后的 93 帧，  (正负变换DFT) 可能有常数，取 3？
# 
# 93 * (   2   * 3*  224 *  224  * math.log2(224*224)  + 224 *  224 )  = 441,850,262.0751852

# 读取图片并转换为 224x224 的 Tensor
def load_image(image_path):
    # 打开图片
    image = Image.open(image_path).convert('RGB')
    
    # 定义转换操作：调整大小为 224x224，并转换为 Tensor
    transform = transforms.Compose([
        transforms.Resize((100, 100)),
        transforms.ToTensor(),
    ])
    
    # 应用转换操作
    image_tensor = transform(image).unsqueeze(0)  # 添加 batch 维度
    return image_tensor

# 保存 Tensor 为图片
def save_image(tensor, output_path):
    # 将 Tensor 转换为 PIL 图像
    to_pil = transforms.ToPILImage()
    image = to_pil(tensor.squeeze(0))  # 移除 batch 维度
    image.save(output_path)

# 主函数
def main():
    calPara()

    calFlops()

    # 图片路径
    # image_path = 'compute.jpg'
    # output_path = 'output_image0.2.jpg'
    
    # # 加载图片并转换为 Tensor
    # image_tensor = load_image(image_path)
    # print(image_tensor.shape)
    # print(f'{image_tensor=}')

    # # 初始化 FreqRemovalModule
    # freq_removal_module = FreqRemovalModule(image_size=100, cutoff_freq=0.2)
    
    # # 将 Tensor 输入到模块中进行处理
    # # output_tensor = image_tensor.unsqueeze(2)
    # output_tensor = freq_removal_module(image_tensor.unsqueeze(2))  # 添加时间维度
    # print(f'{output_tensor=}')
    # # 保存处理后的输出
    # save_image(output_tensor.squeeze(2), output_path)  # 移除时间维度并保存

if __name__ == '__main__':
    main()