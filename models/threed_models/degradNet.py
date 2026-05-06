import torch
import torch.nn as nn
import torch.nn.functional as F
import math
#from .quantization import *
import numpy as np

import numbers
from matplotlib import cm
from PIL import Image, ImageOps
import imageio
import matplotlib.pyplot as plt
from matplotlib.colors import NoNorm
from torchvision import transforms

######################################################################################

class GaussianSmoothing(nn.Module):
    def __init__(self, channels, kernel_size, sigma, dim=3):
        super(GaussianSmoothing, self).__init__()
        if isinstance(kernel_size, numbers.Number):
            kernel_size = [1,kernel_size,kernel_size]
        if isinstance(sigma, numbers.Number):
            sigma = [1,sigma,sigma]
        kernel = 1
        meshgrids = torch.meshgrid(
            [
                torch.arange(size, dtype=torch.float32)
                for size in kernel_size
            ]
        )
        for size, std, mgrid in zip(kernel_size, sigma, meshgrids):
            mean = (size - 1) / 2
            kernel *= 1 / (std * math.sqrt(2 * math.pi)) * \
                      torch.exp(-((mgrid - mean) / std) ** 2 / 2)

        # from pdb import set_trace
        # set_trace()
        # print(torch.arange(0, dtype=torch.float32))
        # print(torch.arange(1, dtype=torch.float32))
        # print(torch.arange(2, dtype=torch.float32))
        # print(meshgrids)
        kernel = kernel / torch.sum(kernel)
        kernel = kernel.view(1, 1, *kernel.size())
        kernel = kernel.repeat(channels, *[1] * (kernel.dim() - 1)) # torch.Size([3, 1, 1, 5, 5])

        self.groups = channels
        self.k_size = kernel_size[-1]

        self.conv = nn.Conv3d(3, 3, groups= self.groups, kernel_size= kernel_size, bias=False, padding=(0,(self.k_size-1)//2,(self.k_size-1)//2))
        self.conv.weight = torch.nn.Parameter(torch.FloatTensor(kernel))
        self.conv.weight.requires_grad = False


    def forward(self, input):
        # from pdb import set_trace
        # set_trace()
        input = self.conv(input)
        self.conv.weight.data = torch.clamp(self.conv.weight.data, min=0)
        return input


class FreqRemovalModule(nn.Module):
    def __init__(self, image_size=224, cutoff_freq=1):
        """
        :param image_size: 输入图像尺寸
        :param cutoff_freq: 截止频率比例 (0.0~1.0)
        """
        super(FreqRemovalModule, self).__init__()
        
        # 生成高斯低通滤波器模板
        center = (image_size - 1)/2  # 中心坐标
        x = torch.linspace(-center, center, image_size)
        y = torch.linspace(-center, center, image_size)
        xx, yy = torch.meshgrid(x, y, indexing='xy')
        distance = torch.sqrt(xx**2 + yy**2)
        # print(f'{distance=}')

        # 计算高斯参数
        sigma = cutoff_freq * image_size * 0.5  # 控制截止范围
        # print(f'{sigma=}')
        gaussian_filter = torch.exp(-(distance**2)/(2 * sigma**2))
        # print(f'{gaussian_filter.sum()=}')
        # gaussian_filter = gaussian_filter / gaussian_filter.sum() # 绝对不能归一化
        self.filter = nn.Parameter(gaussian_filter) # 归一化并包装为可学习参数（整个高斯核）
        # print(f'{self.filter=}')

    def forward(self, x):
        B, C, T, H, W = x.shape  # B: batch size, C: channels (3), T: frames (15), H: height, W: width
        x_recon = torch.zeros_like(x)  # 用于存储重建后的结果

        # 逐帧处理
        for b in range(B):  # 遍历 batch
            for c in range(C):  # 遍历通道
                for t in range(T):  # 遍历帧
                    # 获取当前帧
                    frame = x[b, c, t, :, :]  # (H, W)
                    # 将当前帧转换到频域
                    frame_freq = torch.fft.fft2(frame)  # (H, W)
                    frame_freq = torch.fft.fftshift(frame_freq)  # 将低频分量移到中心

                    # 应用可学习的频域滤波器
                    frame_freq = frame_freq * self.filter  # self.filter 的形状是 ( H, W)

                    # 将频域信号转换回像素域
                    frame_freq = torch.fft.ifftshift(frame_freq)  # 将低频分量移回角落
                    frame_recon = torch.fft.ifft2(frame_freq)  # (H, W)
                    frame_recon = torch.real(frame_recon)  # 取实部

                    # 将重建后的帧存回结果张量
                    x_recon[b, c, t, :, :] = frame_recon

        return x_recon


class FreqRemovalModule2(nn.Module):
    def __init__(self, image_size=224, init_cutoff_freq=1.0):
        """
        :param image_size: 输入图像尺寸
        :param cutoff_freq: 截止频率比例 (0.0~1.0)
        """
        super(FreqRemovalModule2, self).__init__()
        
        # 将 cutoff_freq 设置为可学习参数
        self.cutoff_freq = nn.Parameter(torch.tensor(init_cutoff_freq, dtype=torch.float32))
        # 生成网格
        self.image_size = image_size
        center = (image_size - 1) / 2  # 中心坐标
        x = torch.linspace(-center, center, image_size)
        y = torch.linspace(-center, center, image_size)
        self.xx, self.yy = torch.meshgrid(x, y, indexing='xy')
        self.distance = torch.sqrt(self.xx**2 + self.yy**2)


    def forward(self, x):
        B, C, T, H, W = x.shape  # B: batch size, C: channels (3), T: frames (15), H: height, W: width
        x_recon = torch.zeros_like(x)  # 用于存储重建后的结果

        device = x.device
        distance = self.distance.to(device)

        sigma = self.cutoff_freq * self.image_size * 0.5  # 控制截止范围
        gaussian_filter = torch.exp(-(distance**2) / (2 * sigma**2))

        # 逐帧处理
        for b in range(B):  # 遍历 batch
            for c in range(C):  # 遍历通道
                for t in range(T):  # 遍历帧
                    # 获取当前帧
                    frame = x[b, c, t, :, :]  # (H, W)
                    # 将当前帧转换到频域
                    frame_freq = torch.fft.fft2(frame)  # (H, W)
                    frame_freq = torch.fft.fftshift(frame_freq)  # 将低频分量移到中心

                    # 应用可学习的频域滤波器
                    frame_freq = frame_freq * gaussian_filter  # self.filter 的形状是 ( H, W)

                    # 将频域信号转换回像素域
                    frame_freq = torch.fft.ifftshift(frame_freq)  # 将低频分量移回角落
                    frame_recon = torch.fft.ifft2(frame_freq)  # (H, W)
                    frame_recon = torch.real(frame_recon)  # 取实部

                    # 将重建后的帧存回结果张量
                    x_recon[b, c, t, :, :] = frame_recon

        return x_recon

class FreqRemovalModulePerChannel(nn.Module):
    def __init__(self, num_channels=3, image_size=224, init_cutoff_freq=1.0):
        """
        :param num_channels: 输入张量的通道数 C（例如 RGB 为 3）
        :param image_size: 输入图像尺寸（假设 H == W）
        :param init_cutoff_freq: 截止频率比例的初始值（所有通道相同，之后可独立学习）
        """
        super(FreqRemovalModulePerChannel, self).__init__()
        self.num_channels = num_channels
        self.image_size = image_size
        
        # 可学习参数：每个通道一个截止频率 (标量向量)
        # 形状为 (num_channels,)
        self.cutoff_freq = nn.Parameter(torch.full((num_channels,), init_cutoff_freq, dtype=torch.float32))
        
        # 预计算频域距离网格（与图像尺寸有关，固定）
        center = (image_size - 1) / 2
        x = torch.linspace(-center, center, image_size)
        y = torch.linspace(-center, center, image_size)
        xx, yy = torch.meshgrid(x, y, indexing='xy')
        distance = torch.sqrt(xx**2 + yy**2)  # (H, W)
        # 注册为 buffer，使其随模型自动移动设备且不参与梯度更新
        self.register_buffer('distance', distance)

    def forward(self, x):
        """
        x: 输入张量，形状 (B, C, T, H, W)
        B: batch size, C: 通道数（必须等于 self.num_channels）
        T: 时间帧数, H: 高度, W: 宽度（H=W=self.image_size）
        返回: 低通滤波后的张量，形状同 x
        """
        B, C, T, H, W = x.shape
        assert C == self.num_channels, f"输入通道数 {C} 与预设 {self.num_channels} 不匹配"
        assert H == W == self.image_size, f"图像尺寸 {H}x{W} 与预设 {self.image_size}x{self.image_size} 不匹配"
        
        # 计算每个通道的高斯低通滤波器 (形状: C, H, W)
        # sigma_c = cutoff_freq_c * image_size * 0.5
        sigma = self.cutoff_freq * self.image_size * 0.5  # (C,)
        # 将 sigma 形状调整为 (C, 1, 1) 以便广播
        sigma = sigma.view(C, 1, 1)
        # 距离网格 (H, W) 需要扩展到 (1, H, W)
        distance = self.distance.unsqueeze(0)  # (1, H, W)
        # 高斯滤波器: exp(-d^2 / (2 * sigma^2))
        # 最终形状 (C, H, W)
        gaussian_filter = torch.exp(-(distance ** 2) / (2 * sigma ** 2))
        
        # 为了方便批量 FFT，将视频维度合并为 (B*T, C, H, W)
        # 先交换维度: (B, C, T, H, W) -> (B, T, C, H, W) -> (B*T, C, H, W)
        x_reshaped = x.permute(0, 2, 1, 3, 4).contiguous()  # (B, T, C, H, W)
        x_flat = x_reshaped.view(B * T, C, H, W)  # (B*T, C, H, W)
        
        # 转换到频域 (2D FFT)
        freq = torch.fft.fft2(x_flat)                 # (B*T, C, H, W) 复数
        freq_shift = torch.fft.fftshift(freq, dim=(-2, -1))  # 低频移到中心
        
        # 应用通道独立的滤波器
        # gaussian_filter 形状 (C, H, W) -> 添加 batch 维度 (1, C, H, W)
        # 广播乘法: (B*T, C, H, W) * (1, C, H, W) -> (B*T, C, H, W)
        freq_filtered = freq_shift * gaussian_filter.unsqueeze(0)
        
        # 逆变换回空间域
        freq_ishift = torch.fft.ifftshift(freq_filtered, dim=(-2, -1))
        x_filtered_flat = torch.fft.ifft2(freq_ishift).real  # (B*T, C, H, W)
        
        # 恢复原始形状 (B, C, T, H, W)
        x_filtered = x_filtered_flat.view(B, T, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
        
        return x_filtered


class Anonymizer(nn.Module):
    def __init__(self,  kernel_size=11, sig_scale=5, num_filters=4, kernel_path=None, learn_noise=True, mxp=False,
                 quantize_bits=4, quantize=True, avg=False, mode='bilinear', init_cutoff_freq=0.4):
        super(Anonymizer, self).__init__()
        self.gauss = GaussianSmoothing(3,5,3)
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.bits = quantize_bits
        self.mode = mode
        self.sig_scale = sig_scale
        self.bias = nn.Parameter(torch.from_numpy(np.linspace(0, 2 ** self.bits - 1, 2 ** self.bits, dtype='float32')[:-1] + 0.5))
        # bias: 生成一个等间距的 0-15  ->  0-14 , 初值:  0.5 ... 14.5
        self.levels = np.linspace(0, 2 ** self.bits - 1, 2 ** self.bits, dtype='float32')[:-1]
        # level: [ 0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14.]
        # self.freqDomain = FreqRemovalModule(224, init_cutoff_freq)
        # self.freqDomain = FreqRemovalModule2(224, init_cutoff_freq)
        self.freqDomain = FreqRemovalModulePerChannel(3, 224, init_cutoff_freq)


    def forward(self, x):
        B, C_T, H, W = x.shape

        num_image = C_T // 3 
        x = x.reshape(B, num_image, 3, H, W)
        # toPIL = transforms.ToPILImage() #这个函数可以将张量转为PIL图片，由小数转为0-255之间的像素值
        # for i in range(16):
        #     image = x[:,i,:,:,:]
        #     image = torch.squeeze(image)
        #     pic = toPIL(image)
        #     pic.save(f'visual/model_{i}.png')

        x = torch.transpose(x,1,2)  # (B,3,16,H,W)
        
        x = self.gauss(x)         # blur

        x = self.freqDomain(x)  

        x_roll = torch.roll(x, 1, dims= 2) # difference
        x = x - x_roll
        x = x[:,:,1:,:,:] # (B,3,15,H,W)

        qmin = 0.         # quantify
        qmax = 2. ** self.bits - 1.
        # print(qmax)

        min_value = x.min()
        max_value = x.max()
        scale_value = (max_value - min_value) / (qmax - qmin)
        scale_value = max(scale_value, 1e-4)
        x = ((x - min_value) / ((max_value - min_value) + 1e-4)) * (qmax - qmin)  # 放缩[0, 1]，之后 映射到 [0,15]
        y = torch.zeros(x.shape, device=x.device)
        self.bias.data = self.bias.data.clamp(0, (2 ** self.bits - 1))    # 限制范围在 0 到 15之间
        self.bias.data = self.bias.data.sort(0).values                    # 对值进行排序  
        for i in range(self.levels.shape[0]):
            y = y + torch.sigmoid( self.sig_scale * ( (x) - self.bias[i]) )

        y = y.mul(scale_value).add(min_value)
        # z = self.freqDomain(x)
        return y, self.bias



class BDQ(nn.Module):
    def __init__(self,  kernel_size=11, sig_scale=5, num_filters=4, kernel_path=None, learn_noise=True, mxp=False,
                 quantize_bits=4, quantize=True, avg=False, mode='bilinear'):
        super(BDQ, self).__init__()
        self.gauss = GaussianSmoothing(3,5,3)
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.bits = quantize_bits
        self.mode = mode
        self.sig_scale = sig_scale
        self.bias = nn.Parameter(torch.from_numpy(np.linspace(0, 2 ** self.bits - 1, 2 ** self.bits, dtype='float32')[:-1] + 0.5))
        # bias: 生成一个等间距的 0-15  ->  0-14 , 初值:  0.5 ... 14.5
        self.levels = np.linspace(0, 2 ** self.bits - 1, 2 ** self.bits, dtype='float32')[:-1]
        # level: [ 0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14.]

    def forward(self, x):
        B, C_T, H, W = x.shape

        num_image = C_T // 3 
        x = x.reshape(B, num_image, 3, H, W)
        # toPIL = transforms.ToPILImage() #这个函数可以将张量转为PIL图片，由小数转为0-255之间的像素值
        # for i in range(16):
        #     image = x[:,i,:,:,:]
        #     image = torch.squeeze(image)
        #     pic = toPIL(image)
        #     pic.save(f'visual/model_{i}.png')

        x = torch.transpose(x,1,2)  # (B,3,16,H,W)
        x = self.gauss(x)         # blur

        x_roll = torch.roll(x, 1, dims= 2) # difference
        x = x - x_roll
        x = x[:,:,1:,:,:] # (B,3,15,H,W)

        qmin = 0.         # quantify
        qmax = 2. ** self.bits - 1.
        # print(qmax)

        min_value = x.min()
        max_value = x.max()
        scale_value = (max_value - min_value) / (qmax - qmin)
        scale_value = max(scale_value, 1e-4)
        x = ((x - min_value) / ((max_value - min_value) + 1e-4)) * (qmax - qmin)  # 放缩[0, 1]，之后 映射到 [0,15]
        y = torch.zeros(x.shape, device=x.device)
        self.bias.data = self.bias.data.clamp(0, (2 ** self.bits - 1))    # 限制范围在 0 到 15之间
        self.bias.data = self.bias.data.sort(0).values                    # 对值进行排序  
        for i in range(self.levels.shape[0]):
            y = y + torch.sigmoid( self.sig_scale * ( (x) - self.bias[i]) )

        y = y.mul(scale_value).add(min_value)
        return y, self.bias
    

def Anonymizer_constructor(init_cutoff_freq=0.4):
    """Constructs an Anonymizer model with the given initial cutoff frequency."""
    model = Anonymizer(init_cutoff_freq=init_cutoff_freq)
    return model


def BDQ_constructor():
    """Constructs a BDQ model.
    """
    model = BDQ()
    return model


# def Downsample_constructor():
#     model = BDQ()
#     return model
