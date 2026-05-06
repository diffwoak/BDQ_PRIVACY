import torch
import torch.nn as nn
import torch.nn.functional as F

from .degradNet import Anonymizer_constructor
from .budgetNet import I3Db

class Bottleneck2Plus1D(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        # 空间卷积 (1,3,3)
        self.spatial = nn.Conv3d(in_ch, mid_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.bn1 = nn.BatchNorm3d(mid_ch)
        # 时间卷积 (3,1,1)
        self.temporal = nn.Conv3d(mid_ch, mid_ch, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False)
        self.bn2 = nn.BatchNorm3d(mid_ch)
        # 投影与残差
        self.project = nn.Conv3d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_ch)
        self.shortcut = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = F.leaky_relu(self.bn1(self.spatial(x)), negative_slope=0.1)
        out = F.leaky_relu(self.bn2(self.temporal(out)), negative_slope=0.1)
        out = self.bn3(self.project(out))
        return F.leaky_relu(out + identity, negative_slope=0.1)

class CSPResLayer(nn.Module):
    def __init__(self, ch, num_blocks):
        super().__init__()
        self.half_ch = ch // 2
        # 路径1：1x1 Conv 处理一半通道
        self.split_conv = nn.Conv3d(self.half_ch, self.half_ch, 1, bias=False)
        # 路径2：Bottleneck 处理另一半通道
        self.blocks = nn.Sequential(*[
            Bottleneck2Plus1D(self.half_ch, self.half_ch // 2, self.half_ch) 
            for _ in range(num_blocks)
        ])
        # 最终合并与下采样
        self.merge_conv = nn.Conv3d(ch, ch * 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm3d(ch * 2)
        self.downsample = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        
    def forward(self, x):
        # 通道拆分
        x1, x2 = torch.split(x, self.half_ch, dim=1)
        x1 = self.split_conv(x1)
        x2 = self.blocks(x2)
        # 拼接与转换
        out = torch.cat([x1, x2], dim=1)
        out = F.leaky_relu(self.bn(self.merge_conv(out)), negative_slope=0.1)
        return self.downsample(out)

import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalTemporalAttention(nn.Module):
    def __init__(self, channels, T=16, reduction=4):
        super().__init__()
        # 1. 空间池化降维 (B, C, T, H, W) -> (B, C, T)
        # 2. 通道池化降维 (B, C, T) -> (B, 1, T) 得到时间轴的强弱分布
        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        
        self.temporal_mlp = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv1d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C, T, H, W]
        # 压缩空间维度
        b, c, t, h, w = x.size()
        y = self.spatial_pool(x).view(b, c, t) # [B, C, T]
        
        # 学习时间/通道联合权重
        # 这里 y 包含了全序列信息，Conv1d 虽然 kernel=1，
        # 但如果改为 kernel=3 就能学习局部时间相关性
        weights = self.temporal_mlp(y) # [B, C, T]
        
        weights = weights.view(b, c, t, 1, 1)
        return x * weights


class CDAFBackbone(nn.Module):
    def __init__(self, Nc=32, layers=[2,4,8,4], num_classes=8):
        super().__init__()
        # Step 1: Stem
        self.stem = nn.Sequential(
            nn.Conv3d(3, 3, kernel_size=1, groups=3, bias=False), # 通道解耦
            nn.BatchNorm3d(3),
            nn.LeakyReLU(0.1),
            nn.Conv3d(3, Nc, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(Nc),
            nn.LeakyReLU(0.1)
        )

        # Step 4: Encoder (CSPResLayers)
        self.res1 = CSPResLayer(Nc, num_blocks=layers[0])   # -> 2*Nc (64)
        self.res2 = CSPResLayer(2*Nc, num_blocks=layers[1]) # -> 4*Nc (128)
        self.res3 = CSPResLayer(4*Nc, num_blocks=layers[2]) # -> 8*Nc (256)
        self.res4 = CSPResLayer(8*Nc, num_blocks=layers[3]) # -> 16*Nc (512)

        # 在高层特征添加时间注意力
        self.temporal_att = GlobalTemporalAttention(16*Nc)

        # Step 4: Decoder (U-Net style with Skips)
        self.up4 = nn.ConvTranspose3d(16*Nc, 8*Nc, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
        self.smooth4 = nn.Sequential(
            nn.Conv3d(16*Nc, 8*Nc, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(8*Nc),
            nn.LeakyReLU(0.1)
        )
        
        self.up3 = nn.ConvTranspose3d(8*Nc, 4*Nc, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
        self.smooth3 = nn.Sequential(
            nn.Conv3d(8*Nc, 4*Nc, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(4*Nc),
            nn.LeakyReLU(0.1)
        )

        self.transition = nn.Conv3d(4*Nc, Nc, kernel_size=1)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(Nc, num_classes)

        # Step 5: Initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Encoder
        s0 = self.stem(x)
        s1 = self.res1(s0)
        s2 = self.res2(s1)
        s3 = self.res3(s2)
        s4 = self.res4(s3)

        # 应用时间注意力
        s4 = self.temporal_att(s4)

        # Decoder with Skip Connections
        up_s4 = self.up4(s4)
        # 拼接 res3 的输出以融合多尺度特征
        d4 = self.smooth4(torch.cat([up_s4, s3], dim=1))
        
        up_s3 = self.up3(d4)
        # 拼接 res2 的输出
        d3 = self.smooth3(torch.cat([up_s3, s2], dim=1))

        out = self.transition(d3)
        out = self.avgpool(out).flatten(1)
        return self.fc(out)


def cspnet(num_classes, dropout, without_t_stride, pooling_method, **kwargs):
    cutoff = kwargs.get('cutoff', 0.4)
    model_degrad = Anonymizer_constructor(init_cutoff_freq=cutoff)
    model_target = CDAFBackbone(num_classes=num_classes)
    model_budget = I3Db()
    model_target1 = CDAFBackbone(num_classes=num_classes)
    model_budget1 = I3Db()
    return [model_degrad, model_target, model_budget, model_target1, model_budget1]