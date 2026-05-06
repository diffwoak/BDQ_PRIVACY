import torch
import torch.nn as nn
import torch.nn.functional as F

from .degradNet import Anonymizer_constructor
from .budgetNet import I3Db

class ChannelShuffle3d(nn.Module):
    """
    通道重组模块，用于打破 CSP 分支产生的通道物理隔离
    """
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        batchsize, num_channels, t, h, w = x.data.size()
        channels_per_group = num_channels // self.groups
        # reshape -> transpose -> reshape
        x = x.view(batchsize, self.groups, channels_per_group, t, h, w)
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(batchsize, -1, t, h, w)
        return x


class Bottleneck2Plus1D(nn.Module):
    """
    支持可选 Dropout 的 (2+1)D 瓶颈层
    """
    def __init__(self, in_ch, mid_ch, out_ch, use_dropout=False):
        super().__init__()
        # 空间卷积 (1,3,3)
        self.spatial = nn.Conv3d(in_ch, mid_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.bn1 = nn.BatchNorm3d(mid_ch)
        
        # 针对深层稀疏特征的可选 Dropout
        self.dropout = nn.Dropout3d(0.5) if use_dropout else nn.Identity()
        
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
        out = self.dropout(out)
        out = F.leaky_relu(self.bn2(self.temporal(out)), negative_slope=0.1)
        out = self.bn3(self.project(out))
        return F.leaky_relu(out + identity, negative_slope=0.1)


class AdvancedCSPResLayer(nn.Module):
    """
    带有动态 Split 比例和 Channel Shuffle 的高级 CSP 层 (用于浅层)
    """
    def __init__(self, in_ch, out_ch, num_blocks, ratio=0.75):
        super().__init__()
        self.split_ch = int(in_ch * ratio)
        self.direct_ch = in_ch - self.split_ch
        
        # 路径1：直通路径处理较少通道
        self.split_conv = nn.Conv3d(self.direct_ch, self.direct_ch, 1, bias=False)
        
        # 路径2：Bottleneck 处理主要通道
        self.blocks = nn.Sequential(*[
            Bottleneck2Plus1D(self.split_ch, self.split_ch // 2, self.split_ch) 
            for _ in range(num_blocks)
        ])
        
        # 最终合并、打乱与下采样
        self.merge_conv = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm3d(out_ch)
        self.shuffle = ChannelShuffle3d(groups=2)
        self.downsample = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        
    def forward(self, x):
        # 动态比例通道拆分
        x1, x2 = torch.split(x, [self.direct_ch, self.split_ch], dim=1)
        x1 = self.split_conv(x1)
        x2 = self.blocks(x2)
        
        # 拼接 -> 融合 -> Shuffle -> 下采样
        out = torch.cat([x1, x2], dim=1)
        out = F.leaky_relu(self.bn(self.merge_conv(out)), negative_slope=0.1)
        out = self.shuffle(out)
        return self.downsample(out)


class StandardResLayer(nn.Module):
    """
    标准 (2+1)D 残差层，不进行特征切割，保证深层时空感受野 (用于深层)
    """
    def __init__(self, in_ch, out_ch, num_blocks, use_dropout=True):
        super().__init__()
        # 先进行通道扩维
        self.expand_conv = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn_expand = nn.BatchNorm3d(out_ch)
        
        # 全量通道进入计算
        self.blocks = nn.Sequential(*[
            Bottleneck2Plus1D(out_ch, out_ch // 2, out_ch, use_dropout=use_dropout) 
            for _ in range(num_blocks)
        ])
        
        self.downsample = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        
    def forward(self, x):
        out = F.leaky_relu(self.bn_expand(self.expand_conv(x)), negative_slope=0.1)
        out = self.blocks(out)
        return self.downsample(out)


class GlobalTemporalAttention(nn.Module):
    def __init__(self, channels, T=16, reduction=4):
        super().__init__()
        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        
        self.temporal_mlp = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv1d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, t, h, w = x.size()
        y = self.spatial_pool(x).view(b, c, t) 
        weights = self.temporal_mlp(y) 
        weights = weights.view(b, c, t, 1, 1)
        return x * weights


class CDAFBackbone(nn.Module):
    def __init__(self, Nc=32, layers=[1, 2, 4, 2], num_classes=8):
        super().__init__()
        # Step 1: Stem (保持通道独立解耦)
        self.stem = nn.Sequential(
            nn.Conv3d(3, 3, kernel_size=1, groups=3, bias=False), 
            nn.BatchNorm3d(3),
            nn.LeakyReLU(0.1),
            nn.Conv3d(3, Nc, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(Nc),
            nn.LeakyReLU(0.1)
        )

        # Step 2: Encoder (前轻后重设计)
        # 浅层用 CSP: ratio=0.5 和 0.75，带 Shuffle 提升计算效率
        self.res1 = AdvancedCSPResLayer(Nc, 2*Nc, num_blocks=layers[0], ratio=0.5)    # -> 64
        self.res2 = AdvancedCSPResLayer(2*Nc, 4*Nc, num_blocks=layers[1], ratio=0.75) # -> 128
        
        # 深层用 Standard: 全量通道卷积 + Dropout，强化复杂动作建模
        self.res3 = StandardResLayer(4*Nc, 8*Nc, num_blocks=layers[2], use_dropout=True)  # -> 256
        self.res4 = StandardResLayer(8*Nc, 16*Nc, num_blocks=layers[3], use_dropout=True) # -> 512

        # Step 3: Global Temporal Attention
        self.temporal_att = GlobalTemporalAttention(16*Nc)

        # Step 4: Decoder (保持 U-Net 风格与 Skip Connections 尺寸对齐)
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

        # Step 5: Kaiming 初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Conv1d)):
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

        # 应用时间注意力过滤核心时刻
        s4 = self.temporal_att(s4)

        # Decoder with Skip Connections
        up_s4 = self.up4(s4)
        d4 = self.smooth4(torch.cat([up_s4, s3], dim=1))
        
        up_s3 = self.up3(d4)
        d3 = self.smooth3(torch.cat([up_s3, s2], dim=1))

        out = self.transition(d3)
        out = self.avgpool(out).flatten(1)
        return self.fc(out)


def cspnet(num_classes, dropout, without_t_stride, pooling_method, **kwargs):
    cutoff = kwargs.get('cutoff', 0.4)
    model_degrad = Anonymizer_constructor(init_cutoff_freq=cutoff)
    # layers 默认已在 CDAFBackbone 中设为 [2, 4, 8, 4]
    model_target = CDAFBackbone(num_classes=num_classes)
    model_budget = I3Db()
    model_target1 = CDAFBackbone(num_classes=num_classes)
    model_budget1 = I3Db()
    return [model_degrad, model_target, model_budget, model_target1, model_budget1]