import torch
import torch.nn as nn
import time

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, filter_size):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, filter_size, stride=1, padding=filter_size//2)
        self.conv2 = nn.Conv2d(out_channels, out_channels, filter_size, stride=1, padding=filter_size//2)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.instance_norm(self.conv1(x)))
        out = self.instance_norm(self.conv2(out))
        out += residual
        return out

class DegradationModule(nn.Module):
    def __init__(self, is_video):
        super(DegradationModule, self).__init__()
        self.is_video = is_video
        self.conv1 = nn.Conv2d(3, 32, 9, stride=1, padding=4)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.resid1 = ResidualBlock(128, 128, 3)
        self.resid2 = ResidualBlock(128, 128, 3)
        self.resid3 = ResidualBlock(128, 128, 3)
        self.resid4 = ResidualBlock(128, 128, 3)
        self.resid5 = ResidualBlock(128, 128, 3)
        self.conv_t1 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1)
        self.conv_t2 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        self.conv_t3 = nn.Conv2d(32, 3, 9, stride=1, padding=4)
        self.tanh = nn.Tanh()

    def forward(self, x):
        if self.is_video:
            batch_size, depth, nchannel,height, width,  = x.size()
            x = x.view(batch_size * depth, nchannel,height, width )
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.resid1(x)
        x = self.resid2(x)
        x = self.resid3(x)
        x = self.resid4(x)
        x = self.resid5(x)
        x = self.conv_t1(x)
        x = self.conv_t2(x)
        x = self.conv_t3(x)
        preds = self.tanh(x) * 0.5 + 0.5
        if self.is_video:
            return preds.view(batch_size, depth, nchannel,height, width )
        else:
            return preds
        

def main():
    model_degrad= DegradationModule(is_video=True)
    # model_degrad.eval()

    encodec={32:0.3245165109634399,
             64:0.5523311138153076,
             128:1.0454609632492065}
    decodec={32:0.05876564979553223,
            64:0.0826636791229248,
            128:0.13485138416290282}
    
    for frame in [32,64,128]:
        for batch in [1,4,8]:
    # for frame in [128]:
    #     for batch in [1]:    
            cur= time.time()
            x = torch.rand(batch,frame,3, 1280, 720)
            outputs = model_degrad(x)   #
            ans = (time.time()-cur)
            tot = ans + batch *encodec[frame] + batch *decodec[frame]
            print('%.3f(%.1f\%%)'%(tot,ans/tot*100),end="&")
        print()

    # cur= time.time()
    # x = torch.rand(10,32, 3,224, 224)
    # outputs = model_degrad(x)   #

    # print("use time : " ,time.time()-cur)

# 2.300515389442444,9.083128356933594,17.58176784515381,
# 4.934628534317017,16.701334667205813,35.86073532104493,
# 9.672803592681886,34.98779516220093,76.1732638835907,
    x = torch.rand(1,32, 3, 224, 224)
    from thop import profile
    flops, params = profile(model_degrad, inputs=(x,))

    print(params)
    print('FLOPs = ' + str(flops/1000**3) + 'G')
    print('Params = ' + str(params/1000**2) + 'M')

# Wu 方法推理 128 帧的 720 * 480 帧时的时间消耗：
# 58.612(98.0\%) or 55.914

# Wu 方法推理 128 帧的 1280 * 720 帧时的时间消耗：
# 直接塞不下，用了 *128的结果， 169.978(99.3\%)&



if __name__  == '__main__':
    main()


