import torch
import torch.nn as nn
import time
import torch.nn.functional as F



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
        self.pool=nn.AdaptiveAvgPool2d((56,56))

    def forward(self, x):
        x=self.pool(x)
        x = F.interpolate(x, scale_factor=4, mode='nearest')
        return x
        

def main():
    model_degrad= DegradationModule(is_video=True)
    model_degrad.eval()

    encodec={32:0.3245165109634399,
             64:0.5523311138153076,
             128:1.0454609632492065}
    decodec={32:0.05876564979553223,
            64:0.0826636791229248,
            128:0.13485138416290282}


    # for frame in [128]:
    #     for batch in [1]:    
    for frame in [32,64,128]:
        for batch in [1,4,8]:
            cur= time.time()
            x = torch.rand(batch*frame, 3, 1280, 720)
            outputs = model_degrad(x)   #
            ans = time.time()-cur
            tot = ans + batch *encodec[frame] + batch *decodec[frame]
            print('%.3f(%.1f\%%)'%(tot,ans/tot*100),end="&")
        print()
    # print(outputs.shape)

#方法推理 128 帧的 720 * 480帧时的时间消耗：
# 2.249(47.5\%)&  2.268(48.0\%)&

# 方法推理 128 帧的 1280 * 720 帧时的时间消耗：
# 4.374 ,4.106(71.3\%)&


# 0.42709300518035886,0.7177007675170899,1.3420080661773681,
# 4.242862701416016,7.135329484939575,13.484371900558472,
# 42.221489906311035,71.42199301719666,135.74542903900144,


# 0.43374202251434324,1.6963507175445556,3.3872354507446287,5.0813786506652825,6.842944478988647,
# 0.7396681785583497,2.8948719024658205,5.7524456024169925,8.581853485107423,11.562104034423829,
# 1.3943075656890869,5.407300996780395,10.814431047439575,16.113355302810668,21.704817962646484,
    # from thop import profile
    # flops, params = profile(model_degrad, inputs=(x,))

    # print(params)
    # print('FLOPs = ' + str(flops/1000**3) + 'G')
    # print('Params = ' + str(params/1000**2) + 'M')


if __name__  == '__main__':
    main()


