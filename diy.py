import torch

def test():
    image_size=10
    cutoff_freq=0.2

    center = (image_size-1)/2 # 中心坐标
    x = torch.linspace(-center, center, image_size)
    y = torch.linspace(-center, center, image_size)
    xx, yy = torch.meshgrid(x, y, indexing='xy')
    distance = torch.sqrt(xx**2 + yy**2)

    # 计算高斯参数
    print(f'{distance=} {distance.shape}')
    # print(f'{xx=}')
    # print(f'{yy=}')

    sigma = cutoff_freq * image_size * 0.5 # 控制截止范围
    print(f'{sigma=}')

    gaussian_filter = torch.exp(-(distance**2)/(2 * sigma**2))
    print(gaussian_filter.sum())

    print(f'{gaussian_filter=} {gaussian_filter.shape=}')

test()

# x = torch.randn(3,2,2)
# print(f'{x=} {x.shape=}')

# y = torch.fft.fft2(x)

# # print(f'{y=} {y.shape=}')

# z= torch.fft.ifft2(y)
# z = torch.abs(z)

# print(f'{z=} {z.shape=}')
