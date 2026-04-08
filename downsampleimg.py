import cv2
import os
import numpy as np

def block_average_downsample_and_upsample(image, block_size):
    """
    按区块取平均值进行下采样，并缩放回原始尺度
    :param image: 输入图像
    :param block_size: 区块大小（如 64 表示 64x64 的区块）
    :return: 下采样并缩放回原始尺度的图像
    """
    # 获取原始图像的尺寸
    height, width = image.shape[:2]
    # 计算下采样后的尺寸
    new_height = height // block_size
    new_width = width // block_size
    # 初始化下采样后的图像
    downsampled_image = np.zeros((new_height, new_width, 3), dtype=np.uint8)

    # 遍历每个区块并取平均值
    for i in range(new_height):
        for j in range(new_width):
            # 获取当前区块
            block = image[i * block_size:(i + 1) * block_size, j * block_size:(j + 1) * block_size]
            # 计算区块的平均值
            downsampled_image[i, j] = np.mean(block, axis=(0, 1))

    # 将下采样后的图像缩放回原始尺寸
    upsampled_image = cv2.resize(downsampled_image, (width, height), interpolation=cv2.INTER_NEAREST)
    return upsampled_image

def process_images(input_dir, output_dir, block_size):
    """
    处理目录下的所有图片
    :param input_dir: 输入目录路径
    :param output_dir: 输出目录路径
    :param block_size: 区块大小
    """
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 遍历输入目录下的所有文件
    for filename in os.listdir(input_dir):
        # 检查文件是否为图片（支持常见格式）
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            # 读取图片
            input_path = os.path.join(input_dir, filename)
            image = cv2.imread(input_path)

            # 检查图片是否读取成功
            if image is None:
                print(f"Warning: Unable to read image {filename}. Skipping...")
                continue

            # 对图片按区块取平均值进行下采样
            downsampled_image = block_average_downsample_and_upsample(image, block_size)

            # 保存下采样后的图片
            output_path = os.path.join(output_dir, f'down16_{filename}')
            cv2.imwrite(output_path, downsampled_image)
            print(f"Processed and saved: {output_path}")


if __name__ == "__main__":
    # 设置输入目录和输出目录
    input_directory = "/data/zhengqingfeng/SBU_/BDQ/SBU/s04s02/s04s02/01/002"  # 替换为你的输入目录路径
    output_directory = "visual69"  # 替换为你的输出目录路径

    # 设置下采样比例（64 倍下采样）
    scale_factor = 16

    # 处理图片
    process_images(input_directory, output_directory, scale_factor)