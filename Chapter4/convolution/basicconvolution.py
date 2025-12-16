import numpy as np


def manual_convolution2d(image, kernel, padding=0):
    """
    手动实现2D卷积运算

    参数:
    image: 输入图像矩阵 (2D numpy array)
    kernel: 卷积核 (2D numpy array)
    padding: 填充大小

    返回:
    output: 卷积结果
    """
    # 添加填充
    if padding > 0:
        image_padded = np.pad(image, padding, mode='constant')
    else:
        image_padded = image

    # 获取输入和卷积核的尺寸
    img_h, img_w = image_padded.shape
    kernel_h, kernel_w = kernel.shape

    # 计算输出尺寸
    output_h = img_h - kernel_h + 1
    output_w = img_w - kernel_w + 1

    # 初始化输出矩阵
    output = np.zeros((output_h, output_w))

    # 执行卷积运算
    for i in range(output_h):
        for j in range(output_w):
            # 提取当前窗口
            window = image_padded[i:i + kernel_h, j:j + kernel_w]
            # 计算乘积和
            output[i, j] = np.sum(window * kernel)

    return output


# 创建测试图像
image = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
], dtype=np.float32)

# 定义不同的卷积核
# 均值滤波核
mean_kernel = np.ones((3, 3)) / 9

# 锐化滤波核
sharpen_kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])

# 边缘检测核 (Sobel X方向)
sobel_x_kernel = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

# 执行卷积运算
print("原始图像:")
print(image)

print("\n均值滤波结果:")
mean_result = manual_convolution2d(image, mean_kernel)
print(mean_result)

print("\n锐化滤波结果:")
sharpen_result = manual_convolution2d(image, sharpen_kernel)
print(sharpen_result)

print("\n边缘检测(Sobel X)结果:")
sobel_result = manual_convolution2d(image, sobel_x_kernel)
print(sobel_result)