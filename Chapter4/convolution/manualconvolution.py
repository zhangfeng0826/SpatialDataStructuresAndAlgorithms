import numpy as np


def manual_convolution1d_numpy():
    """
    手动实现1D卷积运算
    """
    # 定义输入信号
    signal = np.array([1, 2, 3, 4, 5])

    # 定义卷积核（滤波器）
    kernel = np.array([0.5, 1, 0.5])

    # 使用 numpy.convolve 执行卷积操作
    convolution_result = np.convolve(signal, kernel, mode='valid')

    print("卷积结果:", convolution_result)

def manul_convolution1d():
    # 定义输入信号
    signal = np.array([1, 2, 3, 4, 5])

    # 定义卷积核（滤波器）
    kernel = np.array([0.5, 1, 0.5])

    # 初始化卷积结果数组
    convolution_result = np.zeros(len(signal) - len(kernel) + 1)

    # 执行卷积操作
    for i in range(len(convolution_result)):
        convolution_result[i] = np.sum(signal[i:i + len(kernel)] * kernel)

    print("卷积结果:", convolution_result)

def manul_convolution2d():
    # 创建一个示例的二维图片数据（4x4 像素）
    image = np.array([[1, 2, 3, 4],
                      [5, 6, 7, 8],
                      [9, 10, 11, 12],
                      [13, 14, 15, 16]], dtype=np.float32)

    # 定义一个卷积核（滤波器）
    kernel = np.array([[1, 0],
                       [0, -1]], dtype=np.float32)

    # 获取输入图像和卷积核的尺寸
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    # 计算卷积后的输出图像的尺寸
    output_height = image_height - kernel_height + 1
    output_width = image_width - kernel_width + 1

    # 初始化输出图像
    output_image = np.zeros((output_height, output_width), dtype=np.float32)

    # 执行卷积操作
    for i in range(output_height):
        for j in range(output_width):
            output_image[i, j] = np.sum(image[i:i + kernel_height, j:j + kernel_width] * kernel)

    # 打印卷积结果
    print(output_image)


def conv2d_numpy_padding(input_data, kernel, stride=1, padding=0):
    # 获取输入数据的尺寸
    input_height, input_width = input_data.shape
    # 获取卷积核的尺寸
    kernel_height, kernel_width = kernel.shape
    # 计算输出图像的尺寸
    output_height = (input_height - kernel_height + 2 * padding) // stride + 1
    output_width = (input_width - kernel_width + 2 * padding) // stride + 1

    # 初始化输出图像
    output_data = np.zeros((output_height, output_width))

    # 填充输入数据（根据填充数量添加额外的行和列）
    if padding > 0:
        input_data = np.pad(input_data, ((padding, padding), (padding, padding)), mode='constant')

    # 执行卷积操作
    for i in range(0, input_height - kernel_height + 1, stride):
        for j in range(0, input_width - kernel_width + 1, stride):
            output_data[i // stride, j // stride] = np.sum(input_data[i:i + kernel_height, j:j + kernel_width] * kernel)

    return output_data


def conv2d_numpy(input_data, kernel, stride=1, padding=0):
    # 获取输入数据的尺寸和通道数
    input_height, input_width, input_channels = input_data.shape
    # 获取卷积核的尺寸和通道数
    kernel_height, kernel_width, kernel_channels = kernel.shape
    # 计算输出图像的尺寸
    output_height = (input_height - kernel_height + 2 * padding) // stride + 1
    output_width = (input_width - kernel_width + 2 * padding) // stride + 1

    # 初始化输出图像
    output_data = np.zeros((output_height, output_width))

    # 填充输入数据（根据填充数量添加额外的行和列）
    if padding > 0:
        input_data = np.pad(input_data, ((padding, padding), (padding, padding), (0, 0)), mode='constant')

    # 执行多通道卷积操作
    for i in range(0, input_height - kernel_height + 1, stride):
        for j in range(0, input_width - kernel_width + 1, stride):
            for k in range(kernel_channels):
                output_data[i // stride, j // stride] += np.sum(
                    input_data[i:i + kernel_height, j:j + kernel_width, k] * kernel[:, :, k])

    return output_data


# 多通道卷积示例
# # 创建一个示例的多通道二维图片数据（4x4 像素，3个通道）
# image = np.random.rand(4, 4, 3).astype(np.float32)
#
# # 定义一个多通道的卷积核（滤波器）
# kernel = np.random.rand(2, 2, 3).astype(np.float32)
#
# # 执行多通道卷积操作
# result = conv2d_numpy(image, kernel, stride=1, padding=0)
#
# # 打印卷积结果
# print(result)


# 自定义的卷积操作示例
# # 创建一个示例的二维图片数据（4x4 像素）
# image = np.array([[1, 2, 3, 4],
#                   [5, 6, 7, 8],
#                   [9, 10, 11, 12],
#                   [13, 14, 15, 16]], dtype=np.float32)
#
# # 定义一个卷积核（滤波器）
# kernel = np.array([[1, 0],
#                    [0, -1]], dtype=np.float32)
#
# # 执行自定义的卷积操作
# result = conv2d_numpy_padding(image, kernel, stride=1, padding=0)
#
# # 打印卷积结果
# print(result)