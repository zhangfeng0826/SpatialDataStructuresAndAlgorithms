import numpy as np
from scipy.signal import convolve2d
import cv2

from SpatialAlgorithms.Chapter4.convolution.basicconvolution import manual_convolution2d


def demonstrate_scipy_convolution():
    """演示使用SciPy进行卷积运算"""

    # 创建更复杂的测试图像
    test_image = np.random.rand(8, 8) * 10
    print("测试图像:")
    print(test_image.round(2))

    # 定义高斯模糊核
    gaussian_kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ]) / 16

    # 使用SciPy的convolve2d
    print("\n使用SciPy卷积 - 高斯模糊:")
    scipy_result = convolve2d(test_image, gaussian_kernel, mode='same', boundary='fill')
    print(scipy_result.round(2))

    # 比较手动实现和SciPy实现
    manual_result = manual_convolution2d(test_image, gaussian_kernel, padding=1)
    print("\n手动实现结果:")
    print(manual_result.round(2))

    # 验证结果一致性
    print(f"\n结果差异最大绝对值: {np.max(np.abs(scipy_result - manual_result)):.6f}")


# 运行演示
demonstrate_scipy_convolution()