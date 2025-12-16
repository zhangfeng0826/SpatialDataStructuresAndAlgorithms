import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d


def image_convolution_demo():
    """实际图像卷积处理演示"""

    # 创建模拟的栅格数据（例如DEM高程数据）
    dem_data = np.array([
        [100, 102, 105, 108, 110],
        [101, 103, 106, 109, 112],
        [99, 104, 107, 111, 115],
        [98, 102, 108, 113, 118],
        [97, 101, 106, 112, 120]
    ], dtype=np.float32)

    print("模拟DEM高程数据:")
    print(dem_data)

    # 地形分析常用的卷积核

    # 1. 坡度计算用的Sobel算子
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])  # X方向梯度
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])  # Y方向梯度

    # 计算梯度
    gradient_x = convolve2d(dem_data, sobel_x, mode='same', boundary='symm')
    gradient_y = convolve2d(dem_data, sobel_y, mode='same', boundary='symm')

    # 计算坡度（弧度）
    slope_rad = np.arctan(np.sqrt(gradient_x ** 2 + gradient_y ** 2))
    slope_deg = np.degrees(slope_rad)

    print("\nX方向梯度:")
    print(gradient_x.round(2))
    print("\nY方向梯度:")
    print(gradient_y.round(2))
    print("\n坡度(度):")
    print(slope_deg.round(2))

    # 2. 均值平滑（去噪）
    smooth_kernel = np.ones((3, 3)) / 9
    smoothed_dem = convolve2d(dem_data, smooth_kernel, mode='same', boundary='symm')

    print("\n平滑后的DEM:")
    print(smoothed_dem.round(2))

    # 3. 边缘增强（突出地形特征）
    edge_enhance = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    enhanced_dem = convolve2d(dem_data, edge_enhance, mode='same', boundary='symm')

    print("\n边缘增强后的DEM:")
    print(enhanced_dem.round(2))


image_convolution_demo()