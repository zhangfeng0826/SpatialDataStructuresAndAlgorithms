import rasterio
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from whitebox import WhiteboxTools


"""
谷脊线分析算法
"""

def calculate_curvature(dem_path, sigma=1):
    """基于曲率（高斯平滑后）计算山谷山脊线"""
    with rasterio.open(dem_path) as src:
        dem = src.read(1)

    # 高斯平滑去噪
    dem_smoothed = gaussian_filter(dem, sigma=sigma)

    # 计算梯度（一阶导数）
    gy, gx = np.gradient(dem_smoothed)

    # 计算二阶导数
    gyy, gyx = np.gradient(gy)
    gxy, gxx = np.gradient(gx)

    # 曲率计算（平面曲率）
    curvature = (gxx * gy ** 2 - 2 * gxy * gx * gy + gyy * gx ** 2) / (gx ** 2 + gy ** 2 + 1e-6) ** 1.5

    # 提取山脊（曲率正极大值）和山谷（曲率负极小值）
    ridges = (curvature > 0.1)  # 可以对阈值根据实际情况进行调整，计算结果curvature受DEM分辨率（栅格大小）影响。
    # 1米分辨率DEM的曲率绝对值通常小于10m^−1。10米分辨率DEM的曲率绝对值可能更小（如[−0.1,0.1]）。
    valleys = (curvature < -0.1)
    return ridges, valleys


def wtb_extract_streams():
    """
    基于WhiteboxTools水文分析计算山谷线
    :return:
    """
    wtb = WhiteboxTools()
    wtb.work_dir = "./"

    # 计算汇流累积量
    wtb.d8_flow_accumulation("dem.tif", "flow_accum.tif")
    wtb.extract_streams("flow_accum.tif", "streams.tif", threshold=1000)  # 山谷线


def view_ridges_valleyes(dem, ridges, valleys):
    """
    谷脊线可视化
    :param dem:
    :param ridges:
    :param valleys:
    :return:
    """
    plt.figure(figsize=(15, 5))
    plt.subplot(131)
    plt.imshow(dem, cmap='terrain')
    plt.title('DEM')

    plt.subplot(132)
    plt.imshow(ridges, cmap='Reds', alpha=0.5)
    plt.title('山脊线')

    plt.subplot(133)
    plt.imshow(valleys, cmap='Blues', alpha=0.5)
    plt.title('山谷线')
    plt.show()