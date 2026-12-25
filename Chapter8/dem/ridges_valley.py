import os
import sys

import rasterio
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

try:
    from whitebox import WhiteboxTools
    _WHITEBOX_AVAILABLE = True
except ImportError:  # 未安装 whitebox 时不伪造依赖，主程序给出中文提示后正常退出
    WhiteboxTools = None
    _WHITEBOX_AVAILABLE = False


"""
谷脊线分析算法
"""

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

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
    wtb.work_dir = SCRIPT_DIR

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


if __name__ == "__main__":
    # 本脚本的山谷线提取依赖 whitebox（WhiteboxTools）工具包，未安装时给出提示并正常退出
    if not _WHITEBOX_AVAILABLE:
        print("提示：本脚本基于 whitebox（WhiteboxTools）做水文分析以提取山谷线，当前环境未安装。")
        print("      可执行 pip install whitebox 安装后重试；")
        print("      文件中的 calculate_curvature、view_ridges_valleyes 不依赖 whitebox，可直接调用。")
        print("      脚本运行所需的 dem.tif 需放在脚本同目录：" + SCRIPT_DIR)
        sys.exit(0)

    # 使用脚本同目录下的 dem.tif 演示
    wtb_extract_streams()