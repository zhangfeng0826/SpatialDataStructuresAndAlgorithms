import os

import numpy as np
import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt
from shapely.geometry import LineString

"""
地形剖面线分析算法
"""

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_demo_dem(path, rows=200, cols=200):
    """
    确保演示 DEM 可用：缺少外部 DEM 时自动合成一幅并写盘

    实现思路：先判断 path 是否已存在，存在则直接复用，避免每次运行重复合成；否则用
             解析式地形生成高程矩阵——自北向南的缓坡打底，叠一条正弦摆动的主河谷
             （谷底下切、两侧抬升）与三座高斯山丘，再叠正弦微地形和固定随机种子的
             观测噪声；最后用 rasterio 以 GTiff、float32、EPSG:32650、30 m 像元写入。
    功能：让读者在没有外部 DEM 数据时也能直接运行本脚本
    :param path: 演示 DEM 的输出路径（已存在则复用）
    :param rows: 合成 DEM 的行数
    :param cols: 合成 DEM 的列数
    :return: 传入的 path
    """
    if os.path.exists(path):
        print(f"复用已有演示 DEM: {path}")
        return path

    rng = np.random.default_rng(2024)
    r = np.arange(rows, dtype=float)[:, None] * np.ones((1, cols))  # 行坐标
    c = np.ones((rows, 1)) * np.arange(cols, dtype=float)[None, :]  # 列坐标

    # 1. 整体为自北向南降低的缓坡（约 15~130 m），便于淹没分析等脚本取到有意义的水位
    z = 130.0 - 100.0 * (r / (rows - 1)) - 15.0 * (c / (cols - 1))

    # 2. 一条正弦摆动的主河谷，谷底下切、两侧抬升，谷间即分水岭
    axis = 0.45 * cols + 0.08 * cols * np.sin(2 * np.pi * r / rows)
    z -= 45.0 * np.exp(-((c - axis) ** 2) / (2 * (0.06 * cols) ** 2))

    # 3. 三座高斯山丘，形成山脊
    for ri, ci, h, s in ((40, 50, 55.0, 22.0), (110, 130, 65.0, 26.0), (160, 60, 40.0, 18.0)):
        z += h * np.exp(-(((r - ri) ** 2 + (c - ci) ** 2) / (2 * s ** 2)))

    # 4. 正弦微地形 + 固定随机种子的观测噪声
    z += 1.5 * np.sin(2 * np.pi * r / 25.0) * np.cos(2 * np.pi * c / 31.0)
    z += rng.normal(0.0, 0.4, (rows, cols))

    # 5. 写盘：原点 (500000, 4000000)，30 m 像元，EPSG:32650
    transform = rasterio.transform.from_origin(500000.0, 4000000.0, 30.0, 30.0)
    with rasterio.open(path, 'w', driver='GTiff', height=rows, width=cols, count=1,
                       dtype='float32', crs='EPSG:32650', transform=transform) as dst:
        dst.write(z.astype(np.float32), 1)

    print(f"未找到外部 DEM，已自动合成演示 DEM: {path}（{rows}×{cols}，EPSG:32650，像元 30 m）")
    return path

def extract_profile(dem_path, start_point, end_point, num_points=100):
    """
    从DEM数据中提取两点之间的地形剖面

    参数:
    - dem_path: DEM文件路径
    - start_point: 起点坐标 (x, y)
    - end_point: 终点坐标 (x, y)
    - num_points: 剖面线上的采样点数量

    返回:
    - distances: 从起点到各采样点的距离数组
    - elevations: 各采样点的高程数组
    - profile_line: 剖面线的几何对象
    """
    # 打开DEM文件
    with rasterio.open(dem_path) as src:
        # 创建剖面线
        profile_line = LineString([start_point, end_point])

        # 在剖面线上均匀采样点
        sampled_points = [profile_line.interpolate(i / (num_points - 1), normalized=True)
                          for i in range(num_points)]

        # 提取每个点的高程，rasterio 利用 DEM 文件头中的仿射变换矩阵，自动完成"地理坐标 ↔ 行列号"的双向转换，然后从栅格数组中提取对应位置的高程值。
        elevations = np.array([x[0] for x in src.sample([(p.x, p.y) for p in sampled_points])])

        # 计算每个点到起点的距离，在project方法中，起点是隐式确定的，即profile_line的第一个点
        distances = np.array([profile_line.project(p, normalized=False) for p in sampled_points])

        return distances, elevations, profile_line


def plot_profile(distances, elevations, title="地形剖面图"):
    """
    绘制地形剖面图

    参数:
    - distances: 距离数组
    - elevations: 高程数组
    - title: 图表标题
    """
    plt.figure(figsize=(10, 5))
    plt.plot(distances, elevations, 'b-', linewidth=1.5)
    plt.xlabel('距离 (米)')
    plt.ylabel('高程 (米)')
    plt.title(title)
    plt.grid(True)
    plt.show()


# 示例用法
if __name__ == "__main__":
    # DEM文件路径：优先使用脚本同目录下的 dem.tif，缺失时自动合成 200×200 演示 DEM
    dem_file = os.path.join(SCRIPT_DIR, "dem.tif")
    if not os.path.exists(dem_file):
        dem_file = ensure_demo_dem(os.path.join(SCRIPT_DIR, "demo_dem.tif"))

    # 起点和终点改用该 DEM 水平中心线的两个端点（按 DEM 实际范围推算，不再硬编码虚构坐标）
    with rasterio.open(dem_file) as src:
        bounds = src.bounds
        dx, dy = src.res
    center_y = (bounds.top + bounds.bottom) / 2
    start = (bounds.left + dx / 2, center_y)  # 中心线西端
    end = (bounds.right - dx / 2, center_y)  # 中心线东端

    # 提取剖面
    distances, elevations, profile_line = extract_profile(dem_file, start, end)

    # 绘制剖面图
    plot_profile(distances, elevations)