import numpy as np
import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt
from shapely.geometry import LineString

"""
地形剖面线分析算法
"""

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
    # DEM文件路径
    dem_file = "dem.tif"

    # 定义起点和终点 (使用DEM文件的坐标系统)
    start = (123456.78, 987654.32)  # 替换为实际坐标
    end = (124567.89, 986543.21)  # 替换为实际坐标

    # 提取剖面
    distances, elevations, profile_line = extract_profile(dem_file, start, end)

    # 绘制剖面图
    plot_profile(distances, elevations)