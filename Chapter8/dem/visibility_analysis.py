import os

import numpy as np
import rasterio
import rasterio.plot  # rasterio.plot 是子模块，不显式导入时 rasterio.plot.* 会报 AttributeError
from shapely.geometry import Point, LineString
import matplotlib.pyplot as plt

"""
通视分析算法，包括视线分析和视域分析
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

def los_analysis(dem_path, observer, target, observer_height=1.75, target_height=0):
    """
    基本通视分析算法

    参数:
    - dem_path: DEM文件路径
    - observer: 观察点坐标(x,y)
    - target: 目标点坐标(x,y)
    - observer_height: 观察者高度(米)
    - target_height: 目标高度(米)

    返回:
    - is_visible: 是否可见(布尔值)
    - profile: 剖面数据字典
    """
    with rasterio.open(dem_path) as src:
        # 提取DEM信息
        dem = src.read(1)
        transform = src.transform
        resolution = transform.a  # 假设x,y分辨率相同

        # 创建剖面线
        line = LineString([observer, target])
        length = line.length

        # 计算采样点数(每像元至少一个点)
        num_points = int(length / resolution) * 2

        # 生成采样点
        sampled_points = [line.interpolate(i / (num_points - 1), normalized=True)
                          for i in range(num_points)]

        # 提取高程（rasterio 1.4+ 的 sample 已不支持 resampling 参数，按最近像元取值）
        elevations = np.array([x[0] for x in src.sample(
            [(p.x, p.y) for p in sampled_points])])

        # 计算距离和视线高度
        distances = np.array([line.project(p, normalized=False) for p in sampled_points])
        total_dist = distances[-1]

        # 计算视线高度
        obs_elev = elevations[0] + observer_height
        tar_elev = elevations[-1] + target_height

        # 简单直线视线(不考虑折射)，计算每个采样点的理论视线高度，存储在sight_lines中。
        # (tar_elev - obs_elev)计算从起点到终点的总高程变化量（可能为负值，表示下坡）。
        # 距离比例(distances / total_dist) 将每个采样点的距离转换为相对于总长度的比例（归一化到[0, 1]区间）：
        # 后面 (tar_elev - obs_elev) * (distances / total_dist)相乘是计算当前采样点理论应有的高程变化量。
        # 将起点高程obs_elev作为基准，加上高程变化量（后面计算的数值），得到理论视线高度。
        sight_lines = obs_elev + (tar_elev - obs_elev) * (distances / total_dist)

        # 检测遮挡
        diff = elevations[1:-1] - sight_lines[1:-1]  # 忽略起点和终点
        is_visible = not np.any(diff > 0)

        # 找出第一个遮挡点
        obstruction_idx = np.argmax(diff > 0) if not is_visible else None

        return {
            'visible': is_visible,
            'observer': (observer[0], observer[1], obs_elev),
            'target': (target[0], target[1], tar_elev),
            'distances': distances,
            'elevations': elevations,
            'sight_lines': sight_lines,
            'obstruction_idx': obstruction_idx,
            'resolution': resolution
        }


def plot_los_result(result):
    """ 可视化通视分析结果 """
    plt.figure(figsize=(12, 6))

    # 绘制地形剖面
    plt.plot(result['distances'], result['elevations'], 'k-', label='地形剖面')
    plt.fill_between(result['distances'], result['elevations'].min() - 10,
                     result['elevations'], color='0.8')

    # 绘制视线
    plt.plot(result['distances'], result['sight_lines'], 'b--', label='视线')

    # 标记观察点和目标点
    plt.plot(0, result['observer'][2], 'go', markersize=8, label='观察点')
    plt.plot(result['distances'][-1], result['target'][2], 'ro', markersize=8, label='目标点')

    # 标记遮挡点
    if not result['visible'] and result['obstruction_idx'] is not None:
        idx = result['obstruction_idx'] + 1  # 补偿忽略的起点
        plt.plot(result['distances'][idx], result['elevations'][idx],
                 'rx', markersize=10, label='遮挡点')

    plt.xlabel('距离 (米)')
    plt.ylabel('高程 (米)')
    plt.title(f'通视分析结果: {"可见" if result["visible"] else "不可见"}')
    plt.legend()
    plt.grid(True)
    plt.show()


def advanced_los_analysis(dem_path, observer, target,
                          observer_height=1.75, target_height=0,
                          refract_coeff=0.13, earth_radius=6371000):
    """
    考虑地球曲率和大气折射的高级通视分析
    """
    with rasterio.open(dem_path) as src:
        # 1. 读取DEM数据
        dem = src.read(1)
        transform = src.transform
        resolution = transform.a  # 假设x,y分辨率相同

        # 2. 创建剖面线
        line = LineString([observer, target])
        length = line.length

        # 3. 计算采样点数(每像元至少一个点)
        num_points = max(100, int(length / resolution) * 2)

        # 4. 生成采样点
        sampled_points = [line.interpolate(i / (num_points - 1), normalized=True)
                          for i in range(num_points)]

        # 5. 提取高程值
        elevations = np.array([x[0] for x in src.sample(
            [(p.x, p.y) for p in sampled_points])])

        # 6. 计算每个采样点的距离
        distances = np.array([line.project(p, normalized=False) for p in sampled_points])
        total_distance = distances[-1]  # 剖面线总长度

        # 7. 计算观察点和目标点的高程(包含高度)
        observer_elevation = elevations[0] + observer_height
        target_elevation = elevations[-1] + target_height

        # 8. 定义修正函数
        def curvature_correction(d):
            """ 地球曲率修正 """
            return (d ** 2) / (2 * earth_radius)

        def refraction_correction(d):
            """ 大气折射修正 """
            return refract_coeff * (d ** 2) / (2 * earth_radius)

        # 9. 计算视线高度(核心修正部分)
        # 确保所有变量都已定义:
        # - distances: 各采样点到起点的距离数组
        # - total_distance: 剖面线总长度
        # - observer_elevation: 观察点高程(含高度)
        # - target_elevation: 目标点高程(含高度)
        sight_lines = (
                observer_elevation  # 起点高程
                + (target_elevation - observer_elevation) * (distances / total_distance)  # 线性变化部分
                - curvature_correction(distances)  # 减去地球曲率影响
                + refraction_correction(distances)  # 加上大气折射修正
        )

        # 10. 检测遮挡
        terrain_heights = elevations[1:-1]  # 忽略起点和终点
        sight_heights = sight_lines[1:-1]
        height_diff = terrain_heights - sight_heights

        is_visible = not np.any(height_diff > 0)  # 是否有任何地形高于视线
        obstruction_idx = np.argmax(height_diff > 0) + 1 if not is_visible else None

        return {
            'visible': is_visible,
            'observer': (observer[0], observer[1], observer_elevation),
            'target': (target[0], target[1], target_elevation),
            'distances': distances,
            'elevations': elevations,
            'sight_lines': sight_lines,
            'obstruction_idx': obstruction_idx,
            'total_distance': total_distance,
            'method': 'advanced'
        }
#
# def plot_los_result(result):
#     """ 可视化通视分析结果 """
#     plt.figure(figsize=(12, 6))
#
#     # 绘制地形剖面
#     plt.plot(result['distances'], result['elevations'], 'k-', label='地形剖面')
#     plt.fill_between(result['distances'], result['elevations'].min() - 10,
#                      result['elevations'], color='0.8', alpha=0.5)
#
#     # 绘制视线
#     plt.plot(result['distances'], result['sight_lines'], 'b--', label='视线', linewidth=1.5)
#
#     # 标记观察点和目标点
#     plt.plot(0, result['observer'][2], 'go', markersize=8, label='观察点')
#     plt.plot(result['distances'][-1], result['target'][2], 'ro', markersize=8, label='目标点')
#
#     # 标记遮挡点
#     if not result['visible'] and result['obstruction_idx'] is not None:
#         idx = result['obstruction_idx']
#         plt.plot(result['distances'][idx], result['elevations'][idx],
#                  'rx', markersize=10, label='遮挡点')
#         plt.plot(result['distances'][idx], result['sight_lines'][idx],
#                  'bx', markersize=8)
#
#     plt.xlabel('距离 (米)')
#     plt.ylabel('高程 (米)')
#     plt.title(f'通视分析结果 ({result["method"]}方法): {"可见" if result["visible"] else "不可见"}')
#     plt.legend()
#     plt.grid(True)
#     plt.show()

def viewshed_analysis(dem_path, observer, observer_height=1.75, max_dist=5000,
                      refract_coeff=0.13, earth_radius=6371000):
    """
    通视域分析函数 - 计算从观察点可见的所有区域

    参数:
    - dem_path: DEM文件路径
    - observer: 观察点坐标(x,y)
    - observer_height: 观察者高度(米)
    - max_dist: 最大可视距离(米)
    - refract_coeff: 大气折射系数(默认0.13)
    - earth_radius: 地球半径(米，默认6371000)

    返回:
    - 包含通视域矩阵和元数据的字典
    """
    with rasterio.open(dem_path) as src:
        # 1. 读取DEM数据
        dem = src.read(1)
        transform = src.transform
        rows, cols = dem.shape

        # 2. 创建输出矩阵(1=可见, 0=不可见)
        viewshed = np.zeros((rows, cols), dtype=np.uint8)

        # 3. 获取观察点像素坐标和高程
        observer_x, observer_y = observer
        observer_col, observer_row = src.index(observer_x, observer_y)
        observer_elev = dem[observer_row, observer_col] + observer_height

        # 4. 定义修正函数
        def curvature_correction(d):
            """ 地球曲率修正 """
            return (d ** 2) / (2 * earth_radius)

        def refraction_correction(d):
            """ 大气折射修正 """
            return refract_coeff * (d ** 2) / (2 * earth_radius)

        # 5. 遍历DEM每个像元
        for row in range(rows):
            for col in range(cols):
                # 跳过观察点自身
                if row == observer_row and col == observer_col:
                    viewshed[row, col] = 1
                    continue

                # 计算当前像元的地理坐标
                x, y = transform * (col, row)

                # 计算与观察点的水平距离
                distance = np.sqrt((x - observer_x) ** 2 + (y - observer_y) ** 2)

                # 超出最大距离的不可见
                if distance > max_dist:
                    continue

                # 创建从观察点到当前像元的线段
                line = LineString([(observer_x, observer_y), (x, y)])

                # 计算采样点数(基于距离和分辨率)
                num_points = max(2, int(distance / transform.a) * 2)

                # 生成采样点
                sampled_points = [line.interpolate(i / (num_points - 1), normalized=True)
                                  for i in range(num_points)]

                # 提取高程值
                elevations = np.array([x[0] for x in src.sample(
                    [(p.x, p.y) for p in sampled_points])])

                # 计算每个采样点的距离
                distances = np.array([line.project(p, normalized=False) for p in sampled_points])

                # 计算视线高度(考虑曲率和折射)
                target_elev = elevations[-1]
                sight_lines = (
                        observer_elev
                        + (target_elev - observer_elev) * (distances / distance)
                        - curvature_correction(distances)
                        + refraction_correction(distances)
                )

                # 检查视线是否被遮挡(忽略起点和终点)
                terrain_profile = elevations[1:-1]
                sight_profile = sight_lines[1:-1]

                # 如果没有地形点高于视线，则可见
                if not np.any(terrain_profile > sight_profile):
                    viewshed[row, col] = 1

        return {
            'viewshed': viewshed,
            'transform': transform,
            'observer': (observer_x, observer_y, observer_elev),
            'observer_pixel': (observer_row, observer_col),
            'max_distance': max_dist,
            'resolution': (transform.a, transform.e)
        }

def plot_viewshed(result):
    """ 可视化通视域 """
    plt.figure(figsize=(10, 8))

    # 显示通视域
    plt.imshow(result['viewshed'], cmap='RdYlGn',
               extent=rasterio.plot.plotting_extent(result['viewshed'], result['transform']))

    # 标记观察点
    x, y = result['observer'][0], result['observer'][1]
    plt.plot(x, y, 'ko', markersize=10, markerfacecolor='blue')

    plt.colorbar(label='可见性 (1=可见)')
    plt.title(f'通视域分析 (最大距离: {result["max_distance"]}米)')
    plt.xlabel('X坐标')
    plt.ylabel('Y坐标')
    plt.show()


def r3_viewshed(dem, observer, max_dist, obs_height=1.75):
    """ R3通视域算法 - 径向扫描优化版 """
    rows, cols = dem.shape
    viewshed = np.zeros((rows, cols), dtype=np.uint8)
    obs_row, obs_col = observer

    # 标记观察点
    viewshed[obs_row, obs_col] = 1

    # 8个扇区扫描
    for sector in range(8):
        # 确定扫描方向
        dx, dy = {
            0: (1, 0), 1: (1, 1), 2: (0, 1), 3: (-1, 1),
            4: (-1, 0), 5: (-1, -1), 6: (0, -1), 7: (1, -1)
        }[sector]

        # 初始化最大坡度
        max_tan = -np.inf

        # 沿径向扫描
        for d in range(1, int(max_dist)):
            x, y = obs_col + d * dx, obs_row + d * dy

            # 检查边界
            if x < 0 or x >= cols or y < 0 or y >= rows:
                continue

            # 计算距离和高度角
            dist = np.sqrt((x - obs_col) ** 2 + (y - obs_row) ** 2)
            height = dem[y, x] - dem[obs_row, obs_col]
            tan_angle = height / dist

            # 判断可见性
            if tan_angle > max_tan:
                viewshed[y, x] = 1
                max_tan = tan_angle
            else:
                viewshed[y, x] = 0

    return viewshed


def xdraw_viewshed(dem, observer, max_dist, obs_height=1.75):
    """ XDraw通视域算法 """
    rows, cols = dem.shape
    viewshed = np.zeros((rows, cols), dtype=np.uint8)
    obs_row, obs_col = observer

    # 观察点高程
    obs_elev = dem[obs_row, obs_col] + obs_height

    # 扫描整个DEM
    for y in range(rows):
        for x in range(cols):
            # 跳过观察点
            if x == obs_col and y == obs_row:
                viewshed[y, x] = 1
                continue

            # 计算距离
            dist = np.sqrt((x - obs_col) ** 2 + (y - obs_row) ** 2)
            if dist > max_dist:
                continue

            # 使用Bresenham算法生成视线路径
            line_points = bresenham_line(obs_col, obs_row, x, y)

            # 检查遮挡
            visible = True
            max_tan = -np.inf

            for px, py in line_points[1:-1]:  # 跳过起点和终点
                # 计算当前点的高度角
                d = np.sqrt((px - obs_col) ** 2 + (py - obs_row) ** 2)
                h = dem[py, px] - obs_elev
                tan_angle = h / d if d > 0 else 0

                if tan_angle > max_tan:
                    max_tan = tan_angle
                else:
                    if dem[py, px] > obs_elev + max_tan * d:
                        visible = False
                        break

            viewshed[y, x] = 1 if visible else 0

    return viewshed


def bresenham_line(x0, y0, x1, y1):
    """ Bresenham直线算法 """
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = -1 if x0 > x1 else 1
    sy = -1 if y0 > y1 else 1

    if dx > dy:
        err = dx / 2.0
        while x != x1:
            points.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2.0
        while y != y1:
            points.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy

    points.append((x, y))
    return points

# 使用示例
if __name__ == "__main__":
    # DEM 文件路径：优先使用脚本同目录下的 dem.tif，缺失时自动合成 200×200 演示 DEM
    dem_file = os.path.join(SCRIPT_DIR, "dem.tif")
    if not os.path.exists(dem_file):
        dem_file = ensure_demo_dem(os.path.join(SCRIPT_DIR, "demo_dem.tif"))

    # 观察点与目标点改用该 DEM 的中心点与对角线两个端点（按 DEM 实际范围推算，不再硬编码虚构坐标）
    with rasterio.open(dem_file) as src:
        bounds = src.bounds
        dx, dy = src.res
    center_point = ((bounds.left + bounds.right) / 2, (bounds.top + bounds.bottom) / 2)
    diagonal_start = (bounds.left + dx / 2, bounds.bottom + dy / 2)  # 对角线西南端
    diagonal_end = (bounds.right - dx / 2, bounds.top - dy / 2)  # 对角线东北端

    result = los_analysis(dem_file, center_point, diagonal_end,
                          observer_height=2.0, target_height=5.0)
    print(f"是否可见: {result['visible']}")
    plot_los_result(result)

    # 通信基站规划示例
    # 评估基站覆盖范围
    base_station = center_point  # 基站坐标：DEM 中心点
    result = viewshed_analysis(dem_file, base_station,
                               observer_height=30,  # 基站高度30米
                               max_dist=900)  # 演示取 0.9 km 半径：纯 Python 逐条视线计算，
                               # 半径每加倍耗时约翻四倍；真实业务可调回 3000（3 km）
    plot_viewshed(result)

    # 军事观察哨部署示例
    # 评估观察哨视野：观察位取对角线西南端，目标沿对角线向内分布
    observer_pos = diagonal_start
    span_x = diagonal_end[0] - diagonal_start[0]
    span_y = diagonal_end[1] - diagonal_start[1]
    targets = [(diagonal_start[0] + span_x * t, diagonal_start[1] + span_y * t)
               for t in (0.4, 0.7, 0.9)]

    for target in targets:
        analysis = advanced_los_analysis(dem_file,
                                         observer_pos, target,
                                         observer_height=15,  # 哨塔高度
                                         target_height=2)  # 目标高度
        print(f"目标{target}: {'可见' if analysis['visible'] else '不可见'}")
        plot_los_result(analysis)
