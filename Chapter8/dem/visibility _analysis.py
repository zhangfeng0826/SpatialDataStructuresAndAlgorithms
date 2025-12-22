import numpy as np
import rasterio
from shapely.geometry import Point, LineString
import matplotlib.pyplot as plt

"""
通视分析算法，包括视线分析和视域分析
"""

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

        # 提取高程
        elevations = np.array([x[0] for x in src.sample(
            [(p.x, p.y) for p in sampled_points], resampling=rasterio.enums.Resampling.bilinear)])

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
            [(p.x, p.y) for p in sampled_points],
            resampling=rasterio.enums.Resampling.cubic)])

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
                    [(p.x, p.y) for p in sampled_points],
                    resampling=rasterio.enums.Resampling.bilinear)])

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
               extent=rasterio.plot.plotting_extent({
                   'transform': result['transform'],
                   'width': result['viewshed'].shape[1],
                   'height': result['viewshed'].shape[0]}))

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
    dem_file = "dem.tif"
    observer_point = (123456, 987654)  # 替换为实际坐标
    target_point = (124567, 986543)  # 替换为实际坐标

    result = los_analysis(dem_file, observer_point, target_point,
                          observer_height=2.0, target_height=5.0)
    print(f"是否可见: {result['visible']}")
    plot_los_result(result)

    # 通信基站规划示例
    # 评估基站覆盖范围
    dem_file = "terrain.tif"
    base_station = (123456, 987654)  # 基站坐标
    result = viewshed_analysis(dem_file, base_station,
                               observer_height=30,  # 基站高度30米
                               max_dist=20000)  # 最大覆盖20km
    plot_viewshed(result)

    # 军事观察哨部署示例
    # 评估观察哨视野
    observer_pos = (125678, 985432)
    targets = [(125700, 985400), (125600, 985500), (125800, 985300)]

    for target in targets:
        analysis = advanced_los_analysis("military_terrain.tif",
                                         observer_pos, target,
                                         observer_height=15,  # 哨塔高度
                                         target_height=2)  # 目标高度
        print(f"目标{target}: {'可见' if analysis['visible'] else '不可见'}")
        plot_los_result(analysis)