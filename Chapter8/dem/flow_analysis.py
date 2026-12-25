import os
import sys

import numpy as np
import rasterio
import matplotlib.pyplot as plt

try:
    from whitebox import WhiteboxTools
    _WHITEBOX_AVAILABLE = True
except ImportError:  # 未安装 whitebox 时不伪造依赖，主程序给出中文提示后正常退出
    WhiteboxTools = None
    _WHITEBOX_AVAILABLE = False

"""
流向分析算法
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

def dem_flow_analysis(dem_path, output_dir="output", exp=1.0):
    """
    使用WhiteboxTools进行DEM流向分析

    参数:
        dem_path: 输入DEM文件路径
        output_dir: 输出目录(默认为"output")
        exp: MFD算法的权重指数参数(默认为1.0)
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    wbt = WhiteboxTools()
    wbt.work_dir = os.path.dirname(os.path.abspath(dem_path))
    dem_name = os.path.basename(dem_path)

    # 1. 填洼处理
    print("正在进行填洼处理...")
    filled_dem = os.path.join(output_dir, "filled_dem.tif")
    wbt.fill_depressions(dem_name, filled_dem)

    # 2. 计算D8流向
    print("正在计算D8流向...")
    d8_flow = os.path.join(output_dir, "flow_direction_d8.tif")
    wbt.d8_pointer(filled_dem, d8_flow)

    # 3. 计算MFD流向
    print("正在计算MFD多流向...")
    mfd_flow = os.path.join(output_dir, "flow_direction_mfd.tif")
    wbt.mfd_flow_accumulation(filled_dem, mfd_flow, exponent=exp)

    # 4. 计算汇流累积量
    print("正在计算汇流累积量...")
    acc_d8 = os.path.join(output_dir, "accumulation_d8.tif")
    wbt.d8_flow_accumulation(d8_flow, acc_d8, out_type="cells")

    acc_mfd = os.path.join(output_dir, "accumulation_mfd.tif")
    wbt.mfd_flow_accumulation(filled_dem, acc_mfd, exponent=exp)

    # 5. 可视化
    print("正在生成可视化结果...")
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))

    def plot_flow_data(ax, file, title, cmap):
        data = plt.imread(file)
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')

    # 原始DEM
    plot_flow_data(axs[0, 0], dem_path, "原始DEM", "terrain")

    # 填洼后DEM
    plot_flow_data(axs[0, 1], filled_dem, "填洼后DEM", "terrain")

    # D8流向
    plot_flow_data(axs[0, 2], d8_flow, "D8流向", "jet")

    # MFD流向
    plot_flow_data(axs[1, 0], mfd_flow, "MFD流向", "jet")

    # D8汇流累积量
    plot_flow_data(axs[1, 1], acc_d8, "D8汇流累积量", "Blues")

    # MFD汇流累积量
    plot_flow_data(axs[1, 2], acc_mfd, "MFD汇流累积量", "Blues")

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "flow_analysis.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"分析结果已保存至: {output_dir}")
    plt.show()



def d8_flow_direction(dem):
    """简化的D8算法实现"""
    rows, cols = dem.shape
    flow_dir = np.zeros_like(dem, dtype=np.uint8)

    # 8邻域方向偏移量 (行, 列)
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1),
               (0, -1), (1, -1), (1, 0), (1, 1)]
    codes = [1, 2, 4, 8, 16, 32, 64, 128]

    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            max_slope = -np.inf
            best_dir = 0

            for k, (di, dj) in enumerate(offsets):
                slope = (dem[i, j] - dem[i + di, j + dj]) / \
                        (1.0 if di == 0 or dj == 0 else np.sqrt(2))

                if slope > max_slope and slope > 0:
                    max_slope = slope
                    best_dir = codes[k]

            flow_dir[i, j] = best_dir

    return flow_dir


def dinfinity_flow(dem):
    """D∞算法核心逻辑"""
    # 计算每个像元的流向角度(0-2π)和分配比例
    angles = np.zeros_like(dem)
    proportions = np.zeros_like(dem)

    for i in range(1, dem.shape[0] - 1):
        for j in range(1, dem.shape[1] - 1):
            # 计算8个三角形的最大坡度
            best_angle, prop = calculate_dinfinity(dem, i, j)

            angles[i, j] = best_angle
            proportions[i, j] = prop

    return angles, proportions


def calculate_dinfinity(dem, i, j):
    """计算D∞流向的核心逻辑"""
    # 8个三角形的邻域偏移 (di, dj)
    triangles = [
        [(-1, -1), (-1, 0)],  # 三角形A
        [(-1, 0), (-1, 1)],  # 三角形B
        [(0, -1), (-1, -1)],  # 三角形C
        [(-1, 1), (0, 1)],  # 三角形D
        [(0, -1), (1, -1)],  # 三角形E
        [(1, 1), (0, 1)],  # 三角形F
        [(1, -1), (1, 0)],  # 三角形G
        [(1, 0), (1, 1)]  # 三角形H
    ]

    max_slope = 0
    flow_angle = 0
    flow_prop = [0, 0]

    for tri in triangles:
        # 计算三角形两条边的坡度
        dz1 = dem[i, j] - dem[i + tri[0][0], j + tri[0][1]]
        dz2 = dem[i, j] - dem[i + tri[1][0], j + tri[1][1]]

        # 有效距离计算（考虑对角线）
        dist1 = 1 if (tri[0][0] == 0 or tri[0][1] == 0) else np.sqrt(2)
        dist2 = 1 if (tri[1][0] == 0 or tri[1][1] == 0) else np.sqrt(2)

        slope1 = dz1 / dist1
        slope2 = dz2 / dist2

        # 如果两条边都不是下坡，跳过这个三角形
        if slope1 <= 0 and slope2 <= 0:
            continue

        # 计算该三角形内的最陡坡度和方向
        if slope1 > 0 and slope2 <= 0:
            # 只有第一条边是下坡
            tri_max_slope = slope1
            tri_angle = np.arctan2(tri[0][0], tri[0][1])
            tri_prop = [1.0, 0.0]
        elif slope2 > 0 and slope1 <= 0:
            # 只有第二条边是下坡
            tri_max_slope = slope2
            tri_angle = np.arctan2(tri[1][0], tri[1][1])
            tri_prop = [0.0, 1.0]
        else:
            # 两条边都是下坡，需要计算合成坡度和方向
            # 计算两条边之间的夹角（通常是45度或90度）
            angle1 = np.arctan2(tri[0][0], tri[0][1])
            angle2 = np.arctan2(tri[1][0], tri[1][1])
            delta_angle = angle2 - angle1

            # 标准化角度差到[-π, π]
            while delta_angle > np.pi:
                delta_angle -= 2 * np.pi
            while delta_angle < -np.pi:
                delta_angle += 2 * np.pi

            # 计算合成坡度（向量合成）
            cos_angle = np.cos(delta_angle)
            tri_max_slope = np.sqrt(slope1 ** 2 + slope2 ** 2 + 2 * slope1 * slope2 * cos_angle)

            # 计算合成方向（相对于第一条边的角度）
            if abs(delta_angle) < 1e-10:
                # 两条边方向相同
                tri_angle = angle1
                tri_prop = [slope1 / (slope1 + slope2), slope2 / (slope1 + slope2)]
            else:
                # 计算流向在两条边之间的位置
                tan_theta = (slope2 * np.sin(delta_angle)) / (slope1 + slope2 * np.cos(delta_angle))
                theta = np.arctan(tan_theta)

                # 确保theta在合理范围内
                if theta < 0:
                    theta += np.pi

                # 最终的流向角度
                tri_angle = angle1 + theta

                # 计算流量分配比例
                prop1 = (slope1 + slope2 * np.cos(delta_angle)) / (tri_max_slope * np.cos(theta)) if abs(
                    np.cos(theta)) > 1e-10 else 0.5
                prop2 = 1.0 - prop1
                tri_prop = [max(0, min(1, prop1)), max(0, min(1, prop2))]

        # 比较所有三角形的最陡坡度
        if tri_max_slope > max_slope:
            max_slope = tri_max_slope
            flow_angle = tri_angle
            flow_prop = tri_prop

    return flow_angle, flow_prop


def calculate_dinfinity2(dem, i, j):
    """计算D∞流向的核心逻辑"""
    # 8个三角形的邻域偏移 (di, dj)
    triangles = [
        [(-1, -1), (-1, 0)],  # 三角形A
        [(-1, 0), (-1, 1)],  # 三角形B
        [(0, -1), (-1, -1)],  # 三角形C
        [(-1, 1), (0, 1)],  # 三角形D
        [(0, -1), (1, -1)],  # 三角形E
        [(1, 1), (0, 1)],  # 三角形F
        [(1, -1), (1, 0)],  # 三角形G
        [(1, 0), (1, 1)]  # 三角形H
    ]

    max_slope = 0
    flow_angle = 0
    flow_prop = [0, 0]

    for tri in triangles:
        # 计算三角形两条边的坡度
        dz1 = dem[i, j] - dem[i + tri[0][0], j + tri[0][1]]
        dz2 = dem[i, j] - dem[i + tri[1][0], j + tri[1][1]]

        # 有效距离计算（考虑对角线）
        dist1 = 1 if (tri[0][0] == 0 or tri[0][1] == 0) else np.sqrt(2)
        dist2 = 1 if (tri[1][0] == 0 or tri[1][1] == 0) else np.sqrt(2)

        slope1 = dz1 / dist1
        slope2 = dz2 / dist2

        # 记录最大坡度三角形
        if max(slope1, slope2) > max_slope:
            max_slope = max(slope1, slope2)
            if slope1 > slope2:
                flow_angle = np.arctan2(tri[0][0], tri[0][1])
                flow_prop = [1.0, 0.0]
            else:
                flow_angle = np.arctan2(tri[1][0], tri[1][1])
                flow_prop = [0.0, 1.0]

            # 如果两边均为下坡，则按比例分配
            if slope1 > 0 and slope2 > 0:
                total = slope1 + slope2
                flow_prop = [slope1 / total, slope2 / total]

    return flow_angle, flow_prop

def mfd_flow(dem, exp=1.0):
    """多流向算法实现"""
    flow_props = np.zeros((*dem.shape, 8))  # 8个方向的分配比例

    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1),
               (0, -1), (1, -1), (1, 0), (1, 1)]

    for i in range(1, dem.shape[0] - 1):
        for j in range(1, dem.shape[1] - 1):
            slopes = []
            valid_dirs = []

            # 计算有效下坡方向
            for k, (di, dj) in enumerate(offsets):
                slope = (dem[i, j] - dem[i + di, j + dj]) / \
                        (1.0 if di == 0 or dj == 0 else np.sqrt(2))
                if slope > 0:
                    slopes.append(slope)
                    valid_dirs.append(k)

            # 计算分配权重
            if valid_dirs:
                weights = np.power(slopes, exp)
                total = np.sum(weights)

                for idx, k in enumerate(valid_dirs):
                    flow_props[i, j, k] = weights[idx] / total

    return flow_props


# 流向玫瑰图绘制
def plot_flow_rose(flow_props):
    directions = np.arange(0, 360, 45)
    sums = np.sum(flow_props, axis=(0, 1))

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='polar')
    ax.bar(np.deg2rad(directions), sums, width=np.deg2rad(45))
    plt.show()



if __name__ == "__main__":
    # 使用示例：优先使用脚本同目录下的 dem.tif，缺失时自动合成 200×200 演示 DEM
    input_dem = os.path.join(SCRIPT_DIR, "dem.tif")
    if not os.path.exists(input_dem):
        input_dem = ensure_demo_dem(os.path.join(SCRIPT_DIR, "demo_dem.tif"))

    if not _WHITEBOX_AVAILABLE:
        print("提示：本脚本的流向分析基于 whitebox（WhiteboxTools）工具包，当前环境未安装。")
        print("      可执行 pip install whitebox 安装后重试；文件中的 d8_flow_direction、mfd_flow")
        print("      等纯 numpy 算法函数不依赖 whitebox，可直接调用。")
        sys.exit(0)

    dem_flow_analysis(input_dem, exp=1.5)  # exp参数控制MFD的分散程度

