import os
import sys

import numpy as np
import rasterio
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

try:
    from osgeo import gdal
    _GDAL_AVAILABLE = True
except ImportError:  # 未安装 GDAL 的 Python 绑定时不伪造依赖，主程序给出中文提示后正常退出
    gdal = None
    _GDAL_AVAILABLE = False

"""
淹没分析算法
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

    # 1. 整体为自北向南降低的缓坡（约 15~130 m），便于淹没分析取到有意义的水位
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

def dem_inundation(dem_file, water_level, output_file):
    """
    淹没分析算法
    :param dem_file:
    :param water_level:
    :param output_file:
    :return:
    """
    # 读取DEM数据
    dataset = gdal.Open(dem_file)
    band = dataset.GetRasterBand(1)
    dem = band.ReadAsArray()

    # 创建淹没掩膜
    inundation_mask = (dem < water_level).astype(np.uint8)

    # 保存结果
    driver = gdal.GetDriverByName('GTiff')
    out_dataset = driver.Create(output_file, dataset.RasterXSize,
                                dataset.RasterYSize, 1, gdal.GDT_Byte)
    out_dataset.SetGeoTransform(dataset.GetGeoTransform())
    out_dataset.SetProjection(dataset.GetProjection())
    out_band = out_dataset.GetRasterBand(1)
    out_band.WriteArray(inundation_mask)
    out_band.FlushCache()



def connectivity_inundation(dem_path, seed_points, water_level, output_path):
    """
    连通性淹没算法（种子点生长法）

    参数:
        dem_path: DEM文件路径
        seed_points: 种子点列表[(row1,col1), (row2,col2), ...]
        water_level: 淹没水位高程
        output_path: 输出淹没结果路径
    """
    # 1. 读取DEM数据
    ds = gdal.Open(dem_path)
    band = ds.GetRasterBand(1)
    dem = band.ReadAsArray()
    rows, cols = dem.shape

    # 2. 初始化淹没矩阵
    inundation = np.zeros_like(dem, dtype=np.uint8)

    # 3. 创建已访问标记矩阵
    visited = np.zeros_like(dem, dtype=bool)

    # 4. 初始化队列（使用双端队列优化性能）
    queue = deque()

    # 5. 添加有效种子点
    for (r, c) in seed_points:
        if 0 <= r < rows and 0 <= c < cols:
            if dem[r, c] <= water_level and not inundation[r, c]:
                inundation[r, c] = 1
                visited[r, c] = True
                queue.append((r, c))

    # 6. 8邻域方向偏移量
    directions = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1), (0, 1),
                  (1, -1), (1, 0), (1, 1)]

    # 7. 基于队列的淹没分析
    while queue:
        r, c = queue.popleft() # 获取当前队列中的第一个元素，popleft是用于collections中

        for dr, dc in directions:
            nr, nc = r + dr, c + dc

            # 检查边界和访问状态
            if 0 <= nr < rows and 0 <= nc < cols:
                if not visited[nr, nc] and dem[nr, nc] <= water_level:
                    inundation[nr, nc] = 1
                    visited[nr, nc] = True
                    queue.append((nr, nc))

    # 8. 保存结果
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(output_path, cols, rows, 1, gdal.GDT_Byte)
    out_ds.SetGeoTransform(ds.GetGeoTransform())
    out_ds.SetProjection(ds.GetProjection())
    out_band = out_ds.GetRasterBand(1)
    out_band.WriteArray(inundation)
    out_band.FlushCache()
    out_ds = None

    # 淹没深度计算
    # water_depth = np.where(inundation, water_level - dem, 0)
    # 分级淹没
    # for level in np.linspace(min_level, max_level, 5):
    #     connectivity_inundation(..., water_level=level, ...)
    # 可视化增强
    # plt.imshow(inundation, cmap='Blues', alpha=0.5)
    # plt.colorbar(label='Inundation Status')

    return inundation




def dynamic_inundation(dem_path, seed_points, min_level, max_level, step, output_dir):
    """
    动态淹没模拟算法

    参数:
        dem_path: DEM文件路径
        seed_points: 种子点列表[(row1,col1), ...]
        min_level: 起始水位高程
        max_level: 终止水位高程
        step: 水位上升步长
        output_dir: 输出目录
    """
    # 1. 准备数据
    ds = gdal.Open(dem_path)
    dem = ds.GetRasterBand(1).ReadAsArray()
    rows, cols = dem.shape
    os.makedirs(output_dir, exist_ok=True)

    # 2. 初始化动态结果存储
    levels = np.arange(min_level, max_level + step, step)
    inundation_series = []

    # 3. 动态淹没模拟
    for i, current_level in enumerate(levels):
        print(f"模拟水位: {current_level:.2f}m ({i + 1}/{len(levels)})")

        # 3.1 初始化当前水位淹没图
        inundation = np.zeros_like(dem, dtype=np.uint8)
        visited = np.zeros_like(dem, dtype=bool)
        queue = deque()

        # 3.2 添加有效种子点
        for r, c in seed_points:
            if 0 <= r < rows and 0 <= c < cols:
                if dem[r, c] <= current_level and not inundation[r, c]:
                    inundation[r, c] = 1
                    visited[r, c] = True
                    queue.append((r, c))

        # 3.3 8邻域淹没分析
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1), (0, 1),
                      (1, -1), (1, 0), (1, 1)]

        while queue:
            r, c = queue.popleft()
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    if not visited[nr, nc] and dem[nr, nc] <= current_level:
                        inundation[nr, nc] = 1
                        visited[nr, nc] = True
                        queue.append((nr, nc))

        # 3.4 保存当前结果
        inundation_series.append(inundation)
        save_result(ds, inundation, f"{output_dir}/inundation_{current_level:.1f}m.tif")

    # 4. 生成动态可视化
    generate_animation(dem, inundation_series, levels, output_dir)

    return inundation_series


def save_result(ds, data, path):
    """保存单次淹没结果"""
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(path, ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_Byte)
    out_ds.SetGeoTransform(ds.GetGeoTransform())
    out_ds.SetProjection(ds.GetProjection())
    out_ds.GetRasterBand(1).WriteArray(data)
    out_ds = None


def generate_animation(dem, inundation_series, levels, output_dir):
    """生成淹没过程动画"""
    fig, ax = plt.subplots(figsize=(10, 8))

    # 初始帧（DEM底图）
    dem_plot = ax.imshow(dem, cmap='terrain', vmin=np.min(dem), vmax=np.max(dem))
    inund_plot = ax.imshow(np.ma.masked_equal(inundation_series[0], 0),
                           cmap='Blues', alpha=0.6, vmin=0, vmax=1)
    title = ax.set_title(f"水位高程: {levels[0]:.1f}m")
    plt.colorbar(dem_plot, ax=ax, label='高程 (m)')

    def update(frame):
        inund_plot.set_array(np.ma.masked_equal(inundation_series[frame], 0))
        title.set_text(f"水位高程: {levels[frame]:.1f}m")
        return [inund_plot, title]

    ani = FuncAnimation(fig, update, frames=len(inundation_series),
                        interval=500, blit=True)
    ani.save(f"{output_dir}/inundation_animation.gif", writer='pillow', dpi=150)
    plt.close()


if __name__ == "__main__":
    # DEM 路径：命令行传入则用传入路径，否则用脚本同目录的 dem.tif，缺失时自动合成演示 DEM
    if len(sys.argv) > 1:
        dem_path = sys.argv[1]
    else:
        dem_path = os.path.join(SCRIPT_DIR, "dem.tif")
        if not os.path.exists(dem_path):
            dem_path = ensure_demo_dem(os.path.join(SCRIPT_DIR, "demo_dem.tif"))

    if not _GDAL_AVAILABLE:
        print("提示：本脚本基于 GDAL 的 Python 绑定（osgeo.gdal）读写栅格，当前环境未安装。")
        print("      可执行 conda install gdal（或 pip install GDAL）安装后重试。")
        sys.exit(0)

    # 动态淹没模拟
    # ----------------------开始---------------------------
    # 使用示例
    seed_points = [(100, 200), (105, 195)]  # 淹没源点（如河道位置）

    # 运行动态模拟（水位从50m到70m，步长2m）
    dynamic_inundation(
        dem_path=dem_path,
        seed_points=seed_points,
        min_level=50.0,
        max_level=70.0,
        step=2.0,
        output_dir=os.path.join(SCRIPT_DIR, "output_simulation")
    )
    # ----------------------结束---------------------------

    # ----------------连通性淹没算法示例---------------------
    # ----------------开始---------------------
    # 假设DEM中(100,200)是河道位置，水位高程50米
    seed_points = [(100, 200)]
    water_level = 50.0

    # 运行淹没分析
    inundation_map = connectivity_inundation(
        dem_path,
        seed_points,
        water_level,
        os.path.join(SCRIPT_DIR, "output_inundation.tif")
    )

    print(f"淹没面积: {np.sum(inundation_map)} 像元")
    # ----------------结束---------------------
