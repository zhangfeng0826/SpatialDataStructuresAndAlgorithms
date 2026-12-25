"""
用 Marching Squares 从规则格网 DEM 生成等高线（含平滑与导出）
对应教材 7.x 节：等值线生成的完整使用示例

说明：
1. 本文件与 Chapter7/contour/dem2contour.py 内容高度重合：同一套 generate_dem_data、
   marching_squares_contours（均调 skimage 的 find_contours）、ContourGenerator、main。
   差别只在 simple_contour_tracing：本文件用 4 邻域掩码差异找边缘像元，dem2contour.py
   直接复用 find_contours；改算法时两边需同步，一般只维护 dem2contour.py 即可。
2. 与 Chapter7/contour/TINContourGenerator.py 不是同一算法：本文件处理规则格网（DEM 矩阵），
   每个格网单元用 4 位状态查表；TINContourGenerator 处理散点，先 Delaunay 建三角网再在
   三角形边与等高线求交。两者入口不同、可对照阅读：格网数据用本文件，散点数据用 TIN 版。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from skimage import measure
import matplotlib.font_manager as fm

# 获取系统可用字体
# fonts = [f.name for f in fm.fontManager.ttflist]
# print("可用字体:", fonts)

# 选择一个支持中文的字体
plt.rcParams['font.family'] = 'Microsoft YaHei'  # 或其他中文字体



def generate_dem_data(width=100, height=100):
    """生成模拟DEM数据（山峰地形）"""
    x = np.linspace(-3, 3, width)
    y = np.linspace(-3, 3, height)
    X, Y = np.meshgrid(x, y)

    # 生成多个山峰
    Z = (np.exp(-(X ** 2 + Y ** 2)) +
         0.5 * np.exp(-((X - 1.5) ** 2 + (Y - 1.5) ** 2)) +
         0.3 * np.exp(-((X + 1) ** 2 + (Y - 1) ** 2)) -
         0.2 * np.exp(-((X + 0.5) ** 2 + (Y + 1.5) ** 2)))

    # 添加随机噪声
    Z += np.random.normal(0, 0.02, Z.shape)

    return X, Y, Z


def simple_contour_tracing(dem, levels):
    """
    简单的等高线追踪算法（基于边缘检测）

    参数:
    - dem: 2D数组，DEM数据
    - levels: 等高线高度列表
    """
    contours = []

    for level in levels:
        # 创建布尔掩码
        mask = dem >= level

        # 找到边缘
        edges = np.zeros_like(dem, dtype=bool)

        # 检查每个像素的邻居
        for i in range(1, dem.shape[0] - 1):
            for j in range(1, dem.shape[1] - 1):
                if mask[i, j] != mask[i - 1, j] or \
                        mask[i, j] != mask[i + 1, j] or \
                        mask[i, j] != mask[i, j - 1] or \
                        mask[i, j] != mask[i, j + 1]:
                    edges[i, j] = True

        # 获取边缘点的坐标（修正版）
        y_coords, x_coords = np.where(edges)
        # 注意：numpy.where返回的是(row, col)，即(y, x)

        if len(x_coords) > 0:
            # 将点按顺序连接（简化版本）
            points = list(zip(x_coords, y_coords))
            contours.append((level, points))

    return contours


def marching_squares_contours(dem, x_range, y_range, levels):
    """
    使用Marching Squares算法生成等高线

    参数:
    - dem: 2D DEM数据
    - x_range: x坐标范围
    - y_range: y坐标范围
    - levels: 等高线高度列表
    """
    all_contours = []

    for level in levels:
        # 使用skimage的measure模块实现Marching Squares
        contours = measure.find_contours(dem, level)

        for contour in contours:
            # 将像素坐标转换为实际坐标
            y_coords, x_coords = contour[:, 0], contour[:, 1]

            # 坐标转换
            x_coords = np.interp(x_coords,
                                 [0, dem.shape[1] - 1],
                                 [x_range[0], x_range[1]])
            y_coords = np.interp(y_coords,
                                 [0, dem.shape[0] - 1],
                                 [y_range[0], y_range[1]])

            all_contours.append((level, list(zip(x_coords, y_coords))))

    return all_contours


def plot_contours(X, Y, Z, contours=None, levels=10):
    """绘制DEM和等高线"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. DEM地形图
    ax1 = axes[0, 0]
    dem_plot = ax1.imshow(Z, extent=[X.min(), X.max(), Y.min(), Y.max()],
                          cmap='terrain', origin='lower')
    ax1.set_title('DEM地形图')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    plt.colorbar(dem_plot, ax=ax1, label='高程')

    # 2. 使用matplotlib内置等高线
    ax2 = axes[0, 1]
    if isinstance(levels, int):
        levels = np.linspace(Z.min(), Z.max(), levels)

    contour_plot = ax2.contour(X, Y, Z, levels=levels, colors='black', linewidths=0.5)
    ax2.set_title('Matplotlib等高线')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')

    # 3. 填充等高线
    ax3 = axes[1, 0]
    contourf_plot = ax3.contourf(X, Y, Z, levels=levels, cmap='terrain')
    ax3.set_title('填充等高线')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    plt.colorbar(contourf_plot, ax=ax3, label='高程')

    # 4. 显示自定义算法生成的等高线
    ax4 = axes[1, 1]
    if contours:
        # 获取DEM的坐标范围
        x_min, x_max = X.min(), X.max()
        y_min, y_max = Y.min(), Y.max()

        for level, points in contours:
            if len(points) > 1:
                # 转换像素坐标到实际坐标
                x_pixels = [p[0] for p in points]
                y_pixels = [p[1] for p in points]

                # 坐标转换（从像素坐标到实际坐标）
                x_vals = np.interp(x_pixels,
                                   [0, Z.shape[1] - 1],
                                   [x_min, x_max])
                y_vals = np.interp(y_pixels,
                                   [0, Z.shape[0] - 1],
                                   [y_min, y_max])

                ax4.plot(x_vals, y_vals, '-', linewidth=0.5,
                         label=f'Level: {level:.2f}')

    ax4.set_title('自定义算法等高线')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_xlim([X.min(), X.max()])
    ax4.set_ylim([Y.min(), Y.max()])

    plt.tight_layout()
    plt.show()


def export_contours_to_shapefile(contours, filename='contours.shp'):
    """将等高线导出为Shapefile格式"""
    try:
        import geopandas as gpd
        from shapely.geometry import LineString

        # 创建GeoDataFrame
        gdf_list = []
        for level, points in contours:
            if len(points) > 1:
                line = LineString(points)
                gdf_list.append({'elevation': level, 'geometry': line})

        if gdf_list:
            gdf = gpd.GeoDataFrame(gdf_list, crs='EPSG:4326')
            gdf.to_file(filename)
            print(f"等高线已导出到 {filename}")
    except ImportError:
        print("请安装geopandas和shapely以支持Shapefile导出")


class ContourGenerator:
    """等高线生成器类"""

    def __init__(self, dem_data):
        """
        初始化

        参数:
        - dem_data: DEM数据数组
        """
        self.dem = dem_data
        self.shape = dem_data.shape

    def generate_contours(self, n_levels=10, method='marching_squares'):
        """
        生成等高线

        参数:
        - n_levels: 等高线数量或具体高度列表
        - method: 算法类型 ('simple', 'marching_squares')
        """
        if isinstance(n_levels, int):
            levels = np.linspace(self.dem.min(), self.dem.max(), n_levels)
        else:
            levels = n_levels

        if method == 'simple':
            return simple_contour_tracing(self.dem, levels)
        elif method == 'marching_squares':
            # 假设坐标范围
            x_range = (0, self.shape[1])
            y_range = (0, self.shape[0])
            return marching_squares_contours(self.dem, x_range, y_range, levels)
        else:
            raise ValueError(f"不支持的算法类型: {method}")

    def smooth_contours(self, contours, smoothing_factor=0.01):
        """平滑等高线"""
        smoothed_contours = []

        for level, points in contours:
            if len(points) > 10:  # 只有足够长的线才平滑
                x = [p[0] for p in points]
                y = [p[1] for p in points]

                # 使用样条插值平滑
                t = np.linspace(0, 1, len(x))
                spl_x = interpolate.UnivariateSpline(t, x, s=smoothing_factor)
                spl_y = interpolate.UnivariateSpline(t, y, s=smoothing_factor)

                t_smooth = np.linspace(0, 1, 100)
                x_smooth = spl_x(t_smooth)
                y_smooth = spl_y(t_smooth)

                smoothed_points = list(zip(x_smooth, y_smooth))
                smoothed_contours.append((level, smoothed_points))
            else:
                smoothed_contours.append((level, points))

        return smoothed_contours


# 使用示例
def main():
    # 1. 生成模拟DEM数据
    print("生成DEM数据...")
    X, Y, Z = generate_dem_data(200, 200)

    # 2. 创建等高线生成器
    generator = ContourGenerator(Z)

    # 3. 生成等高线
    print("生成等高线...")
    contours = generator.generate_contours(n_levels=15, method='marching_squares')

    # 4. 平滑等高线
    print("平滑等高线...")
    smoothed_contours = generator.smooth_contours(contours, smoothing_factor=0.05)

    # 5. 绘制结果
    print("绘制结果...")
    plot_contours(X, Y, Z, contours=smoothed_contours, levels=15)

    # 6. 导出等高线（可选）
    # export_contours_to_shapefile(smoothed_contours)

    print(f"生成了 {len(smoothed_contours)} 条等高线")


if __name__ == "__main__":
    main()