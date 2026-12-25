"""
规则格网 DEM 生成等高线（合成数据 + 平滑 + 导出）
对应教材 7.x 节：由 DEM 提取等值线

说明：
1. 本文件的输入是 generate_dem_data 现场生成的 200×200 合成 DEM（多个高斯峰 + 噪声），
   等高线由 skimage.measure.find_contours（即 Marching Squares）计算，再按行列索引
   线性映射到实际 x/y 坐标，可选用 UnivariateSpline 平滑并可导出 Shapefile。
   还并列画出 matplotlib 的 contour / contourf 作对照，入口为 main()。
2. 与同目录 realdem2contour.py 的区别：该文件面向真实数据，用 rasterio 读 GeoTIFF、
   处理 nodata 与仿射变换/CRS、做 3σ 异常值剔除并出 3D 地形与坡度坡向图，其等值线是
   二值腐蚀取边界像元得到的；本文件不读文件、不做数据清洗，专注"等值线算法 + 平滑 + 导出"。
3. 只有合成数据、想讲清算法本身用本文件；手上已有 .tif 要处理用 realdem2contour.py。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from skimage import measure

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False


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
    简单的等高线追踪算法（基于scikit-image的轮廓查找）

    参数:
    - dem: 2D数组，DEM数据
    - levels: 等高线高度列表
    """
    contours = []

    for level in levels:
        # 使用measure.find_contours找到等高线
        contour_lines = measure.find_contours(dem, level)

        # 转换为点列表格式
        for line in contour_lines:
            # line是Nx2数组，第一列是行(y)，第二列是列(x)
            points = [(point[1], point[0]) for point in line]  # 转换为(x,y)格式
            contours.append((level, points))

    return contours


def marching_squares_contours(dem, x_range, y_range, levels):
    """
    使用Marching Squares算法生成等高线

    参数:
    - dem: 2D DEM数据
    - x_range: x坐标范围 [min_x, max_x]
    - y_range: y坐标范围 [min_y, max_y]
    - levels: 等高线高度列表
    """
    all_contours = []

    # 获取实际坐标范围
    min_x, max_x = x_range
    min_y, max_y = y_range

    for level in levels:
        # 使用skimage的measure模块实现Marching Squares
        contours = measure.find_contours(dem, level)

        for contour in contours:
            # 注意：find_contours返回的是(row, col)即(y, x)索引
            row_indices, col_indices = contour[:, 0], contour[:, 1]

            # 正确的坐标转换：从像素索引到实际坐标
            x_coords = np.interp(col_indices,  # 列索引对应x坐标
                                 [0, dem.shape[1] - 1],
                                 [min_x, max_x])
            y_coords = np.interp(row_indices,  # 行索引对应y坐标
                                 [0, dem.shape[0] - 1],
                                 [min_y, max_y])

            # 确保点是以(x, y)格式存储
            points = list(zip(x_coords, y_coords))
            all_contours.append((level, points))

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
        for level, points in contours:
            if len(points) > 1:
                x_vals = [p[0] for p in points]
                y_vals = [p[1] for p in points]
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

    def __init__(self, dem_data, x_coords=None, y_coords=None):
        """
        初始化

        参数:
        - dem_data: DEM数据数组
        - x_coords: x坐标数组（1D）
        - y_coords: y坐标数组（1D）
        """
        self.dem = dem_data
        self.shape = dem_data.shape
        # 如果没有提供坐标，则默认使用像素索引
        self.x_coords = x_coords if x_coords is not None else np.arange(self.shape[1])
        self.y_coords = y_coords if y_coords is not None else np.arange(self.shape[0])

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
            # 使用实际坐标范围
            x_range = (self.x_coords.min(), self.x_coords.max())
            y_range = (self.y_coords.min(), self.y_coords.max())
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

    # 2. 创建等高线生成器（传入实际坐标）
    generator = ContourGenerator(Z, X[0, :], Y[:, 0])  # 传递x和y坐标向量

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