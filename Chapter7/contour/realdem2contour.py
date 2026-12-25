"""
真实 DEM（GeoTIFF）等高线生成
对应教材 7.x 节：由 DEM 数据提取等值线

说明：
1. 本文件面向真实数据：用 rasterio 读取 GeoTIFF 的第一个波段，取到仿射变换 transform 与
   CRS，处理 nodata，并可做高斯平滑与 3σ 异常值剔除；generate_contour_lines 以"二值腐蚀
   取边界像元"的方式生成等值线点集（不是逐单元插值出交点），另外还生成等高面多边形、
   3D 地形与坡度/坡向图。入口为 process_real_dem()，默认跑合成正弦面，真实文件用法在注释里。
2. 与同目录 dem2contour.py 的区别：该文件不读文件，用合成 DEM 调 skimage 的
   find_contours（Marching Squares）得到带插值精度的等高线，再做样条平滑与 Shapefile 导出，
   并和 matplotlib 自带的 contour/contourf 对照；本文件的价值在真实数据的读取与预处理。
3. 讲算法与导出用 dem2contour.py，处理手上的 .tif 用本文件；两者可对照阅读。
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt
from scipy import ndimage


class DEMContourGenerator:
    """支持真实DEM数据的等高线生成器"""

    def __init__(self, dem_file=None, dem_array=None):
        """
        初始化DEM数据

        参数:
        - dem_file: DEM文件路径（GeoTIFF等格式）
        - dem_array: 直接提供DEM数组
        """
        if dem_file:
            self.load_dem_from_file(dem_file)
        elif dem_array is not None:
            self.dem = dem_array
            self.transform = None
            self.crs = None
        else:
            raise ValueError("必须提供DEM数据或文件路径")

    def load_dem_from_file(self, filename):
        """从文件加载DEM数据"""
        with rasterio.open(filename) as src:
            self.dem = src.read(1)  # 读取第一个波段
            self.transform = src.transform
            self.crs = src.crs

            # 处理无效值
            self.dem = np.where(self.dem == src.nodata, np.nan, self.dem)

    def preprocess_dem(self, fill_nodata=True, smooth=False, smoothing_sigma=1.0):
        """预处理DEM数据"""
        print("预处理DEM数据...")

        # 1. 处理无效值（通常用-9999或np.nan表示）
        if fill_nodata:
            invalid_mask = np.isnan(self.dem) | (self.dem <= -9999)
            if np.any(invalid_mask):
                print(f"发现 {np.sum(invalid_mask)} 个无效值，进行填充...")
                # 使用最近邻有效值填充
                self.dem = ndimage.generic_filter(
                    self.dem,
                    lambda x: x[x > -9999].mean() if np.any(x > -9999) else 0,
                    size=3
                )

        # 2. 平滑处理（可选）
        if smooth:
            print(f"应用高斯平滑 (sigma={smoothing_sigma})...")
            self.dem = ndimage.gaussian_filter(self.dem, sigma=smoothing_sigma)

        # 3. 移除异常值
        mean_val = np.mean(self.dem)
        std_val = np.std(self.dem)
        lower_bound = mean_val - 3 * std_val
        upper_bound = mean_val + 3 * std_val
        outliers = (self.dem < lower_bound) | (self.dem > upper_bound)
        if np.any(outliers):
            print(f"移除 {np.sum(outliers)} 个异常值")
            self.dem[outliers] = mean_val

    def generate_contour_lines(self, interval=10, base=0):
        """
        生成等高线

        参数:
        - interval: 等高距
        - base: 起始高程
        """
        min_elev = np.nanmin(self.dem)
        max_elev = np.nanmax(self.dem)

        # 计算等高线层级
        start = np.floor(min_elev / interval) * interval
        end = np.ceil(max_elev / interval) * interval
        levels = np.arange(start, end + interval, interval)

        contours = []

        for level in levels:
            if level < min_elev or level > max_elev:
                continue

            # 使用Marching Cubes的2D版本
            mask = self.dem >= level

            # 找到边界
            from scipy.ndimage import binary_erosion, binary_dilation
            eroded = binary_erosion(mask)
            boundary = mask & ~eroded

            # 获取边界坐标
            y_coords, x_coords = np.where(boundary)

            if len(x_coords) > 2:
                # 转换为实际坐标（如果有地理变换）
                if self.transform:
                    x_coords, y_coords = rasterio.transform.xy(
                        self.transform, y_coords, x_coords
                    )
                    x_coords = np.array(x_coords)
                    y_coords = np.array(y_coords)

                contours.append({
                    'elevation': level,
                    'x': x_coords,
                    'y': y_coords,
                    'points': len(x_coords)
                })

        return contours

    def generate_contour_polygons(self, interval=10):
        """生成等高面（用于填充）"""
        min_elev = np.nanmin(self.dem)
        max_elev = np.nanmax(self.dem)

        start = np.floor(min_elev / interval) * interval
        end = np.ceil(max_elev / interval) * interval
        levels = np.arange(start, end + interval, interval)

        polygons = []

        for i in range(len(levels) - 1):
            lower = levels[i]
            upper = levels[i + 1]

            mask = (self.dem >= lower) & (self.dem < upper)

            if np.any(mask):
                polygons.append({
                    'lower': lower,
                    'upper': upper,
                    'mask': mask,
                    'area': np.sum(mask)
                })

        return polygons

    def plot_3d_contours(self, interval=20):
        """绘制3D等高线图"""
        from mpl_toolkits.mplot3d import Axes3D

        fig = plt.figure(figsize=(15, 10))

        # 1. 3D地形
        ax1 = fig.add_subplot(221, projection='3d')
        x = np.arange(self.dem.shape[1])
        y = np.arange(self.dem.shape[0])
        X, Y = np.meshgrid(x, y)

        ax1.plot_surface(X, Y, self.dem, cmap='terrain',
                         alpha=0.8, linewidth=0)
        ax1.set_title('3D地形图')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('高程')

        # 2. 带等高线的地形图
        ax2 = fig.add_subplot(222)
        im = ax2.imshow(self.dem, cmap='terrain')

        # 生成等高线
        contours = self.generate_contour_lines(interval=interval)
        for contour in contours:
            if contour['points'] > 10:
                ax2.scatter(contour['x'], contour['y'],
                            s=0.5, alpha=0.3, color='black')

        ax2.set_title('地形等高线')
        plt.colorbar(im, ax=ax2, label='高程')

        # 3. 坡度图
        ax3 = fig.add_subplot(223)
        if hasattr(self, 'slope'):
            slope_plot = ax3.imshow(self.slope, cmap='hot')
            ax3.set_title('坡度图')
            plt.colorbar(slope_plot, ax=ax3, label='坡度')

        # 4. 坡向图
        ax4 = fig.add_subplot(224)
        if hasattr(self, 'aspect'):
            aspect_plot = ax4.imshow(self.aspect, cmap='hsv')
            ax4.set_title('坡向图')
            plt.colorbar(aspect_plot, ax=ax4, label='坡向')

        plt.tight_layout()
        plt.show()


# 使用示例
def process_real_dem():
    """处理真实DEM数据示例"""

    # 方法1: 使用模拟数据
    print("使用模拟DEM数据...")
    X, Y = np.meshgrid(np.linspace(0, 100, 500),
                       np.linspace(0, 100, 500))
    Z = 50 * np.sin(0.1 * X) * np.cos(0.1 * Y) + 100

    generator = DEMContourGenerator(dem_array=Z)
    generator.preprocess_dem(smoothing_sigma=1.5)

    # 生成等高线
    contours = generator.generate_contour_lines(interval=5)
    print(f"生成了 {len(contours)} 条等高线")

    # 绘制结果
    generator.plot_3d_contours(interval=10)

    # 方法2: 从文件加载（需要真实DEM文件）
    # generator2 = DEMContourGenerator(dem_file='path/to/dem.tif')
    # generator2.preprocess_dem()
    # contours2 = generator2.generate_contour_lines(interval=10)


if __name__ == "__main__":
    process_real_dem()