import numpy as np
import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import ndimage
import warnings

warnings.filterwarnings('ignore')
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

"""
主要功能：
1、坡度计算：
使用Sobel算子计算高程梯度
转换为角度表示
2、坡向计算：
计算每个像元的坡向
以0-360度表示（北为0度）
3、地形曲面面积计算（三种方法）：
向量算法：通过向量叉积计算三角形面积
海伦公式：使用三边长度计算三角形面积
投影法：基于坡度的投影面积计算
4、地表粗糙度计算（三种方法）：
对角线中点法：计算对角线中点的高差标准差
标准差法：使用3x3窗口的高程标准差
三角剖分法：将3x3窗口分为四个三角形分别计算
"""



class DEMTerrainAnalyzer:
    def __init__(self, dem_path):
        """初始化DEM分析器"""
        self.dem_path = dem_path
        self.load_dem()

    def load_dem(self):
        """加载DEM数据"""
        with rasterio.open(self.dem_path) as src:
            self.dem = src.read(1).astype(float)
            self.profile = src.profile
            self.resolution = src.res[0]  # 假设x和y分辨率相同
            self.nodata = src.nodata

            # 如果有无效值，填充为周围平均值
            if self.nodata is not None:
                mask = self.dem == self.nodata
                if mask.any():
                    self.dem[mask] = np.nan
                    self.dem = self.fill_nan(self.dem)

    def fill_nan(self, data):
        """填充NaN值"""
        from scipy import interpolate
        mask = np.isnan(data)
        data_filled = data.copy()

        if mask.any():
            # 使用最近邻插值
            x = np.arange(0, data.shape[1])
            y = np.arange(0, data.shape[0])
            xx, yy = np.meshgrid(x, y)

            # 获取有效值点
            valid_points = ~mask
            valid_data = data[valid_points]
            valid_xx = xx[valid_points]
            valid_yy = yy[valid_points]

            # 使用griddata插值
            from scipy.interpolate import griddata
            data_filled = griddata((valid_xx, valid_yy), valid_data,
                                   (xx, yy), method='nearest')

        return data_filled

    def calculate_slope_aspect(self):
        """计算坡度和坡向"""
        # 使用Sobel算子计算梯度
        dz_dx = ndimage.sobel(self.dem, axis=1) / (8 * self.resolution)
        dz_dy = ndimage.sobel(self.dem, axis=0) / (8 * self.resolution)

        # 计算坡度（弧度）
        slope_rad = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))

        # 转换为角度
        slope_deg = np.degrees(slope_rad)

        # 计算坡向（弧度）
        aspect_rad = np.arctan2(-dz_dy, dz_dx)

        # 转换为0-360度（北为0度，顺时针）
        aspect_deg = np.degrees(aspect_rad)
        aspect_deg = (aspect_deg + 360) % 360

        return slope_deg, aspect_deg

    def calculate_surface_area_vector(self):
        """使用向量方法计算地表曲面面积"""
        rows, cols = self.dem.shape
        area_grid = np.zeros_like(self.dem)

        for i in range(rows - 1):
            for j in range(cols - 1):
                # 获取四个顶点的高程
                z1 = self.dem[i, j]
                z2 = self.dem[i, j + 1]
                z3 = self.dem[i + 1, j]
                z4 = self.dem[i + 1, j + 1]

                # 创建两个三角形
                # 三角形1: (z1, z2, z4)
                v1 = np.array([0, 0, z1])
                v2 = np.array([self.resolution, 0, z2])
                v3 = np.array([self.resolution, self.resolution, z4])

                a = v2 - v1
                b = v3 - v1
                area1 = 0.5 * np.linalg.norm(np.cross(a, b))

                # 三角形2: (z1, z4, z3)
                v1 = np.array([0, 0, z1])
                v2 = np.array([self.resolution, self.resolution, z4])
                v3 = np.array([0, self.resolution, z3])

                a = v2 - v1
                b = v3 - v1
                area2 = 0.5 * np.linalg.norm(np.cross(a, b))

                # 分配到四个格网
                area_grid[i, j] += (area1 + area2) / 4
                area_grid[i, j + 1] += area1 / 4
                area_grid[i + 1, j] += area2 / 4
                area_grid[i + 1, j + 1] += (area1 + area2) / 4

        return area_grid

    def calculate_surface_area_heron(self):
        """使用海伦公式计算地表曲面面积"""
        rows, cols = self.dem.shape
        area_grid = np.zeros_like(self.dem)

        for i in range(rows - 1):
            for j in range(cols - 1):
                # 获取四个顶点的高程
                z1 = self.dem[i, j]
                z2 = self.dem[i, j + 1]
                z3 = self.dem[i + 1, j]
                z4 = self.dem[i + 1, j + 1]

                # 计算两个三角形的面积（海伦公式）
                # 三角形1: (z1, z2, z4)
                a = np.sqrt(self.resolution ** 2 + (z2 - z1) ** 2)  # 边1-2
                b = np.sqrt(self.resolution ** 2 + self.resolution ** 2 + (z4 - z2) ** 2)  # 边2-4
                c = np.sqrt(self.resolution ** 2 + self.resolution ** 2 + (z4 - z1) ** 2)  # 边1-4

                s = (a + b + c) / 2
                area1 = np.sqrt(s * (s - a) * (s - b) * (s - c))

                # 三角形2: (z1, z4, z3)
                a = np.sqrt(self.resolution ** 2 + self.resolution ** 2 + (z4 - z1) ** 2)  # 边1-4
                b = np.sqrt(self.resolution ** 2 + self.resolution ** 2 + (z4 - z3) ** 2)  # 边4-3
                c = np.sqrt(self.resolution ** 2 + (z3 - z1) ** 2)  # 边1-3

                s = (a + b + c) / 2
                area2 = np.sqrt(s * (s - a) * (s - b) * (s - c))

                # 分配到四个格网
                area_grid[i, j] += (area1 + area2) / 4
                area_grid[i, j + 1] += area1 / 4
                area_grid[i + 1, j] += area2 / 4
                area_grid[i + 1, j + 1] += (area1 + area2) / 4

        return area_grid

    def calculate_surface_area_projection(self):
        """使用投影方法计算地表曲面面积（考虑坡度的投影面积）"""
        slope_deg, _ = self.calculate_slope_aspect()
        slope_rad = np.radians(slope_deg)

        # 面积 = 平面面积 / cos(坡度)
        area_grid = (self.resolution ** 2) / np.cos(slope_rad)

        # 处理陡峭坡度（接近90度）
        area_grid[np.cos(slope_rad) < 0.001] = 0

        return area_grid

    def calculate_roughness_midpoint(self):
        """使用对角线中点高差法计算粗糙度"""
        rows, cols = self.dem.shape
        roughness = np.zeros_like(self.dem)

        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                # 获取3x3窗口
                window = self.dem[i - 1:i + 2, j - 1:j + 2]

                # 计算对角线中点的高差
                diag1_mid = (window[0, 0] + window[2, 2]) / 2
                diag2_mid = (window[0, 2] + window[2, 0]) / 2

                # 粗糙度 = 中点高差的标准差
                roughness[i, j] = np.std([diag1_mid, diag2_mid, window[1, 1]])

        # 处理边界
        roughness[0, :] = roughness[1, :]
        roughness[-1, :] = roughness[-2, :]
        roughness[:, 0] = roughness[:, 1]
        roughness[:, -1] = roughness[:, -2]

        return roughness

    def calculate_roughness_std(self):
        """使用高程标准差计算粗糙度"""
        roughness = np.zeros_like(self.dem)
        rows, cols = self.dem.shape

        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                # 3x3窗口的标准差
                window = self.dem[i - 1:i + 2, j - 1:j + 2]
                roughness[i, j] = np.std(window)

        # 处理边界
        roughness[0, :] = roughness[1, :]
        roughness[-1, :] = roughness[-2, :]
        roughness[:, 0] = roughness[:, 1]
        roughness[:, -1] = roughness[:, -2]

        return roughness

    def calculate_roughness_triangular(self):
        """使用三角剖分法计算粗糙度"""
        roughness = np.zeros_like(self.dem)
        rows, cols = self.dem.shape

        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                # 获取3x3窗口
                window = self.dem[i - 1:i + 2, j - 1:j + 2]

                # 创建四个三角形
                triangles = []

                # 三角形1: 左上三角
                tri1 = [window[0, 0], window[0, 1], window[1, 0]]
                triangles.append(np.std(tri1))

                # 三角形2: 右上三角
                tri2 = [window[0, 1], window[0, 2], window[1, 2]]
                triangles.append(np.std(tri2))

                # 三角形3: 左下三角
                tri3 = [window[1, 0], window[2, 0], window[2, 1]]
                triangles.append(np.std(tri3))

                # 三角形4: 右下三角
                tri4 = [window[1, 2], window[2, 1], window[2, 2]]
                triangles.append(np.std(tri4))

                # 粗糙度为三角形标准差的平均值
                roughness[i, j] = np.mean(triangles)

        # 处理边界
        roughness[0, :] = roughness[1, :]
        roughness[-1, :] = roughness[-2, :]
        roughness[:, 0] = roughness[:, 1]
        roughness[:, -1] = roughness[:, -2]

        return roughness

    def visualize_results(self):
        """可视化所有结果"""
        # 计算所有指标
        slope, aspect = self.calculate_slope_aspect()
        area_vector = self.calculate_surface_area_vector()
        area_heron = self.calculate_surface_area_heron()
        area_projection = self.calculate_surface_area_projection()
        roughness_midpoint = self.calculate_roughness_midpoint()
        roughness_std = self.calculate_roughness_std()
        roughness_tri = self.calculate_roughness_triangular()

        # 创建子图
        fig, axes = plt.subplots(4, 4, figsize=(20, 16))
        fig.suptitle('DEM地形分析结果', fontsize=16, fontweight='bold')

        # 1. 原始DEM
        im1 = axes[0, 0].imshow(self.dem, cmap='terrain')
        axes[0, 0].set_title('原始DEM')
        axes[0, 0].set_axis_off()
        plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)

        # 2. 坡度
        im2 = axes[0, 1].imshow(slope, cmap='YlOrRd', vmin=0, vmax=90)
        axes[0, 1].set_title('坡度 (°)')
        axes[0, 1].set_axis_off()
        plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

        # 3. 坡向
        im3 = axes[0, 2].imshow(aspect, cmap='hsv', vmin=0, vmax=360)
        axes[0, 2].set_title('坡向 (°)')
        axes[0, 2].set_axis_off()
        plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)

        # 4. 坡向玫瑰图（空着）
        axes[0, 3].axis('off')

        # 5. 向量法曲面面积
        im5 = axes[1, 0].imshow(area_vector, cmap='viridis')
        axes[1, 0].set_title('曲面面积 - 向量法')
        axes[1, 0].set_axis_off()
        plt.colorbar(im5, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # 6. 海伦公式曲面面积
        im6 = axes[1, 1].imshow(area_heron, cmap='viridis')
        axes[1, 1].set_title('曲面面积 - 海伦公式')
        axes[1, 1].set_axis_off()
        plt.colorbar(im6, ax=axes[1, 1], fraction=0.046, pad=0.04)

        # 7. 投影法曲面面积
        im7 = axes[1, 2].imshow(area_projection, cmap='viridis')
        axes[1, 2].set_title('曲面面积 - 投影法')
        axes[1, 2].set_axis_off()
        plt.colorbar(im7, ax=axes[1, 2], fraction=0.046, pad=0.04)

        # 8. 面积方法比较（箱线图）
        methods = ['向量法', '海伦公式', '投影法']
        areas = [area_vector.flatten(), area_heron.flatten(), area_projection.flatten()]
        print('areas: ',areas)
        axes[1, 3].boxplot(areas, labels=methods)
        axes[1, 3].set_title('面积计算方法比较')
        axes[1, 3].set_ylabel('面积值')
        axes[1, 3].tick_params(axis='x', rotation=45)

        # 9. 中点法粗糙度
        im9 = axes[2, 0].imshow(roughness_midpoint, cmap='plasma')
        axes[2, 0].set_title('粗糙度 - 中点法')
        axes[2, 0].set_axis_off()
        plt.colorbar(im9, ax=axes[2, 0], fraction=0.046, pad=0.04)

        # 10. 标准差法粗糙度
        im10 = axes[2, 1].imshow(roughness_std, cmap='plasma')
        axes[2, 1].set_title('粗糙度 - 标准差法')
        axes[2, 1].set_axis_off()
        plt.colorbar(im10, ax=axes[2, 1], fraction=0.046, pad=0.04)

        # 11. 三角剖分法粗糙度
        im11 = axes[2, 2].imshow(roughness_tri, cmap='plasma')
        axes[2, 2].set_title('粗糙度 - 三角剖分法')
        axes[2, 2].set_axis_off()
        plt.colorbar(im11, ax=axes[2, 2], fraction=0.046, pad=0.04)

        # 12. 粗糙度方法比较（箱线图）
        methods_rough = ['中点法', '标准差法', '三角剖分法']
        roughness_data = [roughness_midpoint.flatten(),
                          roughness_std.flatten(),
                          roughness_tri.flatten()]
        print('roughness_data: ',roughness_data)
        axes[2, 3].boxplot(roughness_data, labels=methods_rough)
        axes[2, 3].set_title('粗糙度计算方法比较')
        axes[2, 3].set_ylabel('粗糙度值')
        axes[2, 3].tick_params(axis='x', rotation=45)

        # 13. 坡度-面积关系
        sc1 = axes[3, 0].scatter(slope.flatten(), area_vector.flatten(),
                                 c=roughness_std.flatten(), alpha=0.5,
                                 cmap='coolwarm', s=1)
        axes[3, 0].set_xlabel('坡度 (°)')
        axes[3, 0].set_ylabel('曲面面积')
        axes[3, 0].set_title('坡度-面积关系')
        plt.colorbar(sc1, ax=axes[3, 0], label='粗糙度')

        # 14. 坡向-粗糙度关系
        sc2 = axes[3, 1].scatter(aspect.flatten(), roughness_std.flatten(),
                                 c=slope.flatten(), alpha=0.5,
                                 cmap='YlOrRd', s=1)
        axes[3, 1].set_xlabel('坡向 (°)')
        axes[3, 1].set_ylabel('粗糙度')
        axes[3, 1].set_title('坡向-粗糙度关系')
        plt.colorbar(sc2, ax=axes[3, 1], label='坡度')

        # 15. 坡向玫瑰图
        aspect_flat = aspect.flatten()
        aspect_rad = np.radians(aspect_flat)
        ax_rose = plt.subplot(4, 4, 15, projection='polar')

        # 修复直方图计算，确保维度匹配
        n_bins = 36
        theta = np.linspace(0.0, 2 * np.pi, n_bins, endpoint=False)
        # 使用 density=False 并手动调整bins
        radii, bin_edges = np.histogram(aspect_rad, bins=n_bins, range=(0, 2 * np.pi))
        width = 2 * np.pi / n_bins
        bars = ax_rose.bar(theta, radii, width=width, bottom=0.0)
        ax_rose.set_theta_zero_location('N')
        ax_rose.set_theta_direction(-1)
        ax_rose.set_title('坡向玫瑰图')

        # 16. 统计数据
        axes[3, 3].axis('off')
        stats_text = f"""
        统计数据汇总:
        -------------------
        高程范围: {self.dem.min():.1f} - {self.dem.max():.1f}
        平均坡度: {slope.mean():.1f}°
        最大坡度: {slope.max():.1f}°

        平均面积(向量法): {area_vector.mean():.2f}
        平均面积(海伦): {area_heron.mean():.2f}
        平均面积(投影): {area_projection.mean():.2f}

        平均粗糙度(中点): {roughness_midpoint.mean():.3f}
        平均粗糙度(标准差): {roughness_std.mean():.3f}
        平均粗糙度(三角): {roughness_tri.mean():.3f}
        """
        axes[3, 3].text(0.1, 0.5, stats_text, fontsize=9,
                        verticalalignment='center',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.show()

        return {
            'slope': slope,
            'aspect': aspect,
            'area_vector': area_vector,
            'area_heron': area_heron,
            'area_projection': area_projection,
            'roughness_midpoint': roughness_midpoint,
            'roughness_std': roughness_std,
            'roughness_tri': roughness_tri
        }

    def visualize_results_separate(self):
        """将可视化结果分成四张独立的图片"""
        # 计算所有指标
        slope, aspect = self.calculate_slope_aspect()
        area_vector = self.calculate_surface_area_vector()
        area_heron = self.calculate_surface_area_heron()
        area_projection = self.calculate_surface_area_projection()
        roughness_midpoint = self.calculate_roughness_midpoint()
        roughness_std = self.calculate_roughness_std()
        roughness_tri = self.calculate_roughness_triangular()

        # 图1: 基础地形特征
        fig1, axes1 = plt.subplots(2, 2, figsize=(12, 10))
        fig1.suptitle('基础地形特征', fontsize=16, fontweight='bold')

        # 1.1 原始DEM
        im1 = axes1[0, 0].imshow(self.dem, cmap='terrain')
        axes1[0, 0].set_title('原始DEM')
        axes1[0, 0].set_axis_off()
        plt.colorbar(im1, ax=axes1[0, 0], fraction=0.046, pad=0.04)

        # 1.2 坡度
        im2 = axes1[0, 1].imshow(slope, cmap='YlOrRd', vmin=0, vmax=90)
        axes1[0, 1].set_title('坡度 (°)')
        axes1[0, 1].set_axis_off()
        plt.colorbar(im2, ax=axes1[0, 1], fraction=0.046, pad=0.04)

        # 1.3 坡向
        im3 = axes1[1, 0].imshow(aspect, cmap='hsv', vmin=0, vmax=360)
        axes1[1, 0].set_title('坡向 (°)')
        axes1[1, 0].set_axis_off()
        plt.colorbar(im3, ax=axes1[1, 0], fraction=0.046, pad=0.04)

        # 1.4 坡向玫瑰图
        aspect_flat = aspect.flatten()
        aspect_rad = np.radians(aspect_flat)
        ax_rose = plt.subplot(2, 2, 4, projection='polar')
        n_bins = 36
        theta = np.linspace(0.0, 2 * np.pi, n_bins, endpoint=False)
        radii, _ = np.histogram(aspect_rad, bins=n_bins, range=(0, 2 * np.pi))
        width = 2 * np.pi / n_bins
        bars = ax_rose.bar(theta, radii, width=width, bottom=0.0)
        ax_rose.set_theta_zero_location('N')
        ax_rose.set_theta_direction(-1)
        ax_rose.set_title('坡向玫瑰图')

        plt.tight_layout()
        plt.show()

        # 图2: 地表曲面面积计算
        fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10))
        fig2.suptitle('地表曲面面积计算', fontsize=16, fontweight='bold')

        # 2.1 向量法曲面面积
        im5 = axes2[0, 0].imshow(area_vector, cmap='viridis')
        axes2[0, 0].set_title('曲面面积 - 向量法')
        axes2[0, 0].set_axis_off()
        plt.colorbar(im5, ax=axes2[0, 0], fraction=0.046, pad=0.04)

        # 2.2 海伦公式曲面面积
        im6 = axes2[0, 1].imshow(area_heron, cmap='viridis')
        axes2[0, 1].set_title('曲面面积 - 海伦公式')
        axes2[0, 1].set_axis_off()
        plt.colorbar(im6, ax=axes2[0, 1], fraction=0.046, pad=0.04)

        # 2.3 投影法曲面面积
        im7 = axes2[1, 0].imshow(area_projection, cmap='viridis')
        axes2[1, 0].set_title('曲面面积 - 投影法')
        axes2[1, 0].set_axis_off()
        plt.colorbar(im7, ax=axes2[1, 0], fraction=0.046, pad=0.04)

        # 2.4 面积方法比较（箱线图）
        methods = ['向量法', '海伦公式', '投影法']
        areas = [area_vector.flatten(), area_heron.flatten(), area_projection.flatten()]
        # matplotlib 3.9 起 boxplot 的 labels 参数改名为 tick_labels，这里做兼容
        try:
            axes2[1, 1].boxplot(areas, tick_labels=methods)
        except TypeError:
            axes2[1, 1].boxplot(areas, labels=methods)
        axes2[1, 1].set_title('面积计算方法比较')
        axes2[1, 1].set_ylabel('面积值')
        axes2[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.show()

        # 图3: 地表粗糙度计算
        fig3, axes3 = plt.subplots(2, 2, figsize=(12, 10))
        fig3.suptitle('地表粗糙度计算', fontsize=16, fontweight='bold')

        # 3.1 中点法粗糙度
        im9 = axes3[0, 0].imshow(roughness_midpoint, cmap='plasma')
        axes3[0, 0].set_title('粗糙度 - 中点法')
        axes3[0, 0].set_axis_off()
        plt.colorbar(im9, ax=axes3[0, 0], fraction=0.046, pad=0.04)

        # 3.2 标准差法粗糙度
        im10 = axes3[0, 1].imshow(roughness_std, cmap='plasma')
        axes3[0, 1].set_title('粗糙度 - 标准差法')
        axes3[0, 1].set_axis_off()
        plt.colorbar(im10, ax=axes3[0, 1], fraction=0.046, pad=0.04)

        # 3.3 三角剖分法粗糙度
        im11 = axes3[1, 0].imshow(roughness_tri, cmap='plasma')
        axes3[1, 0].set_title('粗糙度 - 三角剖分法')
        axes3[1, 0].set_axis_off()
        plt.colorbar(im11, ax=axes3[1, 0], fraction=0.046, pad=0.04)

        # 3.4 粗糙度方法比较（箱线图）
        methods_rough = ['中点法', '标准差法', '三角剖分法']
        roughness_data = [roughness_midpoint.flatten(),
                          roughness_std.flatten(),
                          roughness_tri.flatten()]
        axes3[1, 1].boxplot(roughness_data, labels=methods_rough)
        axes3[1, 1].set_title('粗糙度计算方法比较')
        axes3[1, 1].set_ylabel('粗糙度值')
        axes3[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.show()

        # 图4: 关系分析和统计数据
        fig4, axes4 = plt.subplots(2, 2, figsize=(12, 10))
        fig4.suptitle('关系分析和统计数据', fontsize=16, fontweight='bold')

        # 4.1 坡度-面积关系
        sc1 = axes4[0, 0].scatter(slope.flatten(), area_vector.flatten(),
                                  c=roughness_std.flatten(), alpha=0.5,
                                  cmap='coolwarm', s=1)
        axes4[0, 0].set_xlabel('坡度 (°)')
        axes4[0, 0].set_ylabel('曲面面积')
        axes4[0, 0].set_title('坡度-面积关系')
        plt.colorbar(sc1, ax=axes4[0, 0], label='粗糙度')

        # 4.2 坡向-粗糙度关系
        sc2 = axes4[0, 1].scatter(aspect.flatten(), roughness_std.flatten(),
                                  c=slope.flatten(), alpha=0.5,
                                  cmap='YlOrRd', s=1)
        axes4[0, 1].set_xlabel('坡向 (°)')
        axes4[0, 1].set_ylabel('粗糙度')
        axes4[0, 1].set_title('坡向-粗糙度关系')
        plt.colorbar(sc2, ax=axes4[0, 1], label='坡度')

        # 4.3 统计数据汇总
        axes4[1, 0].axis('off')
        stats_text = f"""
        统计数据汇总:
        -------------------
        高程范围: {self.dem.min():.1f} - {self.dem.max():.1f}
        平均坡度: {slope.mean():.1f}°
        最大坡度: {slope.max():.1f}°

        平均面积(向量法): {area_vector.mean():.2f}
        平均面积(海伦): {area_heron.mean():.2f}
        平均面积(投影): {area_projection.mean():.2f}

        平均粗糙度(中点): {roughness_midpoint.mean():.3f}
        平均粗糙度(标准差): {roughness_std.mean():.3f}
        平均粗糙度(三角): {roughness_tri.mean():.3f}
        """
        axes4[1, 0].text(0.1, 0.5, stats_text, fontsize=9,
                         verticalalignment='center',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 4.4 空白占位图
        axes4[1, 1].axis('off')

        plt.tight_layout()
        plt.show()

        return {
            'slope': slope,
            'aspect': aspect,
            'area_vector': area_vector,
            'area_heron': area_heron,
            'area_projection': area_projection,
            'roughness_midpoint': roughness_midpoint,
            'roughness_std': roughness_std,
            'roughness_tri': roughness_tri
        }


# 使用示例
if __name__ == "__main__":
    # 注意：这里需要一个DEM文件路径
    # 你可以使用自己的DEM文件，或者生成一个示例DEM

    # 创建一个示例DEM（如果实际DEM文件不可用）
    def create_sample_dem():
        """创建示例DEM数据"""
        x = np.linspace(-5, 5, 100)
        y = np.linspace(-5, 5, 100)
        X, Y = np.meshgrid(x, y)

        # 创建复杂地形
        Z = (np.sin(np.sqrt(X ** 2 + Y ** 2)) * 10 +  # 正弦波地形
             np.exp(-0.1 * (X ** 2 + Y ** 2)) * 20 +  # 高斯山丘
             np.random.randn(100, 100) * 2)  # 随机噪声

        return Z


    # 创建示例DEM
    sample_dem = create_sample_dem()

    # 保存为临时文件（如果需要）
    import tempfile
    import os
    from rasterio.transform import from_origin

    # 创建一个临时的DEM文件。先取文件名并立即关闭句柄：
    # NamedTemporaryFile 打开期间会占用文件，Windows 上随后无法删除（WinError 32）
    tmp = tempfile.NamedTemporaryFile(suffix='.tif', delete=False)
    temp_dem_path = tmp.name
    tmp.close()

    # 写入DEM数据
    transform = from_origin(0, 0, 10, 10)  # 10米分辨率
    with rasterio.open(
            temp_dem_path, 'w',
            driver='GTiff',
            height=sample_dem.shape[0],
            width=sample_dem.shape[1],
            count=1,
            dtype=sample_dem.dtype,
            crs='EPSG:4326',
            transform=transform,
            nodata=-9999
    ) as dst:
        dst.write(sample_dem, 1)

    # 使用分析器
    analyzer = DEMTerrainAnalyzer(temp_dem_path)

    # 计算并可视化
    results = analyzer.visualize_results_separate()

    # 清理临时文件
    os.unlink(temp_dem_path)

    print("分析完成！")