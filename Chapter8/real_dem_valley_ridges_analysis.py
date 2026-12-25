import os

from scipy import ndimage
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import rasterio
import warnings

warnings.filterwarnings('ignore')
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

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


class DEMAnalyzer:
    def __init__(self, dem_data=None, dem_path=None, cell_size=1.0):
        """初始化DEM分析器

        Parameters:
        -----------
        dem_data : numpy.ndarray, optional
            直接传入DEM数据数组
        dem_path : str, optional
            DEM文件路径（支持.tif, .asc等格式）
        cell_size : float
            像元大小（单位：米）
        """
        self.cell_size = cell_size

        if dem_data is not None:
            self.dem = dem_data.astype(np.float32)
        elif dem_path is not None:
            self.dem = self.load_dem_from_file(dem_path)
        else:
            raise ValueError("必须提供DEM数据或文件路径")

        self.height, self.width = self.dem.shape
        self.ridges = None
        self.valleys = None

    def load_dem_from_file(self, file_path):
        """从文件加载DEM数据"""
        print(f"加载DEM文件: {file_path}")

        try:
            # 使用rasterio读取地理空间数据
            with rasterio.open(file_path) as src:
                dem = src.read(1)  # 读取第一个波段

                # 获取元数据
                self.cell_size = src.res[0]
                self.crs = src.crs
                self.transform = src.transform
                self.bounds = src.bounds

                print(f"DEM尺寸: {dem.shape}")
                print(f"像元大小: {self.cell_size} 米")
                print(f"坐标参考系: {self.crs}")
                print(f"高程范围: [{dem.min():.2f}, {dem.max():.2f}] 米")

                return dem.astype(np.float32)

        except ImportError:
            print("警告: rasterio未安装，使用numpy加载")
            # 简单加载（仅适用于原始二进制数据）
            dem = np.fromfile(file_path, dtype=np.float32)
            # 假设是方形数据
            size = int(np.sqrt(len(dem)))
            return dem[:size * size].reshape(size, size)

    def preprocess_dem(self, fill_nodata=True, smooth=False):
        """预处理DEM数据"""
        print("预处理DEM数据...")

        # 1. 处理无效值（通常用-9999或np.nan表示）
        if fill_nodata:
            invalid_mask = np.isnan(self.dem) | (self.dem <= -9999)
            if np.any(invalid_mask):
                print(f"发现 {np.sum(invalid_mask)} 个无效值，进行填充...")
                # 使用最近邻有效值填充
                from scipy import ndimage
                self.dem = ndimage.generic_filter(
                    self.dem,
                    lambda x: x[x > -9999].mean() if np.any(x > -9999) else 0,
                    size=3
                )

        # 2. 平滑处理（可选）
        if smooth:
            print("应用高斯平滑...")
            self.dem = ndimage.gaussian_filter(self.dem, sigma=1)

        # 3. 移除异常值
        mean_val = np.mean(self.dem)
        std_val = np.std(self.dem)
        lower_bound = mean_val - 3 * std_val
        upper_bound = mean_val + 3 * std_val
        outliers = (self.dem < lower_bound) | (self.dem > upper_bound)
        if np.any(outliers):
            print(f"移除 {np.sum(outliers)} 个异常值")
            self.dem[outliers] = mean_val

    def calculate_slope(self):
        """计算坡度（基于Horn算法）"""
        print("计算坡度...")

        # Horn算法（1981），GIS标准算法
        kernel_x = np.array([[-1, 0, 1],
                             [-2, 0, 2],
                             [-1, 0, 1]]) / (8 * self.cell_size)

        kernel_y = np.array([[-1, -2, -1],
                             [0, 0, 0],
                             [1, 2, 1]]) / (8 * self.cell_size)

        dz_dx = ndimage.convolve(self.dem, kernel_x, mode='constant', cval=0)
        dz_dy = ndimage.convolve(self.dem, kernel_y, mode='constant', cval=0)

        # 坡度（弧度）
        slope_rad = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))

        # 坡度（度数）
        slope_deg = np.degrees(slope_rad)

        return slope_deg, dz_dx, dz_dy

    def calculate_aspect(self):
        """计算坡向"""
        _, dz_dx, dz_dy = self.calculate_slope()

        # 坡向（弧度）
        aspect_rad = np.arctan2(dz_dy, -dz_dx)

        # 转换为0-360度（北为0度）
        aspect_deg = np.degrees(aspect_rad)
        aspect_deg = (aspect_deg + 360) % 360

        return aspect_deg

    def calculate_curvature(self):
        """计算曲率（基于Zevenbergen & Thorne算法）"""
        print("计算曲率...")

        # 计算二阶导数
        kernel_xx = np.array([[0, 0, 0],
                              [1, -2, 1],
                              [0, 0, 0]]) / (self.cell_size ** 2)

        kernel_yy = np.array([[0, 1, 0],
                              [0, -2, 0],
                              [0, 1, 0]]) / (self.cell_size ** 2)

        kernel_xy = np.array([[1, 0, -1],
                              [0, 0, 0],
                              [-1, 0, 1]]) / (4 * self.cell_size ** 2)

        dxx = ndimage.convolve(self.dem, kernel_xx, mode='constant', cval=0)
        dyy = ndimage.convolve(self.dem, kernel_yy, mode='constant', cval=0)
        dxy = ndimage.convolve(self.dem, kernel_xy, mode='constant', cval=0)

        # 坡度计算
        slope, dz_dx, dz_dy = self.calculate_slope()
        slope_rad = np.radians(slope)

        # 剖面曲率（沿最大坡度方向的曲率）
        profile_curvature = -(dxx * dz_dx ** 2 + 2 * dxy * dz_dx * dz_dy + dyy * dz_dy ** 2)
        profile_curvature /= (dz_dx ** 2 + dz_dy ** 2 + 1e-10)

        # 平面曲率（垂直于最大坡度方向的曲率）
        planform_curvature = -(dxx * dz_dy ** 2 - 2 * dxy * dz_dx * dz_dy + dyy * dz_dx ** 2)
        planform_curvature /= (dz_dx ** 2 + dz_dy ** 2 + 1e-10) * np.sqrt(dz_dx ** 2 + dz_dy ** 2 + 1)

        # 总曲率
        total_curvature = -2 * (dxx + dyy)

        return {
            'profile': profile_curvature,  # 剖面曲率（影响水流速度）
            'planform': planform_curvature,  # 平面曲率（影响水流汇聚）
            'total': total_curvature,  # 总曲率
            'dxx': dxx,
            'dyy': dyy,
            'dxy': dxy
        }

    def detect_ridges_d8(self):
        """使用D8算法检测山脊线（标准水文分析）"""
        print("使用D8算法检测山脊...")

        height, width = self.dem.shape
        ridges = np.zeros((height, width), dtype=bool)

        # D8方向编码
        d8_directions = [
            (0, 1),  # 0: 东
            (-1, 1),  # 1: 东北
            (-1, 0),  # 2: 北
            (-1, -1),  # 3: 西北
            (0, -1),  # 4: 西
            (1, -1),  # 5: 西南
            (1, 0),  # 6: 南
            (1, 1)  # 7: 东南
        ]

        # 计算流向
        flow_direction = np.zeros((height, width), dtype=int)

        for i in range(1, height - 1):
            for j in range(1, width - 1):
                min_elev = self.dem[i, j]
                dir_idx = -1

                # 查找最陡下降方向
                for idx, (di, dj) in enumerate(d8_directions):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        if self.dem[ni, nj] < min_elev:
                            min_elev = self.dem[ni, nj]
                            dir_idx = idx

                flow_direction[i, j] = dir_idx if dir_idx != -1 else 0

        # 检测山脊（水流分水岭）
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                # 统计流向当前像元的数量
                flow_to_cell = 0
                for di, dj in d8_directions:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        fd = flow_direction[ni, nj]
                        if fd != -1:
                            target_i = ni + d8_directions[fd][0]
                            target_j = nj + d8_directions[fd][1]
                            if target_i == i and target_j == j:
                                flow_to_cell += 1

                # 山脊：没有水流流入，但有多个方向流出
                outflows = 0
                for di, dj in d8_directions:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        if self.dem[ni, nj] < self.dem[i, j]:
                            outflows += 1

                ridges[i, j] = (flow_to_cell == 0 and outflows >= 2)

        self.ridges = ridges
        return ridges

    def detect_valleys_d8(self):
        """使用D8算法检测山谷线"""
        print("使用D8算法检测山谷...")

        height, width = self.dem.shape
        valleys = np.zeros((height, width), dtype=bool)

        # 计算水流积累
        flow_accumulation = self.calculate_flow_accumulation()

        # 曲率分析
        curvature = self.calculate_curvature()
        profile_curv = curvature['profile']

        # 结合多个指标
        flow_threshold = np.percentile(flow_accumulation, 75)

        for i in range(height):
            for j in range(width):
                # 山谷特征：高水流积累、正剖面曲率（凹形）
                is_valley = (
                        flow_accumulation[i, j] > flow_threshold and
                        profile_curv[i, j] > 0.01  # 凹形
                )

                # 确保是局部低点
                if is_valley and i > 0 and j > 0 and i < height - 1 and j < width - 1:
                    window = self.dem[i - 1:i + 2, j - 1:j + 2]
                    if self.dem[i, j] > np.min(window) * 1.05:
                        is_valley = False

                valleys[i, j] = is_valley

        # 形态学处理，连接断开的山谷线
        valleys = ndimage.binary_dilation(valleys, structure=np.ones((3, 3)))
        valleys = ndimage.binary_erosion(valleys, structure=np.ones((2, 2)))

        self.valleys = valleys
        return valleys

    def calculate_flow_accumulation(self):
        """计算水流积累量（D8算法）"""
        print("计算水流积累...")

        height, width = self.dem.shape
        flow_accum = np.ones((height, width), dtype=np.float32)

        # 首先计算流向（简化版）
        flow_direction = self._calculate_d8_flow_direction()

        # 计算每个像元的贡献
        for i in range(height):
            for j in range(width):
                current_i, current_j = i, j
                path = []

                # 沿着流向追踪
                while True:
                    fd = flow_direction[current_i, current_j]
                    if fd == -1:
                        break

                    di, dj = self._d8_index_to_delta(fd)
                    next_i, next_j = current_i + di, current_j + dj

                    if (0 <= next_i < height and 0 <= next_j < width and
                            next_i != current_i and next_j != current_j):
                        path.append((next_i, next_j))
                        current_i, current_j = next_i, next_j
                    else:
                        break

        # 累积贡献
        for i, j in path:
            flow_accum[i, j] += 1

        return flow_accum

    def _calculate_d8_flow_direction(self):
        """计算D8流向"""
        height, width = self.dem.shape
        flow_dir = np.full((height, width), -1, dtype=int)

        d8_deltas = [(-1, 0), (-1, 1), (0, 1), (1, 1),
                     (1, 0), (1, -1), (0, -1), (-1, -1)]

        for i in range(1, height - 1):
            for j in range(1, width - 1):
                max_drop = 0
                best_dir = -1

                for dir_idx, (di, dj) in enumerate(d8_deltas):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        drop = self.dem[i, j] - self.dem[ni, nj]
                        if drop > max_drop:
                            max_drop = drop
                            best_dir = dir_idx

                flow_dir[i, j] = best_dir

        return flow_dir

    def _d8_index_to_delta(self, index):
        """将D8索引转换为行列增量"""
        d8_deltas = [(-1, 0), (-1, 1), (0, 1), (1, 1),
                     (1, 0), (1, -1), (0, -1), (-1, -1)]
        return d8_deltas[index] if 0 <= index < 8 else (0, 0)

    def detect_ridges_curvature(self, threshold=0.001):
        """基于曲率检测山脊"""
        print("基于曲率检测山脊...")

        curvature = self.calculate_curvature()
        profile_curv = curvature['profile']
        planform_curv = curvature['planform']

        # 山脊特征：负剖面曲率（凸形），高平面曲率
        ridges = (profile_curv < -threshold) & (np.abs(planform_curv) > threshold)

        # 确保是局部高点
        local_max = self._find_local_extrema('max', window_size=5)
        ridges = ridges & local_max

        self.ridges = ridges
        return ridges

    def detect_valleys_curvature(self, threshold=0.001):
        """基于曲率检测山谷"""
        print("基于曲率检测山谷...")

        curvature = self.calculate_curvature()
        profile_curv = curvature['profile']

        # 山谷特征：正剖面曲率（凹形）
        valleys = profile_curv > threshold

        # 确保是局部低点
        local_min = self._find_local_extrema('min', window_size=5)
        valleys = valleys & local_min

        # 结合水流积累
        flow_acc = self.calculate_flow_accumulation()
        flow_threshold = np.percentile(flow_acc, 70)
        valleys = valleys & (flow_acc > flow_threshold)

        self.valleys = valleys
        return valleys

    def _find_local_extrema(self, extremum_type='max', window_size=3):
        """查找局部极值"""
        height, width = self.dem.shape
        extrema = np.ones((height, width), dtype=bool)
        offset = window_size // 2

        for i in range(offset, height - offset):
            for j in range(offset, width - offset):
                window = self.dem[i - offset:i + offset + 1, j - offset:j + offset + 1]

                if extremum_type == 'max':
                    if self.dem[i, j] < np.max(window) * 0.99:
                        extrema[i, j] = False
                else:  # 'min'
                    if self.dem[i, j] > np.min(window) * 1.01:
                        extrema[i, j] = False

        return extrema

    def calculate_tpi(self, radius=10):
        """计算地形位置指数（Topographic Position Index）"""
        print(f"计算地形位置指数（半径={radius}）...")

        from scipy.ndimage import uniform_filter

        # 计算局部平均高程
        local_mean = uniform_filter(self.dem, size=radius * 2 + 1)

        # 地形位置指数：当前高程与局部平均高程的差值
        tpi = self.dem - local_mean

        return tpi

    def detect_ridges_tpi(self, tpi_threshold=0.5):
        """基于TPI检测山脊"""
        tpi = self.calculate_tpi(radius=10)

        # 山脊：TPI值较高
        ridges = tpi > (np.std(tpi) * tpi_threshold)

        # 结合坡度，确保不是陡坡边缘
        slope, _, _ = self.calculate_slope()
        ridges = ridges & (slope < 45)  # 排除过陡的区域

        return ridges

    def visualize_results(self, save_path=None):
        """可视化分析结果"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # DEM高程图
        ax = axes[0, 0]
        im1 = ax.imshow(self.dem, cmap='terrain', aspect='auto')
        ax.set_title('DEM高程图')
        ax.set_xlabel('列')
        ax.set_ylabel('行')
        plt.colorbar(im1, ax=ax, label='高程 (m)')

        # 坡度图
        slope, _, _ = self.calculate_slope()
        ax = axes[0, 1]
        im2 = ax.imshow(slope, cmap='YlOrRd', aspect='auto', vmin=0, vmax=45)
        ax.set_title('坡度图')
        ax.set_xlabel('列')
        ax.set_ylabel('行')
        plt.colorbar(im2, ax=ax, label='坡度 (°)')

        # 坡向图
        aspect = self.calculate_aspect()
        ax = axes[0, 2]
        im3 = ax.imshow(aspect, cmap='hsv', aspect='auto', vmin=0, vmax=360)
        ax.set_title('坡向图')
        ax.set_xlabel('列')
        ax.set_ylabel('行')
        plt.colorbar(im3, ax=ax, label='坡向 (°)')

        # 曲率图
        curvature = self.calculate_curvature()
        ax = axes[1, 0]
        im4 = ax.imshow(curvature['profile'], cmap='coolwarm',
                        aspect='auto', vmin=-0.1, vmax=0.1)
        ax.set_title('剖面曲率')
        ax.set_xlabel('列')
        ax.set_ylabel('行')
        plt.colorbar(im4, ax=ax, label='曲率 (1/m)')

        # 山脊检测结果
        ax = axes[1, 1]
        ax.imshow(self.dem, cmap='terrain', alpha=0.7, aspect='auto')
        if self.ridges is not None:
            ridges_y, ridges_x = np.where(self.ridges)
            ax.scatter(ridges_x, ridges_y, c='red', s=1, alpha=0.6, label='山脊')
        ax.set_title('山脊检测结果')
        ax.set_xlabel('列')
        ax.set_ylabel('行')
        ax.legend()

        # 山谷检测结果
        ax = axes[1, 2]
        ax.imshow(self.dem, cmap='terrain', alpha=0.7, aspect='auto')
        if self.valleys is not None:
            valleys_y, valleys_x = np.where(self.valleys)
            ax.scatter(valleys_x, valleys_y, c='blue', s=1, alpha=0.6, label='山谷')
        ax.set_title('山谷检测结果')
        ax.set_xlabel('列')
        ax.set_ylabel('行')
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"结果已保存到: {save_path}")

        plt.show()
        return fig

    def export_results(self, output_dir='./results/'):
        """导出分析结果"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        # 导出DEM
        np.save(f'{output_dir}/dem.npy', self.dem)

        # 导出山脊和山谷
        if self.ridges is not None:
            np.save(f'{output_dir}/ridges.npy', self.ridges)
        if self.valleys is not None:
            np.save(f'{output_dir}/valleys.npy', self.valleys)

        # 导出其他地形参数
        slope, _, _ = self.calculate_slope()
        np.save(f'{output_dir}/slope.npy', slope)

        curvature = self.calculate_curvature()
        np.save(f'{output_dir}/curvature_profile.npy', curvature['profile'])

        print(f"分析结果已导出到: {output_dir}")


# 使用示例（真实DEM数据处理）
def process_real_dem():
    """处理真实DEM数据的示例"""
    print("=== DEM地形分析系统 ===")

    # 方法1：使用模拟数据（如果没有真实DEM数据）
    print("\n1. 使用模拟DEM数据...")

    # 创建模拟山地地形
    x = np.linspace(-3, 3, 200)
    y = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(x, y)

    # 生成多个山峰和山谷
    Z = (np.exp(-(X ** 2 + Y ** 2)) * 1000 +  # 主峰
         np.exp(-((X - 1.5) ** 2 + (Y - 1.5) ** 2) / 0.5) * 500 +  # 副峰
         np.exp(-((X + 1.5) ** 2 + (Y + 1.5) ** 2) / 0.5) * 500 -  # 另一个副峰
         np.exp(-((X - 1.5) ** 2 + (Y + 1.5) ** 2) / 1.0) * 300 +  # 山谷
         np.exp(-((X + 1.5) ** 2 + (Y - 1.5) ** 2) / 1.0) * 300 +
         np.random.randn(200, 200) * 20)  # 随机噪声

    Z = Z - Z.min() + 500  # 调整高程范围

    # 创建分析器
    analyzer = DEMAnalyzer(dem_data=Z, cell_size=30.0)  # 假设像元大小为30米

    # 预处理
    analyzer.preprocess_dem(fill_nodata=True, smooth=True)

    # 使用多种方法检测
    print("\n2. 检测地形特征...")

    # 方法A：基于曲率的方法
    ridges_curv = analyzer.detect_ridges_curvature(threshold=0.0005)
    valleys_curv = analyzer.detect_valleys_curvature(threshold=0.0005)

    # 方法B：基于D8算法的方法
    ridges_d8 = analyzer.detect_ridges_d8()
    valleys_d8 = analyzer.detect_valleys_d8()

    # 方法C：基于TPI的方法
    ridges_tpi = analyzer.detect_ridges_tpi(tpi_threshold=0.3)

    # 综合结果
    analyzer.ridges = ridges_curv | ridges_d8 | ridges_tpi
    analyzer.valleys = valleys_curv | valleys_d8

    # 统计分析
    print("\n3. 统计分析...")
    print(f"DEM尺寸: {analyzer.width} × {analyzer.height}")
    print(f"高程范围: {analyzer.dem.min():.1f} - {analyzer.dem.max():.1f} 米")
    print(f"平均高程: {analyzer.dem.mean():.1f} 米")
    print(
        f"山脊像元数: {np.sum(analyzer.ridges)} ({np.sum(analyzer.ridges) / (analyzer.width * analyzer.height) * 100:.2f}%)")
    print(
        f"山谷像元数: {np.sum(analyzer.valleys)} ({np.sum(analyzer.valleys) / (analyzer.width * analyzer.height) * 100:.2f}%)")

    # 可视化
    print("\n4. 生成可视化结果...")
    analyzer.visualize_results(save_path='dem_analysis_results.png')

    # 导出结果
    analyzer.export_results('./dem_analysis_output/')

    print("\n分析完成！")


# 从文件加载真实DEM数据的示例
def process_dem_from_file(dem_file_path):
    """从文件加载并处理DEM数据"""
    print(f"处理DEM文件: {dem_file_path}")

    try:
        # 加载DEM文件
        analyzer = DEMAnalyzer(dem_path=dem_file_path)

        # 预处理
        analyzer.preprocess_dem(fill_nodata=True, smooth=True)

        # 检测山脊和山谷
        analyzer.detect_ridges_curvature()
        analyzer.detect_valleys_curvature()

        # 可视化
        analyzer.visualize_results()

        return analyzer

    except Exception as e:
        print(f"处理DEM文件时出错: {e}")
        return None


if __name__ == "__main__":
    # 运行示例
    # process_real_dem()

    # 如果要处理真实的DEM文件，取消下面的注释并指定文件路径
    dem_file = os.path.join(SCRIPT_DIR, "data", "dem.asc")  # 或 .asc, .hgt 等格式
    if not os.path.exists(dem_file):
        # 仓库未随附示例 DEM 时，自动合成一幅 200×200 演示 DEM（GTiff）
        dem_file = ensure_demo_dem(os.path.join(SCRIPT_DIR, "demo_dem.tif"))
    process_dem_from_file(dem_file)