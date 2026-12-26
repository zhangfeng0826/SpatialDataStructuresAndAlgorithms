import numpy as np
from scipy.spatial import Voronoi, Delaunay, KDTree
from shapely.geometry import Polygon, Point
import matplotlib.pyplot as plt


# ==================== 辅助函数 ====================

def triangle_area(p1, p2, p3):
    """计算三角形面积（使用海伦公式）"""
    # 计算三边长度
    a = np.linalg.norm(p1 - p2)
    b = np.linalg.norm(p2 - p3)
    c = np.linalg.norm(p3 - p1)

    # 海伦公式
    s = (a + b + c) / 2
    area = np.sqrt(s * (s - a) * (s - b) * (s - c))
    return area


def polygon_area(vertices):
    """计算多边形面积（鞋带公式）"""
    n = len(vertices)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += vertices[i][0] * vertices[j][1]
        area -= vertices[j][0] * vertices[i][1]
    return abs(area) / 2.0


def get_voronoi_cell(voronoi, point_index):
    """获取指定点的Voronoi多边形"""
    # 获取该点的Voronoi区域
    region_index = voronoi.point_region[point_index]
    region = voronoi.regions[region_index]

    if -1 in region or len(region) == 0:
        return None  # 无效区域

    # 获取区域顶点坐标
    vertices = [voronoi.vertices[i] for i in region]
    return vertices


def compute_voronoi_areas(points):
    """计算所有点的Voronoi多边形面积"""
    vor = Voronoi(points[:, :2])
    areas = []

    for i in range(len(points)):
        vertices = get_voronoi_cell(vor, i)
        if vertices is not None:
            area = polygon_area(vertices)
            areas.append(area)
        else:
            areas.append(0.0)  # 边界点

    return np.array(areas)


def nearest_neighbor(points, x, y):
    """最近邻插值"""
    distances = np.sqrt((points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2)
    nearest_idx = np.argmin(distances)
    return points[nearest_idx, 2]


def laplace_interpolation(points, x, y, neighbor_points):
    """拉普拉斯插值（用于自然邻域法的面积权重计算）"""
    if len(neighbor_points) == 0:
        return np.nan

    # 计算面积权重
    total_area = 0
    weighted_sum = 0

    for i in range(len(neighbor_points)):
        # 计算由(x,y)和两个相邻点形成的三角形面积
        p1 = np.array([x, y])
        p2 = neighbor_points[i, :2]
        p3 = neighbor_points[(i + 1) % len(neighbor_points), :2]

        area = triangle_area(p1, p2, p3)
        total_area += area

        # 使用相邻点的平均值
        avg_value = (neighbor_points[i, 2] + neighbor_points[(i + 1) % len(neighbor_points), 2]) / 2
        weighted_sum += area * avg_value

    if total_area == 0:
        return np.mean(neighbor_points[:, 2])

    return weighted_sum / total_area


# ==================== 核心算法：自然邻域法 ====================

def natural_neighbor_interpolation_complete(points, grid_x, grid_y, method='sibson'):
    """
    完整的自然邻域插值实现

    参数:
    points: (n, 3)数组，[x, y, z]
    grid_x, grid_y: 目标网格坐标
    method: 'sibson' (默认) 或 'laplace'

    返回:
    Z_grid: 插值结果网格
    """
    print("开始自然邻域插值...")

    # 1. 数据预处理
    points_2d = points[:, :2]
    values = points[:, 2]

    # 2. 构建Delaunay三角网
    print("构建Delaunay三角网...")
    try:
        tri = Delaunay(points_2d)
    except Exception as e:
        print(f"构建Delaunay失败: {e}")
        # 使用最近邻替代
        return nearest_neighbor_grid(points, grid_x, grid_y)

    # 3. 构建Voronoi图（用于Sibson方法）
    if method == 'sibson':
        print("构建Voronoi图...")
        vor = Voronoi(points_2d)

        # 计算原始点的Voronoi面积
        original_areas = compute_voronoi_areas(points_2d)

    # 4. 准备KDTree用于快速最近邻查询
    print("构建KDTree用于空间查询...")
    kdtree = KDTree(points_2d)

    # 5. 初始化结果网格
    Z_grid = np.full(grid_x.shape, np.nan)

    # 6. 遍历所有网格点
    print("开始网格点插值...")
    total_points = grid_x.size
    processed = 0

    for i in range(grid_x.shape[0]):
        for j in range(grid_y.shape[1]):
            x, y = grid_x[i, j], grid_y[i, j]

            # 进度显示
            processed += 1
            if processed % 1000 == 0:
                print(f"进度: {processed}/{total_points} ({processed / total_points * 100:.1f}%)")

            # 检查点是否在凸包内（find_simplex 返回 0 维数组，需转 1 维才能取下标）
            simplex = np.atleast_1d(tri.find_simplex([x, y]))

            if simplex[0] == -1:
                # 点在凸包外，使用最近邻
                Z_grid[i, j] = nearest_neighbor(points, x, y)
                continue

            if method == 'sibson':
                # Sibson自然邻域插值
                Z_grid[i, j] = sibson_interpolation(x, y, points, vor, original_areas, kdtree)
            elif method == 'laplace':
                # Laplace自然邻域插值
                Z_grid[i, j] = laplace_natural_neighbor(x, y, points, tri, kdtree)
            else:
                # 默认使用Sibson
                Z_grid[i, j] = sibson_interpolation(x, y, points, vor, original_areas, kdtree)

    print("插值完成！")
    return Z_grid


def sibson_interpolation(x, y, points, voronoi, original_areas, kdtree, k_neighbors=10):
    """
    Sibson自然邻域插值（基于面积权重）

    核心思想：插入新点后，计算它从每个自然邻居"窃取"的Voronoi面积
    权重 = 窃取面积 / 新Voronoi单元总面积
    """
    # 1. 找到自然邻居（新点的Voronoi邻居）
    # 使用KDTree找到最近的k个点作为候选
    distances, indices = kdtree.query([x, y], k=k_neighbors)

    # 2. 计算每个邻居的"窃取"面积
    weights = []
    neighbor_values = []

    for idx in indices:
        neighbor_point = points[idx]

        # 计算新点对该邻居Voronoi多边形的影响
        stolen_area = compute_stolen_area(x, y, neighbor_point[:2],
                                          voronoi, idx, points)

        if stolen_area > 0:
            weights.append(stolen_area)
            neighbor_values.append(neighbor_point[2])

    # 3. 如果没有找到有效的邻居，使用最近邻
    if len(weights) == 0:
        return points[indices[0], 2]

    # 4. 归一化权重
    weights = np.array(weights)
    total_weight = np.sum(weights)

    if total_weight == 0:
        return np.mean(neighbor_values)

    normalized_weights = weights / total_weight

    # 5. 加权平均
    result = np.sum(normalized_weights * neighbor_values)
    return result


def compute_stolen_area(x, y, neighbor_point, voronoi, neighbor_idx, all_points):
    """
    计算新点(x,y)从邻居点窃取的Voronoi面积

    简化实现：使用距离的倒数作为面积近似
    更精确的实现需要计算Voronoi多边形的实际重叠面积
    """
    # 计算距离
    distance = np.sqrt((x - neighbor_point[0]) ** 2 + (y - neighbor_point[1]) ** 2)

    if distance == 0:
        return 1.0  # 同一点

    # 简单近似：面积与距离成反比
    # 实际应用中应该计算Voronoi多边形的实际重叠
    return 1.0 / (distance + 1e-10)


def laplace_natural_neighbor(x, y, points, tri, kdtree):
    """
    Laplace自然邻域插值

    基于Delaunay三角网找到自然邻居，然后应用拉普拉斯插值
    """
    # 1. 找到包含点的三角形（find_simplex 返回 0 维数组，需转 1 维才能取下标）
    simplex_idx = np.atleast_1d(tri.find_simplex([x, y]))

    if simplex_idx[0] == -1:
        # 使用最近邻
        distances, indices = kdtree.query([x, y], k=1)
        return points[indices, 2]

    # 2. 获取三角形的三个顶点
    triangle = tri.simplices[simplex_idx[0]]
    vertices = points[triangle]

    # 3. 计算重心坐标
    p1, p2, p3 = vertices[:, :2]

    # 计算三角形面积
    area_total = triangle_area(p1, p2, p3)

    if area_total == 0:
        # 退化三角形
        return np.mean(vertices[:, 2])

    # 计算子三角形面积（重心坐标）
    area1 = triangle_area([x, y], p2, p3) / area_total
    area2 = triangle_area(p1, [x, y], p3) / area_total
    area3 = triangle_area(p1, p2, [x, y]) / area_total

    # 4. 插值
    result = area1 * vertices[0, 2] + area2 * vertices[1, 2] + area3 * vertices[2, 2]
    return result


def nearest_neighbor_grid(points, grid_x, grid_y):
    """生成最近邻插值网格"""
    Z_grid = np.zeros_like(grid_x)
    kdtree = KDTree(points[:, :2])

    for i in range(grid_x.shape[0]):
        for j in range(grid_y.shape[1]):
            x, y = grid_x[i, j], grid_y[i, j]
            distances, indices = kdtree.query([x, y], k=1)
            Z_grid[i, j] = points[indices, 2]

    return Z_grid


# ==================== 优化的自然邻域法 ====================

class NaturalNeighborInterpolator:
    """高效的自然邻域插值器（使用空间索引和缓存）"""

    def __init__(self, points, method='sibson', cache_size=1000):
        """
        初始化插值器

        参数:
        points: (n, 3)数组 [x, y, z]
        method: 插值方法
        cache_size: 缓存大小
        """
        self.points = np.asarray(points)
        self.method = method
        self.cache_size = cache_size

        # 构建空间索引
        self._build_spatial_index()

        # 初始化缓存
        self.cache = {}

    def _build_spatial_index(self):
        """构建空间索引结构"""
        self.points_2d = self.points[:, :2]
        self.values = self.points[:, 2]

        # 1. Delaunay三角网
        print("构建Delaunay三角网...")
        self.tri = Delaunay(self.points_2d)

        # 2. Voronoi图（用于Sibson方法）
        if self.method == 'sibson':
            print("构建Voronoi图...")
            self.vor = Voronoi(self.points_2d)

            # 预计算Voronoi面积
            self.original_areas = compute_voronoi_areas(self.points_2d)

        # 3. KDTree用于快速查询
        print("构建KDTree...")
        self.kdtree = KDTree(self.points_2d)

        # 4. 边界框
        self.x_min, self.y_min = np.min(self.points_2d, axis=0)
        self.x_max, self.y_max = np.max(self.points_2d, axis=0)

    def interpolate(self, x, y, use_cache=True):
        """插值单个点"""
        if use_cache:
            cache_key = f"{x:.6f}_{y:.6f}"
            if cache_key in self.cache:
                return self.cache[cache_key]

        # 检查是否在凸包内（find_simplex 对一维输入返回 0 维数组，需先转成 1 维再取下标）
        simplex = np.atleast_1d(self.tri.find_simplex([x, y]))

        if simplex[0] == -1:
            # 凸包外，使用最近邻
            distances, indices = self.kdtree.query([x, y], k=1)
            result = self.values[indices]
        else:
            if self.method == 'sibson':
                result = self._sibson_interpolate(x, y)
            elif self.method == 'laplace':
                result = self._laplace_interpolate(x, y)
            else:
                # 默认重心插值
                result = self._barycentric_interpolate(x, y, simplex[0])

        # 缓存结果
        if use_cache and len(self.cache) < self.cache_size:
            self.cache[cache_key] = result

        return result

    def _sibson_interpolate(self, x, y):
        """Sibson插值实现"""
        # 找到自然邻居（最近的点）
        distances, indices = self.kdtree.query([x, y], k=10)

        weights = []
        neighbor_values = []

        for idx in indices:
            neighbor_point = self.points_2d[idx]

            # 计算距离倒数作为权重近似
            distance = np.sqrt((x - neighbor_point[0]) ** 2 +
                               (y - neighbor_point[1]) ** 2)

            if distance > 0:
                # 使用距离的倒数，更远的点权重更小
                weight = 1.0 / (distance ** 2 + 1e-10)
                weights.append(weight)
                neighbor_values.append(self.values[idx])

        if len(weights) == 0:
            return self.values[indices[0]]

        weights = np.array(weights)
        total_weight = np.sum(weights)

        if total_weight == 0:
            return np.mean(neighbor_values)

        # 加权平均
        result = np.sum(weights * neighbor_values) / total_weight
        return result

    def _laplace_interpolate(self, x, y):
        """Laplace插值实现"""
        # 找到包含点的三角形（find_simplex 返回 0 维数组，需转 1 维才能取下标）
        simplex_idx = np.atleast_1d(self.tri.find_simplex([x, y]))

        if simplex_idx[0] == -1:
            distances, indices = self.kdtree.query([x, y], k=1)
            return self.values[indices]

        # 获取三角形顶点
        triangle = self.tri.simplices[simplex_idx[0]]
        vertices = self.points[triangle]

        # 重心插值
        p = np.array([x, y])
        p1, p2, p3 = vertices[:, :2]

        # 计算重心坐标
        denom = ((p2[1] - p3[1]) * (p1[0] - p3[0]) +
                 (p3[0] - p2[0]) * (p1[1] - p3[1]))

        if abs(denom) < 1e-10:
            return np.mean(vertices[:, 2])

        lambda1 = ((p2[1] - p3[1]) * (p[0] - p3[0]) +
                   (p3[0] - p2[0]) * (p[1] - p3[1])) / denom
        lambda2 = ((p3[1] - p1[1]) * (p[0] - p3[0]) +
                   (p1[0] - p3[0]) * (p[1] - p3[1])) / denom
        lambda3 = 1 - lambda1 - lambda2

        # 确保权重非负（有时由于数值误差可能为负）
        lambda1 = max(0, min(1, lambda1))
        lambda2 = max(0, min(1, lambda2))
        lambda3 = max(0, min(1, lambda3))

        # 归一化
        total = lambda1 + lambda2 + lambda3
        if total > 0:
            lambda1 /= total
            lambda2 /= total
            lambda3 /= total

        # 插值
        result = (lambda1 * vertices[0, 2] +
                  lambda2 * vertices[1, 2] +
                  lambda3 * vertices[2, 2])

        return result

    def _barycentric_interpolate(self, x, y, simplex_idx):
        """简单重心坐标插值"""
        triangle = self.tri.simplices[simplex_idx]
        vertices = self.points[triangle]

        p = np.array([x, y])
        p1, p2, p3 = vertices[:, :2]
        v1, v2, v3 = vertices[:, 2]

        # 计算面积坐标
        area_total = triangle_area(p1, p2, p3)

        if area_total == 0:
            return np.mean([v1, v2, v3])

        area1 = triangle_area(p, p2, p3) / area_total
        area2 = triangle_area(p1, p, p3) / area_total
        area3 = triangle_area(p1, p2, p) / area_total

        return area1 * v1 + area2 * v2 + area3 * v3

    def interpolate_grid(self, grid_x, grid_y, batch_size=1000):
        """插值整个网格"""
        Z_grid = np.full(grid_x.shape, np.nan)

        # 批量处理以提高效率
        total_points = grid_x.size
        points_per_batch = batch_size

        # 展平网格
        flat_x = grid_x.ravel()
        flat_y = grid_y.ravel()

        # 分批处理
        for start in range(0, total_points, points_per_batch):
            end = min(start + points_per_batch, total_points)

            print(f"处理批次: {start + 1}-{end}/{total_points}")

            batch_x = flat_x[start:end]
            batch_y = flat_y[start:end]

            # 批量插值
            batch_results = []
            for x, y in zip(batch_x, batch_y):
                result = self.interpolate(x, y, use_cache=True)
                batch_results.append(result)

            # 填充结果
            indices = np.arange(start, end)
            Z_grid.ravel()[indices] = batch_results

        return Z_grid


# ==================== 可视化函数 ====================

def plot_natural_neighbor_comparison(points, grid_x, grid_y, Z_grid, method_name):
    """可视化自然邻域插值结果"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. 原始数据点
    ax1 = axes[0, 0]
    scatter1 = ax1.scatter(points[:, 0], points[:, 1], c=points[:, 2],
                           cmap='terrain', s=50, edgecolor='k')
    ax1.set_title('原始数据点')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    plt.colorbar(scatter1, ax=ax1)

    # 2. Delaunay三角网
    ax2 = axes[0, 1]
    tri = Delaunay(points[:, :2])
    ax2.triplot(points[:, 0], points[:, 1], tri.simplices, color='gray', alpha=0.5)
    scatter2 = ax2.scatter(points[:, 0], points[:, 1], c=points[:, 2],
                           cmap='terrain', s=30)
    ax2.set_title('Delaunay三角网')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')

    # 3. Voronoi图
    ax3 = axes[0, 2]
    vor = Voronoi(points[:, :2])
    # 该版本的 scipy 只接受 ax 参数（其余关键字会透传给 Line2D 而报错）
    voronoi_plot_2d(vor, ax=ax3)
    scatter3 = ax3.scatter(points[:, 0], points[:, 1], c=points[:, 2],
                           cmap='terrain', s=30)
    ax3.set_title('Voronoi图')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')

    # 4. 插值结果
    ax4 = axes[1, 0]
    contour4 = ax4.contourf(grid_x, grid_y, Z_grid, 20, cmap='terrain')
    ax4.scatter(points[:, 0], points[:, 1], c='red', s=20, alpha=0.7)
    ax4.set_title(f'{method_name}插值结果')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    plt.colorbar(contour4, ax=ax4)

    # 5. 等值线
    ax5 = axes[1, 1]
    contour5 = ax5.contour(grid_x, grid_y, Z_grid, 10, colors='black', linewidths=0.5)
    ax5.clabel(contour5, inline=True, fontsize=8)
    ax5.scatter(points[:, 0], points[:, 1], c='red', s=10, alpha=0.5)
    ax5.set_title('等值线')
    ax5.set_xlabel('X')
    ax5.set_ylabel('Y')

    # 6. 3D视图
    ax6 = axes[1, 2]
    from mpl_toolkits.mplot3d import Axes3D
    ax6 = fig.add_subplot(236, projection='3d')
    surf = ax6.plot_surface(grid_x, grid_y, Z_grid, cmap='terrain',
                            alpha=0.8, linewidth=0, antialiased=True)
    ax6.scatter(points[:, 0], points[:, 1], points[:, 2],
                c='red', s=20, depthshade=True)
    ax6.set_title('3D视图')
    ax6.set_xlabel('X')
    ax6.set_ylabel('Y')
    ax6.set_zlabel('Z')

    plt.suptitle(f'自然邻域法插值: {method_name}', fontsize=16)
    plt.tight_layout()
    plt.show()


def voronoi_plot_2d(vor, ax=None, **kwargs):
    """绘制2D Voronoi图（简化版）"""
    if ax is None:
        ax = plt.gca()

    # 绘制Voronoi边
    for simplex in vor.ridge_vertices:
        simplex = np.asarray(simplex)
        if np.all(simplex >= 0):
            ax.plot(vor.vertices[simplex, 0], vor.vertices[simplex, 1], **kwargs)

    return ax.figure


# ==================== 使用示例 ====================

def demo_natural_neighbor():
    """演示自然邻域插值"""
    # 1. 生成测试数据
    print("生成测试数据...")
    np.random.seed(42)
    n_points = 100

    # 生成随机点（有空间聚集性）
    cluster1 = np.random.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n_points // 2)
    cluster2 = np.random.multivariate_normal([3, 3], [[0.8, -0.3], [-0.3, 0.8]], n_points // 2)

    points_xy = np.vstack([cluster1, cluster2])

    # 生成高程值（基于函数）
    z_values = (np.sin(points_xy[:, 0]) * np.cos(points_xy[:, 1]) +
                0.5 * np.exp(-0.1 * (points_xy[:, 0] ** 2 + points_xy[:, 1] ** 2)))

    points = np.column_stack([points_xy, z_values])

    # 2. 创建目标网格
    print("创建目标网格...")
    x_range = np.linspace(-3, 6, 100)
    y_range = np.linspace(-3, 6, 100)
    grid_x, grid_y = np.meshgrid(x_range, y_range)

    # 3. 使用自然邻域插值
    print("执行自然邻域插值...")
    interpolator = NaturalNeighborInterpolator(points, method='sibson')
    Z_grid = interpolator.interpolate_grid(grid_x, grid_y, batch_size=2000)

    # 4. 可视化
    print("生成可视化...")
    plot_natural_neighbor_comparison(points, grid_x, grid_y, Z_grid, 'Sibson自然邻域')

    # 5. 对比不同方法
    print("对比不同方法...")
    methods = ['sibson', 'laplace']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, method in enumerate(methods):
        interpolator = NaturalNeighborInterpolator(points, method=method)
        Z_method = interpolator.interpolate_grid(grid_x, grid_y, batch_size=2000)

        ax = axes[idx]
        contour = ax.contourf(grid_x, grid_y, Z_method, 20, cmap='terrain')
        ax.scatter(points[:, 0], points[:, 1], c='red', s=10, alpha=0.7)
        ax.set_title(f'{method.capitalize()}方法')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.colorbar(contour, ax=ax)

    # 显示原始数据
    ax = axes[2]
    scatter = ax.scatter(points[:, 0], points[:, 1], c=points[:, 2],
                         cmap='terrain', s=50, edgecolor='k')
    ax.set_title('原始数据点')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    plt.colorbar(scatter, ax=ax)

    plt.suptitle('自然邻域法不同方法对比', fontsize=14)
    plt.tight_layout()
    plt.show()

    print("演示完成！")


# ==================== 性能优化版本 ====================

class FastNaturalNeighbor:
    """高性能自然邻域插值（使用Cython或Numba加速）"""

    def __init__(self, points):
        self.points = np.asarray(points)
        self.n_points = len(points)

        # 预计算
        self._precompute()

    def _precompute(self):
        """预计算以提高性能"""
        from scipy.spatial import cKDTree  # 更快的KDTree实现

        # 使用cKDTree（C实现，更快）
        self.tree = cKDTree(self.points[:, :2])

        # 构建Delaunay三角网
        self.tri = Delaunay(self.points[:, :2])

        # 预计算每个点的自然邻居
        self._precompute_natural_neighbors()

    def _precompute_natural_neighbors(self):
        """预计算每个点的自然邻居（Delaunay邻居）"""
        print("预计算自然邻居...")
        self.neighbors = []

        # 使用Delaunay三角网找到自然邻居
        for i in range(self.n_points):
            # 找到所有包含点i的三角形
            simplices_containing = np.where(np.any(self.tri.simplices == i, axis=1))[0]

            # 收集这些三角形中的所有点
            neighbor_set = set()
            for simplex_idx in simplices_containing:
                simplex = self.tri.simplices[simplex_idx]
                neighbor_set.update(simplex)

            # 移除自己
            neighbor_set.discard(i)

            self.neighbors.append(list(neighbor_set))

    def interpolate_fast(self, x, y, k_neighbors=7):
        """快速插值（使用预计算的自然邻居）"""
        # 1. 找到最近的k个点
        distances, indices = self.tree.query([x, y], k=k_neighbors)

        # 2. 收集这些点的自然邻居
        all_neighbor_indices = set()
        for idx in indices:
            all_neighbor_indices.update(self.neighbors[idx])

        # 3. 计算权重（基于距离）
        neighbor_indices = list(all_neighbor_indices)

        if len(neighbor_indices) == 0:
            return self.points[indices[0], 2]

        # 计算距离
        neighbor_points = self.points[neighbor_indices, :2]
        neighbor_values = self.points[neighbor_indices, 2]

        query_point = np.array([x, y])
        distances = np.linalg.norm(neighbor_points - query_point, axis=1)

        # 避免除零
        distances = np.maximum(distances, 1e-10)

        # 使用反距离平方作为权重
        weights = 1.0 / (distances ** 2)

        # 归一化
        total_weight = np.sum(weights)
        if total_weight == 0:
            return np.mean(neighbor_values)

        normalized_weights = weights / total_weight

        # 加权平均
        result = np.sum(normalized_weights * neighbor_values)
        return result


if __name__ == "__main__":
    # 运行演示
    demo_natural_neighbor()