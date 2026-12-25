"""
基于 TIN（Delaunay 三角网）生成等高线
对应教材 7.x 节：由不规则三角网提取等值线

说明：
1. 输入是散点 (x, y, z)：先 Delaunay 构建 TIN，再对每个三角形按三条边与等高线水平求交、
   线性插值出交点，串接成线段后平滑，最后可视化全过程（含剖面图），入口为模块末尾的主程序。
2. 与 Chapter7/ContourGenerationAlgorithm/using_marching_squares_algorithm.py 不是同一算法：
   该文件处理规则格网 DEM，用 4 位状态查表和逐单元插值的 Marching Squares；本文件处理散点，
   没有格网也没有查找表。两者入口不同、可对照阅读，可借此对比 TIN 与格网两条技术路线。
3. 同目录下的 TINContourStepByStep.py 是同一套 TIN 等高线流程的分步演示版，代码结构一致，
   想看每一步的图与中间结果时用它。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from scipy.interpolate import splprep, splev
import matplotlib.patches as patches
from matplotlib.patches import Polygon
import warnings

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False



warnings.filterwarnings('ignore')


class TINContourGenerator:
    def __init__(self, points, elevations):
        """
        初始化TIN等高线生成器

        参数:
        points: (n,2)数组，点坐标
        elevations: (n,)数组，点高程
        """
        self.points = np.array(points)
        self.elevations = np.array(elevations)
        self.tri = None
        self.edges = []
        self.contours = {}

    def build_tin(self):
        """构建Delaunay三角网"""
        print("步骤1: 构建Delaunay三角网")
        self.tri = Delaunay(self.points)

        # 提取所有边
        self.edges = set()
        for simplex in self.tri.simplices:
            for i in range(3):
                edge = tuple(sorted([simplex[i], simplex[(i + 1) % 3]]))
                self.edges.add(edge)
        self.edges = list(self.edges)

        return self.tri

    def interpolate_contour_in_triangle(self, triangle, contour_value):
        """
        在单个三角形中插值等高线点

        参数:
        triangle: 三角形顶点索引
        contour_value: 等高线高程值

        返回:
        交点列表，每个交点表示为(边索引, 交点坐标)
        """
        intersections = []
        vertices = self.points[triangle]
        z_values = self.elevations[triangle]

        # 检查三角形的三条边
        for i in range(3):
            j = (i + 1) % 3
            z1, z2 = z_values[i], z_values[j]

            # 检查边是否与等高线相交
            if (z1 - contour_value) * (z2 - contour_value) < 0:
                # 线性插值计算交点
                t = (contour_value - z1) / (z2 - z1)
                point = vertices[i] + t * (vertices[j] - vertices[i])
                intersections.append((i, point))

        return intersections

    def generate_contours(self, contour_levels, smooth=True):
        """
        生成等高线

        参数:
        contour_levels: 等高线高程值列表
        smooth: 是否平滑等高线
        """
        print(f"步骤2: 生成等高线，高程值: {contour_levels}")

        # 为每个高程值生成等高线
        for level in contour_levels:
            self.contours[level] = []
            segment_points = []

            # 遍历所有三角形，收集等高线点
            for idx, simplex in enumerate(self.tri.simplices):
                intersections = self.interpolate_contour_in_triangle(simplex, level)

                if len(intersections) == 2:
                    # 三角形内有一条等高线段
                    p1 = intersections[0][1]
                    p2 = intersections[1][1]
                    segment_points.append([p1, p2])

            # 连接等高线段
            if segment_points:
                contours_at_level = self._connect_contour_segments(segment_points)

                # 平滑处理
                if smooth:
                    contours_at_level = self._smooth_contours(contours_at_level)

                self.contours[level] = contours_at_level

        return self.contours

    def _connect_contour_segments(self, segments):
        """
        连接离散的等高线段为连续曲线
        """
        if not segments:
            return []

        # 将线段转换为起点-终点对
        segments = [np.array(seg) for seg in segments]

        # 连接算法
        contours = []
        used = [False] * len(segments)

        for i in range(len(segments)):
            if not used[i]:
                current_contour = []
                current_seg = segments[i].copy()

                # 添加第一条线段
                current_contour.append(current_seg[0])
                current_contour.append(current_seg[1])
                used[i] = True

                # 向前连接
                end_point = current_seg[1]
                connected = True

                while connected:
                    connected = False
                    for j in range(len(segments)):
                        if not used[j]:
                            seg = segments[j]
                            # 检查是否与当前端点连接
                            if np.linalg.norm(seg[0] - end_point) < 1e-6:
                                current_contour.append(seg[1])
                                end_point = seg[1]
                                used[j] = True
                                connected = True
                                break
                            elif np.linalg.norm(seg[1] - end_point) < 1e-6:
                                current_contour.append(seg[0])
                                end_point = seg[0]
                                used[j] = True
                                connected = True
                                break

                contours.append(np.array(current_contour))

        return contours

    def _smooth_contours(self, contours, smoothing_factor=0.01):
        """平滑等高线"""
        smoothed_contours = []

        for contour in contours:
            if len(contour) > 3:
                try:
                    # 使用样条曲线平滑
                    tck, u = splprep([contour[:, 0], contour[:, 1]], s=smoothing_factor, per=False)
                    unew = np.linspace(0, 1, len(contour) * 2)
                    smoothed = splev(unew, tck)
                    smoothed_contour = np.column_stack(smoothed)
                    smoothed_contours.append(smoothed_contour)
                except:
                    smoothed_contours.append(contour)
            else:
                smoothed_contours.append(contour)

        return smoothed_contours

    def visualize_process(self, save_figures=True):
        """可视化生成过程的每一步"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('基于TIN生成等高线的完整过程', fontsize=16, fontweight='bold')

        # 1. 原始离散点
        ax1 = axes[0, 0]
        ax1.scatter(self.points[:, 0], self.points[:, 1], c=self.elevations,
                    cmap='terrain', s=30, edgecolor='black')
        ax1.set_title('步骤1: 原始离散点与高程')
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)

        # 2. Delaunay三角网
        ax2 = axes[0, 1]
        ax2.triplot(self.points[:, 0], self.points[:, 1], self.tri.simplices,
                    color='gray', alpha=0.6, linewidth=1)
        ax2.scatter(self.points[:, 0], self.points[:, 1], c=self.elevations,
                    cmap='terrain', s=30, edgecolor='black')
        ax2.set_title('步骤2: 构建Delaunay三角网(TIN)')
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3)

        # 3. 单个三角形中的等高线插值演示
        ax3 = axes[0, 2]

        # 选择一个三角形进行演示
        demo_triangle_idx = 5
        if demo_triangle_idx < len(self.tri.simplices):
            simplex = self.tri.simplices[demo_triangle_idx]
            triangle_points = self.points[simplex]
            triangle_elevations = self.elevations[simplex]

            # 绘制三角形
            triangle = patches.Polygon(triangle_points, alpha=0.3, color='lightblue')
            ax3.add_patch(triangle)

            # 绘制三角形顶点
            ax3.scatter(triangle_points[:, 0], triangle_points[:, 1],
                        c=triangle_elevations, cmap='terrain', s=100, edgecolor='black', zorder=5)

            # 标注顶点高程
            for i, (point, elev) in enumerate(zip(triangle_points, triangle_elevations)):
                ax3.text(point[0], point[1], f'{elev:.1f}', fontsize=10,
                         ha='center', va='center', bbox=dict(boxstyle='round,pad=0.3',
                                                             facecolor='white', alpha=0.7))

            # 演示等高线插值
            contour_value = np.mean(triangle_elevations)
            intersections = self.interpolate_contour_in_triangle(simplex, contour_value)

            if len(intersections) == 2:
                p1, p2 = intersections[0][1], intersections[1][1]
                ax3.plot([p1[0], p2[0]], [p1[1], p2[1]], 'r--', linewidth=2, label=f'等高线 {contour_value:.1f}')
                ax3.scatter([p1[0], p2[0]], [p1[1], p2[1]], c='red', s=80, zorder=6)

            ax3.set_title(f'步骤3: 三角形内等高线插值\n(高程值: {contour_value:.1f})')
            ax3.set_aspect('equal')
            ax3.grid(True, alpha=0.3)
            ax3.legend()

        # 4. 未平滑的等高线
        ax4 = axes[1, 0]
        ax4.triplot(self.points[:, 0], self.points[:, 1], self.tri.simplices,
                    color='gray', alpha=0.3, linewidth=0.5)

        # 生成未平滑的等高线
        contour_levels = np.linspace(self.elevations.min(), self.elevations.max(), 10)
        unsmoothed_contours = {}

        for level in contour_levels:
            unsmoothed_contours[level] = []
            segment_points = []

            for simplex in self.tri.simplices:
                intersections = self.interpolate_contour_in_triangle(simplex, level)
                if len(intersections) == 2:
                    p1, p2 = intersections[0][1], intersections[1][1]
                    segment_points.append([p1, p2])

            if segment_points:
                contours_at_level = self._connect_contour_segments(segment_points)
                unsmoothed_contours[level] = contours_at_level

                # 绘制等高线
                for contour in contours_at_level:
                    ax4.plot(contour[:, 0], contour[:, 1], 'b-', linewidth=1.5, alpha=0.7)

        ax4.set_title('步骤4: 未平滑的等高线')
        ax4.set_aspect('equal')
        ax4.grid(True, alpha=0.3)

        # 5. 平滑后的等高线
        ax5 = axes[1, 1]
        ax5.triplot(self.points[:, 0], self.points[:, 1], self.tri.simplices,
                    color='gray', alpha=0.1, linewidth=0.5)

        for level, contours in self.contours.items():
            for contour in contours:
                ax5.plot(contour[:, 0], contour[:, 1], 'r-', linewidth=2, alpha=0.8)

        ax5.set_title('步骤5: 平滑后的等高线')
        ax5.set_aspect('equal')
        ax5.grid(True, alpha=0.3)

        # 6. 最终结果：带高程填充和等高线
        ax6 = axes[1, 2]

        # 创建高程栅格用于填充
        x_min, x_max = self.points[:, 0].min(), self.points[:, 0].max()
        y_min, y_max = self.points[:, 1].min(), self.points[:, 1].max()

        # 三角剖分的高程插值（简化版本）
        import matplotlib.tri as mtri
        triang = mtri.Triangulation(self.points[:, 0], self.points[:, 1], self.tri.simplices)

        # 高程填充
        contourf = ax6.tricontourf(triang, self.elevations, cmap='terrain', alpha=0.7)

        # 绘制平滑后的等高线
        for level, contours in self.contours.items():
            for contour in contours:
                ax6.plot(contour[:, 0], contour[:, 1], 'k-', linewidth=1, alpha=0.8)

        # 添加等高线标签
        for level in contour_levels[::2]:  # 每隔一条等高线标注
            if level in self.contours:
                for contour in self.contours[level]:
                    if len(contour) > 10:
                        mid_idx = len(contour) // 2
                        ax6.text(contour[mid_idx, 0], contour[mid_idx, 1],
                                 f'{level:.1f}', fontsize=9,
                                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

        ax6.set_title('步骤6: 最终结果 - 高程填充与等高线')
        ax6.set_aspect('equal')
        ax6.grid(True, alpha=0.3)

        # 调整布局
        plt.tight_layout()

        if save_figures:
            plt.savefig('TIN_contour_generation_process.png', dpi=150, bbox_inches='tight')
            print("已保存可视化结果到: TIN_contour_generation_process.png")

        plt.show()

        # 额外：等高线剖面图
        self._plot_contour_profile()

    def _plot_contour_profile(self):
        """绘制等高线剖面图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 3D视图
        ax3d = fig.add_subplot(1, 2, 1, projection='3d')

        # 绘制3D表面
        ax3d.plot_trisurf(self.points[:, 0], self.points[:, 1], self.elevations,
                          triangles=self.tri.simplices, cmap='terrain', alpha=0.8)

        # 绘制3D等高线
        for level, contours in self.contours.items():
            for contour in contours:
                z = np.full_like(contour[:, 0], level)
                ax3d.plot(contour[:, 0], contour[:, 1], z, 'k-', linewidth=1.5, alpha=0.8)

        ax3d.set_title('3D地形与等高线')
        ax3d.set_xlabel('X')
        ax3d.set_ylabel('Y')
        ax3d.set_zlabel('高程')

        # 等高线密度图
        ax2 = fig.add_subplot(1, 2, 2)

        # 统计等高线密度
        x_min, x_max = self.points[:, 0].min(), self.points[:, 0].max()
        y_min, y_max = self.points[:, 1].min(), self.points[:, 1].max()

        # 创建网格
        xi = np.linspace(x_min, x_max, 100)
        yi = np.linspace(y_min, y_max, 100)
        Xi, Yi = np.meshgrid(xi, yi)

        # 计算等高线密度（简化版本）
        density = np.zeros((100, 100))

        for level, contours in self.contours.items():
            for contour in contours:
                # 将等高线投影到网格
                for i in range(len(contour) - 1):
                    x1, y1 = contour[i]
                    x2, y2 = contour[i + 1]

                    # 简化：在边界内增加密度
                    x_idx = np.clip(np.searchsorted(xi, [x1, x2]), 0, 99)
                    y_idx = np.clip(np.searchsorted(yi, [y1, y2]), 0, 99)

                    if x_idx[0] == x_idx[1] and y_idx[0] == y_idx[1]:
                        density[y_idx[0], x_idx[0]] += 1

        # 绘制密度图
        im = ax2.imshow(density, extent=[x_min, x_max, y_min, y_max],
                        origin='lower', cmap='YlOrRd', alpha=0.7)

        # 叠加等高线
        for level, contours in self.contours.items():
            for contour in contours:
                ax2.plot(contour[:, 0], contour[:, 1], 'k-', linewidth=0.8, alpha=0.5)

        ax2.set_title('等高线密度图')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_aspect('equal')

        plt.colorbar(im, ax=ax2, label='等高线密度')

        plt.tight_layout()
        plt.savefig('TIN_contour_profile.png', dpi=150, bbox_inches='tight')
        plt.show()


# 生成示例数据
def generate_sample_data(num_points=100, seed=42):
    """生成示例地形数据"""
    np.random.seed(seed)

    # 生成随机点
    x = np.random.uniform(0, 100, num_points)
    y = np.random.uniform(0, 100, num_points)

    # 创建山地地形
    points = np.column_stack([x, y])

    # 计算高程（模拟山地）
    elevations = np.zeros(num_points)
    for i in range(num_points):
        # 多个高斯函数叠加创建复杂地形
        elevation = (
                50 * np.exp(-((x[i] - 30) ** 2 + (y[i] - 30) ** 2) / 800) +
                40 * np.exp(-((x[i] - 70) ** 2 + (y[i] - 70) ** 2) / 800) +
                30 * np.exp(-((x[i] - 30) ** 2 + (y[i] - 70) ** 2) / 500) +
                20 * np.exp(-((x[i] - 70) ** 2 + (y[i] - 30) ** 2) / 500)
        )
        # 添加随机噪声
        elevation += np.random.normal(0, 5)
        elevations[i] = elevation

    return points, elevations


# 主程序
if __name__ == "__main__":
    print("=" * 60)
    print("基于TIN生成等高线算法演示")
    print("=" * 60)

    # 1. 生成示例数据
    print("\n1. 生成示例地形数据...")
    points, elevations = generate_sample_data(num_points=150)
    print(f"   生成 {len(points)} 个离散点")
    print(f"   高程范围: {elevations.min():.2f} ~ {elevations.max():.2f}")

    # 2. 创建TIN等高线生成器
    print("\n2. 创建TIN等高线生成器...")
    generator = TINContourGenerator(points, elevations)

    # 3. 构建TIN
    print("\n3. 构建Delaunay三角网...")
    tri = generator.build_tin()
    print(f"   生成 {len(tri.simplices)} 个三角形")

    # 4. 生成等高线
    print("\n4. 生成等高线...")
    contour_levels = np.linspace(elevations.min(), elevations.max(), 15)
    contours = generator.generate_contours(contour_levels, smooth=True)

    # 5. 可视化整个过程
    print("\n5. 生成可视化教学图表...")
    generator.visualize_process(save_figures=True)

    print("\n" + "=" * 60)
    print("演示完成！")
    print("已生成以下图表用于教学：")
    print("1. TIN_contour_generation_process.png - 完整生成过程")
    print("2. TIN_contour_profile.png - 3D视图和等高线密度图")
    print("=" * 60)