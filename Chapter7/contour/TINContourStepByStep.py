import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from scipy.interpolate import splprep, splev
import matplotlib.patches as patches
import warnings

warnings.filterwarnings('ignore')
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False



class TINContourStepByStep:
    def __init__(self, points, elevations):
        """
        初始化TIN等高线生成器（分步骤可视化）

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
        return self.tri

    def interpolate_contour_in_triangle(self, triangle, contour_value):
        """
        在单个三角形中插值等高线点
        """
        intersections = []
        vertices = self.points[triangle]
        z_values = self.elevations[triangle]

        for i in range(3):
            j = (i + 1) % 3
            z1, z2 = z_values[i], z_values[j]

            if (z1 - contour_value) * (z2 - contour_value) < 0:
                t = (contour_value - z1) / (z2 - z1)
                point = vertices[i] + t * (vertices[j] - vertices[i])
                intersections.append((i, point))

        return intersections

    def generate_contours(self, contour_levels, smooth=True):
        """
        生成等高线
        """
        print(f"步骤4-6: 生成等高线，高程值: {contour_levels}")

        for level in contour_levels:
            self.contours[level] = []
            segment_points = []

            for simplex in self.tri.simplices:
                intersections = self.interpolate_contour_in_triangle(simplex, level)

                if len(intersections) == 2:
                    p1 = intersections[0][1]
                    p2 = intersections[1][1]
                    segment_points.append([p1, p2])

            if segment_points:
                contours_at_level = self._connect_contour_segments(segment_points)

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

        segments = [np.array(seg) for seg in segments]
        contours = []
        used = [False] * len(segments)

        for i in range(len(segments)):
            if not used[i]:
                current_contour = []
                current_seg = segments[i].copy()

                current_contour.append(current_seg[0])
                current_contour.append(current_seg[1])
                used[i] = True

                end_point = current_seg[1]
                connected = True

                while connected:
                    connected = False
                    for j in range(len(segments)):
                        if not used[j]:
                            seg = segments[j]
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

    def visualize_step_by_step(self, output_dir="tin_contour_steps"):
        """分步骤可视化生成过程的每一步，每步保存为单独图片"""

        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"创建输出目录: {output_dir}")

        print("\n开始生成分步骤教学图片...")

        # ====================================================================
        # 步骤1: 原始离散点
        # ====================================================================
        print("生成步骤1: 原始离散点图...")
        plt.figure(figsize=(10, 8))

        # 绘制离散点
        scatter = plt.scatter(self.points[:, 0], self.points[:, 1],
                              c=self.elevations, cmap='terrain',
                              s=50, edgecolor='black', alpha=0.8)

        # 添加颜色条
        cbar = plt.colorbar(scatter, shrink=0.8)
        cbar.set_label('高程值', fontsize=12)

        # 标注几个点的高程值用于演示
        for i in range(0, len(self.points), len(self.points) // 10):
            plt.text(self.points[i, 0], self.points[i, 1],
                     f'{self.elevations[i]:.1f}',
                     fontsize=9, ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

        plt.title('步骤1: 原始离散点数据', fontsize=14, fontweight='bold')
        plt.xlabel('X坐标', fontsize=12)
        plt.ylabel('Y坐标', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/step1_原始离散点.png', dpi=150)
        plt.close()

        # ====================================================================
        # 步骤2: 构建Delaunay三角网
        # ====================================================================
        print("生成步骤2: Delaunay三角网图...")
        self.build_tin()  # 构建三角网

        plt.figure(figsize=(10, 8))

        # 绘制三角网
        plt.triplot(self.points[:, 0], self.points[:, 1],
                    self.tri.simplices, color='gray',
                    alpha=0.6, linewidth=1)

        # 绘制离散点
        scatter = plt.scatter(self.points[:, 0], self.points[:, 1],
                              c=self.elevations, cmap='terrain',
                              s=50, edgecolor='black', alpha=0.8)

        # 添加颜色条
        cbar = plt.colorbar(scatter, shrink=0.8)
        cbar.set_label('高程值', fontsize=12)

        # 标注三角形数量
        plt.text(0.02, 0.98, f'三角形数量: {len(self.tri.simplices)}',
                 transform=plt.gca().transAxes, fontsize=12,
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))

        plt.title('步骤2: 构建Delaunay三角网(TIN)', fontsize=14, fontweight='bold')
        plt.xlabel('X坐标', fontsize=12)
        plt.ylabel('Y坐标', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/step2_Delaunay三角网.png', dpi=150)
        plt.close()

        # ====================================================================
        # 步骤3: 单个三角形中的等高线插值演示
        # ====================================================================
        print("生成步骤3: 三角形内等高线插值演示图...")
        plt.figure(figsize=(10, 8))

        # 选择几个代表性的三角形进行演示
        demo_triangles = [5, 15, 25, 35]  # 选择不同位置的三角形
        if len(self.tri.simplices) < max(demo_triangles):
            demo_triangles = list(range(min(4, len(self.tri.simplices))))

        # 首先绘制整个三角网（浅色背景）
        plt.triplot(self.points[:, 0], self.points[:, 1],
                    self.tri.simplices, color='lightgray',
                    alpha=0.3, linewidth=0.5)

        # 绘制所有离散点
        plt.scatter(self.points[:, 0], self.points[:, 1],
                    c=self.elevations, cmap='terrain',
                    s=20, edgecolor='black', alpha=0.5)

        # 高亮显示演示的三角形
        for idx, tri_idx in enumerate(demo_triangles):
            simplex = self.tri.simplices[tri_idx]
            triangle_points = self.points[simplex]
            triangle_elevations = self.elevations[simplex]

            # 绘制三角形
            triangle = patches.Polygon(triangle_points, alpha=0.4,
                                       color=plt.cm.tab10(idx), linewidth=2)
            plt.gca().add_patch(triangle)

            # 绘制三角形顶点
            plt.scatter(triangle_points[:, 0], triangle_points[:, 1],
                        c=triangle_elevations, cmap='terrain',
                        s=80, edgecolor='black', zorder=5)

            # 标注顶点高程
            for i, (point, elev) in enumerate(zip(triangle_points, triangle_elevations)):
                plt.text(point[0], point[1], f'{elev:.1f}', fontsize=10,
                         ha='center', va='center',
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

            # 计算并绘制等高线
            contour_value = np.mean(triangle_elevations)
            intersections = self.interpolate_contour_in_triangle(simplex, contour_value)

            if len(intersections) == 2:
                p1, p2 = intersections[0][1], intersections[1][1]
                plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'r--',
                         linewidth=3, alpha=0.8, label=f'等高线 {contour_value:.1f}')
                plt.scatter([p1[0], p2[0]], [p1[1], p2[1]],
                            c='red', s=100, zorder=6, marker='o')

                # 标注插值点
                plt.text(p1[0], p1[1], f'插值点1\n({p1[0]:.1f}, {p1[1]:.1f})',
                         fontsize=8, ha='right', va='bottom')
                plt.text(p2[0], p2[1], f'插值点2\n({p2[0]:.1f}, {p2[1]:.1f})',
                         fontsize=8, ha='left', va='top')

        plt.title('步骤3: 三角形内等高线插值原理', fontsize=14, fontweight='bold')
        plt.xlabel('X坐标', fontsize=12)
        plt.ylabel('Y坐标', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.axis('equal')
        plt.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/step3_三角形内等高线插值.png', dpi=150)
        plt.close()

        # ====================================================================
        # 步骤4: 所有三角形中的等高线插值结果
        # ====================================================================
        print("生成步骤4: 所有三角形中的等高线插值结果图...")

        # 选择一个等高线高程值用于演示
        demo_contour_value = np.percentile(self.elevations, 50)  # 中位数高程

        plt.figure(figsize=(10, 8))

        # 绘制三角网
        plt.triplot(self.points[:, 0], self.points[:, 1],
                    self.tri.simplices, color='gray',
                    alpha=0.4, linewidth=0.8)

        # 绘制离散点
        scatter = plt.scatter(self.points[:, 0], self.points[:, 1],
                              c=self.elevations, cmap='terrain',
                              s=30, edgecolor='black', alpha=0.7)

        cbar = plt.colorbar(scatter, shrink=0.8)
        cbar.set_label('高程值', fontsize=12)

        # 在等高线上方和下方用不同颜色标记三角形
        for simplex in self.tri.simplices:
            triangle_points = self.points[simplex]
            triangle_elevations = self.elevations[simplex]
            avg_elevation = np.mean(triangle_elevations)

            # 根据三角形平均高程与等高线的关系着色
            if avg_elevation >= demo_contour_value:
                color = 'lightblue'  # 等高线以上
            else:
                color = 'lightcoral'  # 等高线以下

            triangle = patches.Polygon(triangle_points, alpha=0.2,
                                       color=color, linewidth=0)
            plt.gca().add_patch(triangle)

        # 绘制等高线插值点
        all_intersections = []
        for simplex in self.tri.simplices:
            intersections = self.interpolate_contour_in_triangle(simplex, demo_contour_value)
            if len(intersections) == 2:
                p1, p2 = intersections[0][1], intersections[1][1]
                all_intersections.extend([p1, p2])

                # 绘制等高线段
                plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'r-',
                         linewidth=2, alpha=0.8)

                # 标记插值点
                plt.scatter([p1[0], p2[0]], [p1[1], p2[1]],
                            c='red', s=50, zorder=5, alpha=0.8)

        # 将所有交点连接起来（简单的连接）
        if all_intersections:
            intersections_array = np.array(all_intersections)
            # 简单排序并连接（实际算法更复杂）
            if len(intersections_array) > 1:
                # 按X坐标排序并连接
                sorted_idx = np.argsort(intersections_array[:, 0])
                sorted_points = intersections_array[sorted_idx]
                plt.plot(sorted_points[:, 0], sorted_points[:, 1],
                         'b--', linewidth=1.5, alpha=0.6, label='临时连接')

        plt.title(f'步骤4: 所有三角形中的等高线插值\n(高程值: {demo_contour_value:.1f})',
                  fontsize=14, fontweight='bold')
        plt.xlabel('X坐标', fontsize=12)
        plt.ylabel('Y坐标', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.axis('equal')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'{output_dir}/step4_所有三角形等高线插值.png', dpi=150)
        plt.close()

        # ====================================================================
        # 步骤5: 未平滑的完整等高线
        # ====================================================================
        print("生成步骤5: 未平滑的完整等高线图...")

        # 生成多个等高线
        contour_levels = np.linspace(self.elevations.min(), self.elevations.max(), 10)

        # 先生成未平滑的等高线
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

        plt.figure(figsize=(10, 8))

        # 绘制三角网（背景）
        plt.triplot(self.points[:, 0], self.points[:, 1],
                    self.tri.simplices, color='lightgray',
                    alpha=0.2, linewidth=0.5)

        # 绘制离散点
        scatter = plt.scatter(self.points[:, 0], self.points[:, 1],
                              c=self.elevations, cmap='terrain',
                              s=20, edgecolor='black', alpha=0.6)

        cbar = plt.colorbar(scatter, shrink=0.8)
        cbar.set_label('高程值', fontsize=12)

        # 绘制未平滑的等高线
        colors = plt.cm.viridis(np.linspace(0, 1, len(contour_levels)))
        for (level, contours), color in zip(unsmoothed_contours.items(), colors):
            for contour in contours:
                plt.plot(contour[:, 0], contour[:, 1], color=color,
                         linewidth=1.5, alpha=0.8, label=f'{level:.1f}')

        plt.title('步骤5: 未平滑的完整等高线', fontsize=14, fontweight='bold')
        plt.xlabel('X坐标', fontsize=12)
        plt.ylabel('Y坐标', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/step5_未平滑的完整等高线.png', dpi=150)
        plt.close()

        # ====================================================================
        # 步骤6: 平滑后的等高线
        # ====================================================================
        print("生成步骤6: 平滑后的等高线图...")

        # 生成平滑后的等高线
        self.generate_contours(contour_levels, smooth=True)

        plt.figure(figsize=(10, 8))

        # 绘制三角网（背景）
        plt.triplot(self.points[:, 0], self.points[:, 1],
                    self.tri.simplices, color='lightgray',
                    alpha=0.1, linewidth=0.3)

        # 绘制离散点
        scatter = plt.scatter(self.points[:, 0], self.points[:, 1],
                              c=self.elevations, cmap='terrain',
                              s=20, edgecolor='black', alpha=0.5)

        cbar = plt.colorbar(scatter, shrink=0.8)
        cbar.set_label('高程值', fontsize=12)

        # 绘制平滑后的等高线
        colors = plt.cm.plasma(np.linspace(0, 1, len(contour_levels)))
        for (level, contours), color in zip(self.contours.items(), colors):
            for contour in contours:
                plt.plot(contour[:, 0], contour[:, 1], color=color,
                         linewidth=2, alpha=0.9, label=f'{level:.1f}')

        plt.title('步骤6: 平滑后的等高线', fontsize=14, fontweight='bold')
        plt.xlabel('X坐标', fontsize=12)
        plt.ylabel('Y坐标', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/step6_平滑后的等高线.png', dpi=150)
        plt.close()

        # ====================================================================
        # 步骤7: 最终结果 - 高程填充与等高线
        # ====================================================================
        print("生成步骤7: 高程填充与等高线图...")

        plt.figure(figsize=(10, 8))

        # 创建高程栅格用于填充（简化方法）
        x_min, x_max = self.points[:, 0].min(), self.points[:, 0].max()
        y_min, y_max = self.points[:, 1].min(), self.points[:, 1].max()

        # 使用matplotlib的tricontourf进行高程填充
        import matplotlib.tri as mtri
        triang = mtri.Triangulation(self.points[:, 0], self.points[:, 1], self.tri.simplices)

        # 高程填充
        contourf = plt.tricontourf(triang, self.elevations,
                                   cmap='terrain', alpha=0.7, levels=20)

        # 添加颜色条
        cbar = plt.colorbar(contourf, shrink=0.8)
        cbar.set_label('高程值', fontsize=12)

        # 绘制平滑后的等高线
        for level, contours in self.contours.items():
            for contour in contours:
                plt.plot(contour[:, 0], contour[:, 1], 'k-',
                         linewidth=1.2, alpha=0.8)

        # 添加等高线标签
        for i, level in enumerate(contour_levels[::2]):  # 每隔一条等高线标注
            if level in self.contours:
                for contour in self.contours[level]:
                    if len(contour) > 10:
                        mid_idx = len(contour) // 2
                        plt.text(contour[mid_idx, 0], contour[mid_idx, 1],
                                 f'{level:.1f}', fontsize=10, fontweight='bold',
                                 bbox=dict(boxstyle='round,pad=0.3',
                                           facecolor='white', alpha=0.8))

        plt.title('步骤7: 最终结果 - 高程填充与等高线', fontsize=14, fontweight='bold')
        plt.xlabel('X坐标', fontsize=12)
        plt.ylabel('Y坐标', fontsize=12)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/step7_高程填充与等高线.png', dpi=150)
        plt.close()

        # ====================================================================
        # 步骤8: 3D地形与等高线
        # ====================================================================
        print("生成步骤8: 3D地形与等高线图...")

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # 绘制3D表面
        ax.plot_trisurf(self.points[:, 0], self.points[:, 1], self.elevations,
                        triangles=self.tri.simplices, cmap='terrain',
                        alpha=0.8, edgecolor='gray', linewidth=0.3)

        # 绘制3D等高线
        for level, contours in self.contours.items():
            for contour in contours:
                z = np.full_like(contour[:, 0], level)
                ax.plot(contour[:, 0], contour[:, 1], z,
                        'k-', linewidth=1.5, alpha=0.8)

        ax.set_title('步骤8: 3D地形与等高线', fontsize=14, fontweight='bold')
        ax.set_xlabel('X坐标', fontsize=12)
        ax.set_ylabel('Y坐标', fontsize=12)
        ax.set_zlabel('高程', fontsize=12)

        # 设置视角
        ax.view_init(elev=30, azim=45)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/step8_3D地形与等高线.png', dpi=150)
        plt.close()

        print(f"\n所有步骤图片已保存到 '{output_dir}' 目录中！")
        print("生成的图片文件:")
        for i in range(1, 9):
            print(f"  step{i}_*.png")

        # ====================================================================
        # 生成总结图
        # ====================================================================
        print("\n生成总结对比图...")
        self._create_summary_figure(output_dir)

    def _create_summary_figure(self, output_dir):
        """创建总结对比图"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()

        # 图片标题和文件列表
        step_files = [
            f"{output_dir}/step1_原始离散点.png",
            f"{output_dir}/step2_Delaunay三角网.png",
            f"{output_dir}/step3_三角形内等高线插值.png",
            f"{output_dir}/step4_所有三角形等高线插值.png",
            f"{output_dir}/step5_未平滑的完整等高线.png",
            f"{output_dir}/step6_平滑后的等高线.png",
            f"{output_dir}/step7_高程填充与等高线.png",
            f"{output_dir}/step8_3D地形与等高线.png"
        ]

        step_titles = [
            "1. 原始离散点",
            "2. Delaunay三角网",
            "3. 三角形内插值",
            "4. 所有三角形插值",
            "5. 未平滑等高线",
            "6. 平滑后等高线",
            "7. 高程填充结果",
            "8. 3D地形视图"
        ]

        # 加载并显示每个步骤的图片
        for i, (ax, file_path, title) in enumerate(zip(axes, step_files, step_titles)):
            try:
                img = plt.imread(file_path)
                ax.imshow(img)
                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.axis('off')
            except Exception as e:
                ax.text(0.5, 0.5, f"无法加载图片\n{file_path}",
                        ha='center', va='center', fontsize=10)
                ax.axis('off')

        plt.suptitle('基于TIN生成等高线 - 完整流程总结', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/summary_总结对比图.png', dpi=150, bbox_inches='tight')
        plt.close()

        print(f"总结对比图已保存: {output_dir}/summary_总结对比图.png")


# 生成更复杂的地形数据用于演示
def generate_complex_terrain(num_points=200, seed=42):
    """生成更复杂的地形数据用于演示"""
    np.random.seed(seed)

    # 生成随机点
    x = np.random.uniform(0, 100, num_points)
    y = np.random.uniform(0, 100, num_points)

    # 添加规则网格点，使三角网更均匀
    grid_x, grid_y = np.meshgrid(np.linspace(0, 100, 10), np.linspace(0, 100, 10))
    x = np.concatenate([x, grid_x.flatten()])
    y = np.concatenate([y, grid_y.flatten()])

    points = np.column_stack([x, y])

    # 创建复杂地形（多个山峰和山谷）
    elevations = np.zeros(len(points))
    for i in range(len(points)):
        xi, yi = points[i, 0], points[i, 1]

        # 多个高斯函数叠加
        height = (
                60 * np.exp(-((xi - 25) ** 2 + (yi - 25) ** 2) / 800) +
                50 * np.exp(-((xi - 75) ** 2 + (yi - 75) ** 2) / 800) +
                40 * np.exp(-((xi - 25) ** 2 + (yi - 75) ** 2) / 600) +
                35 * np.exp(-((xi - 75) ** 2 + (yi - 25) ** 2) / 600) +
                30 * np.exp(-((xi - 50) ** 2 + (yi - 50) ** 2) / 1200) -
                20 * np.exp(-((xi - 40) ** 2 + (yi - 60) ** 2) / 500)  # 山谷
        )

        # 添加一些随机地形特征
        height += 10 * np.sin(xi / 20) * np.cos(yi / 20)

        # 添加随机噪声
        height += np.random.normal(0, 3)

        elevations[i] = max(0, height)  # 确保高程非负

    return points, elevations


# 主程序
if __name__ == "__main__":
    print("=" * 60)
    print("基于TIN生成等高线 - 分步骤教学演示")
    print("=" * 60)

    # 生成示例数据
    print("\n1. 生成复杂地形数据...")
    points, elevations = generate_complex_terrain(num_points=150)
    print(f"   生成 {len(points)} 个离散点")
    print(f"   高程范围: {elevations.min():.2f} ~ {elevations.max():.2f}")

    # 创建TIN等高线生成器
    print("\n2. 初始化TIN等高线生成器...")
    generator = TINContourStepByStep(points, elevations)

    # 执行分步骤可视化
    print("\n3. 开始分步骤可视化...")
    generator.visualize_step_by_step(output_dir="tin_contour_steps")

    print("\n" + "=" * 60)
    print("分步骤教学演示完成！")
    print("=" * 60)
    print("\n生成的图片说明：")
    print("1. step1_原始离散点.png - 显示原始离散点和高程分布")
    print("2. step2_Delaunay三角网.png - 显示Delaunay三角剖分结果")
    print("3. step3_三角形内等高线插值.png - 演示三角形内等高线插值原理")
    print("4. step4_所有三角形等高线插值.png - 显示所有三角形中的等高线插值")
    print("5. step5_未平滑的完整等高线.png - 显示连接但未平滑的等高线")
    print("6. step6_平滑后的等高线.png - 显示平滑处理后的等高线")
    print("7. step7_高程填充与等高线.png - 显示高程填充和等高线的最终结果")
    print("8. step8_3D地形与等高线.png - 显示3D地形视图")
    print("9. summary_总结对比图.png - 所有步骤的总结对比图")
    print("\n这些图片可以用于课堂教学、报告或论文中。")
    print("=" * 60)