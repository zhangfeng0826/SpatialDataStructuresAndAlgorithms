import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.widgets import Button

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji']
plt.rcParams['axes.unicode_minus'] = False



class LawsonTriangulation:
    """Lawson逐点插入算法"""

    def __init__(self, points):
        self.original_points = np.array(points)
        self.points = np.array(points)
        self.triangles = []
        self.history = []
        self.current_step = 0

    def calculate_circumcircle(self, p1, p2, p3):
        """计算三角形的外接圆"""
        A = np.array([
            [2 * (p1[0] - p2[0]), 2 * (p1[1] - p2[1])],
            [2 * (p2[0] - p3[0]), 2 * (p2[1] - p3[1])]
        ])
        B = np.array([
            p1[0] ** 2 - p2[0] ** 2 + p1[1] ** 2 - p2[1] ** 2,
            p2[0] ** 2 - p3[0] ** 2 + p2[1] ** 2 - p3[1] ** 2
        ])

        try:
            center = np.linalg.solve(A, B)
            radius = np.linalg.norm(p1 - center)
            return center, radius, True
        except np.linalg.LinAlgError:
            return None, 0, False

    def create_super_triangle(self):
        """创建正确的超级三角形（确保包含所有点）"""
        # 计算点的边界框
        min_x, min_y = np.min(self.original_points, axis=0)
        max_x, max_y = np.max(self.original_points, axis=0)

        # 计算边界框的中心和尺寸
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        width = max_x - min_x
        height = max_y - min_y

        # 确保超级三角形足够大，包含所有点
        # 使用比边界框大得多的尺寸
        margin = max(width, height) * 2  # 2倍余量

        # 构建一个大的等边三角形
        # 方法1：构建一个很大的矩形，然后取它的外接三角形
        super_triangle = np.array([
            [center_x - margin * 2, center_y - margin],  # 左下
            [center_x + margin * 2, center_y - margin],  # 右下
            [center_x, center_y + margin * 2]  # 正上方
        ])

        return super_triangle

    def point_in_triangle(self, point, triangle_points):
        """判断点是否在三角形内（使用重心坐标法）"""
        p1, p2, p3 = triangle_points

        # 计算重心坐标
        denom = ((p2[1] - p3[1]) * (p1[0] - p3[0]) +
                 (p3[0] - p2[0]) * (p1[1] - p3[1]))

        if abs(denom) < 1e-10:
            return False

        alpha = ((p2[1] - p3[1]) * (point[0] - p3[0]) +
                 (p3[0] - p2[0]) * (point[1] - p3[1])) / denom
        beta = ((p3[1] - p1[1]) * (point[0] - p3[0]) +
                (p1[0] - p3[0]) * (point[1] - p3[1])) / denom
        gamma = 1 - alpha - beta

        return (alpha >= 0) and (beta >= 0) and (gamma >= 0)

    def find_containing_triangle(self, point):
        """找到包含给定点的三角形"""
        for tri in self.triangles:
            triangle_points = self.points[list(tri)]
            if self.point_in_triangle(point, triangle_points):
                return tri
        return None

    def point_in_circumcircle(self, point_idx, triangle):
        """判断点是否在三角形的外接圆内（使用行列式方法）"""
        p1, p2, p3 = self.points[triangle[0]], self.points[triangle[1]], self.points[triangle[2]]
        p = self.points[point_idx]

        # 使用更稳定的行列式计算方法
        matrix = np.array([
            [p1[0] - p[0], p1[1] - p[1], (p1[0] - p[0]) ** 2 + (p1[1] - p[1]) ** 2],
            [p2[0] - p[0], p2[1] - p[1], (p2[0] - p[0]) ** 2 + (p2[1] - p[1]) ** 2],
            [p3[0] - p[0], p3[1] - p[1], (p3[0] - p[0]) ** 2 + (p3[1] - p[1]) ** 2]
        ])

        # Delaunay条件：如果行列式>0，则点在圆内
        return np.linalg.det(matrix) > 0

    def insert_point(self, point_idx):
        """插入一个点并维护Delaunay性质"""
        # 找到包含该点的三角形
        containing_triangle_idx = None
        for i, tri in enumerate(self.triangles):
            triangle_points = self.points[list(tri)]
            if self.point_in_triangle(self.points[point_idx], triangle_points):
                containing_triangle_idx = i
                break

        if containing_triangle_idx is not None:
            # 获取被分割的三角形
            old_triangle = self.triangles[containing_triangle_idx]

            # 删除旧三角形
            del self.triangles[containing_triangle_idx]

            # 创建三个新三角形
            new_triangles = [
                (old_triangle[0], old_triangle[1], point_idx),
                (old_triangle[1], old_triangle[2], point_idx),
                (old_triangle[2], old_triangle[0], point_idx)
            ]

            # 添加新三角形并记录索引
            new_triangle_indices = []
            for tri in new_triangles:
                self.triangles.append(tri)
                new_triangle_indices.append(len(self.triangles) - 1)

            # 对每个新三角形执行Lawson翻转
            checked_edges = set()
            for idx in new_triangle_indices:
                self.legalize_edge(point_idx, idx, checked_edges)

    def flip_edge(self, tri1_idx, tri2_idx):
        """执行边翻转操作"""
        if tri1_idx >= len(self.triangles) or tri2_idx >= len(self.triangles):
            return

        tri1 = self.triangles[tri1_idx]
        tri2 = self.triangles[tri2_idx]

        # 找到共享边和各自对面的顶点
        shared_vertices = list(set(tri1) & set(tri2))
        if len(shared_vertices) != 2:
            return

        # 找到各自的对面顶点
        opposite1 = [v for v in tri1 if v not in shared_vertices][0]
        opposite2 = [v for v in tri2 if v not in shared_vertices][0]

        # 创建新的两个三角形
        new_tri1 = (opposite1, opposite2, shared_vertices[0])
        new_tri2 = (opposite1, opposite2, shared_vertices[1])

        # 更新三角形
        self.triangles[tri1_idx] = new_tri1
        self.triangles[tri2_idx] = new_tri2

    def legalize_edge(self, point_idx, triangle_idx, checked_edges=None):
        """Lawson边翻转算法 - 检查并修复不满足Delaunay性质的边"""
        if checked_edges is None:
            checked_edges = set()

        if triangle_idx >= len(self.triangles):
            return

        # 获取当前三角形
        current_triangle = self.triangles[triangle_idx]

        # 检查共享边的相邻三角形
        for i, other_triangle in enumerate(self.triangles):
            if i != triangle_idx:
                # 查找共享边
                shared_vertices = tuple(sorted(list(set(current_triangle) & set(other_triangle))))

                # 如果有两个共同顶点，说明是相邻三角形
                if len(shared_vertices) == 2:
                    # 检查这条边是否已经检查过
                    edge_key = (min(shared_vertices), max(shared_vertices))
                    if edge_key in checked_edges:
                        continue

                    checked_edges.add(edge_key)

                    # 找到对面的顶点（在other_triangle中但不在shared_vertices中的点）
                    opposite_vertex = None
                    for v in other_triangle:
                        if v not in shared_vertices:
                            opposite_vertex = v
                            break

                    # 检查对面顶点是否在当前三角形的外接圆内
                    if opposite_vertex is not None and self.point_in_circumcircle(opposite_vertex, current_triangle):
                        # 执行边翻转
                        self.flip_edge(triangle_idx, i)

                        # 递归检查翻转后涉及到的两个新三角形
                        self.legalize_edge(point_idx, triangle_idx, checked_edges.copy())
                        self.legalize_edge(point_idx, i, checked_edges.copy())
                        break

    def remove_super_triangle_vertices(self, n_original):
        """移除包含超级三角形顶点的三角形"""
        # 超级三角形顶点索引
        super_indices = [n_original, n_original + 1, n_original + 2]

        # 过滤掉包含超级三角形顶点的三角形
        self.triangles = [tri for tri in self.triangles
                          if not any(v in super_indices for v in tri)]

    def run_correct_demo(self):
        """运行修正后的演示"""
        # 1. 创建正确的超级三角形
        super_triangle = self.create_super_triangle()

        # 验证超级三角形包含所有点
        print("验证超级三角形包含所有点:")
        all_inside = True
        for i, point in enumerate(self.original_points):
            if not self.point_in_triangle(point, super_triangle):
                print(f"  点P{i} {point} 不在超级三角形内!")
                all_inside = False

        if all_inside:
            print("  + 所有点都在超级三角形内")
        else:
            print("  x 有点在超级三角形外，需要调整超级三角形大小")
            # 如果有点在外面，扩大超级三角形
            margin = max(np.max(self.original_points) - np.min(self.original_points)) * 3
            center = np.mean(self.original_points, axis=0)
            super_triangle = np.array([
                [center[0] - margin, center[1] - margin],
                [center[0] + margin, center[1] - margin],
                [center[0], center[1] + margin]
            ])

        # 将超级三角形顶点添加到点集
        all_points = np.vstack([self.original_points, super_triangle])
        self.points = all_points

        # 初始三角网只包含超级三角形
        n_original = len(self.original_points)
        self.triangles = [(n_original, n_original + 1, n_original + 2)]

        # 逐个插入原始点
        for i in range(n_original):
            self.insert_point(i)  # 这里调用新增的insert_point方法

        # 移除包含超级三角形顶点的三角形
        self.remove_super_triangle_vertices(n_original)

        # 绘制验证图
        self.plot_super_triangle_verification(super_triangle)

        return super_triangle

    def plot_super_triangle_verification(self, super_triangle):
        """绘制超级三角形验证图"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 左图：显示超级三角形和所有点
        ax1 = axes[0]
        ax1.set_aspect('equal')

        # 绘制超级三角形
        super_poly = Polygon(super_triangle, closed=True,
                             edgecolor='red', facecolor='lightcoral',
                             alpha=0.2, linewidth=3, label='超级三角形')
        ax1.add_patch(super_poly)

        # 绘制超级三角形顶点
        for i, (x, y) in enumerate(super_triangle):
            ax1.plot(x, y, 'rs', markersize=10, zorder=5)
            ax1.text(x, y + 0.3, f'ST{i}', fontsize=10, weight='bold',
                     ha='center', bbox=dict(boxstyle="round,pad=0.2", facecolor="white"))

        # 绘制原始点
        for i, (x, y) in enumerate(self.original_points):
            ax1.plot(x, y, 'bo', markersize=8, zorder=6)
            ax1.text(x + 0.15, y + 0.15, f'P{i}', fontsize=9, weight='bold',
                     bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.7))

            # 检查点是否在三角形内
            if self.point_in_triangle([x, y], super_triangle):
                status = "+ 在内"
                color = 'green'
            else:
                status = "x 在外"
                color = 'red'

            ax1.text(x, y - 0.3, status, fontsize=8, color=color,
                     ha='center', va='top')

        # 计算边界框
        min_coord = np.min(self.original_points, axis=0)
        max_coord = np.max(self.original_points, axis=0)

        # 绘制边界框
        rect_width = max_coord[0] - min_coord[0]
        rect_height = max_coord[1] - min_coord[1]
        rect = plt.Rectangle(min_coord, rect_width, rect_height,
                             edgecolor='blue', facecolor='none',
                             linestyle='--', linewidth=2, alpha=0.5,
                             label='点集边界框')
        ax1.add_patch(rect)

        ax1.set_xlim(min(super_triangle[:, 0].min(), min_coord[0]) - 1,
                     max(super_triangle[:, 0].max(), max_coord[0]) + 1)
        ax1.set_ylim(min(super_triangle[:, 1].min(), min_coord[1]) - 1,
                     max(super_triangle[:, 1].max(), max_coord[1]) + 1)
        ax1.grid(True, alpha=0.3)
        ax1.set_title("超级三角形验证", fontsize=12, weight='bold')
        ax1.legend(loc='upper right')

        # 右图：展示构建原理
        ax2 = axes[1]
        ax2.set_aspect('equal')

        # 绘制点集
        for i, (x, y) in enumerate(self.original_points):
            ax2.plot(x, y, 'bo', markersize=6)

        # 计算并绘制各种可能的超级三角形
        center = np.mean(self.original_points, axis=0)
        max_dist = np.max(np.linalg.norm(self.original_points - center, axis=1))

        # 不同大小的超级三角形
        margins = [max_dist * 1.5, max_dist * 2, max_dist * 3]
        colors = ['lightgreen', 'lightblue', 'lightcoral']
        labels = ['1.5倍半径', '2倍半径', '3倍半径']

        for i, margin in enumerate(margins):
            triangle = np.array([
                [center[0] - margin, center[1] - margin],
                [center[0] + margin, center[1] - margin],
                [center[0], center[1] + margin]
            ])

            # 检查是否包含所有点
            contains_all = True
            for point in self.original_points:
                if not self.point_in_triangle(point, triangle):
                    contains_all = False
                    break

            # 绘制三角形
            facecolor = colors[i] if contains_all else 'yellow'
            alpha = 0.2 if contains_all else 0.1

            poly = Polygon(triangle, closed=True,
                           edgecolor='black', facecolor=facecolor,
                           alpha=alpha, linewidth=2,
                           label=f'{labels[i]} {"+" if contains_all else "✗"}')
            ax2.add_patch(poly)

            # 标注
            ax2.text(center[0], center[1] + margin + 0.5,
                     f'半径={margin:.1f}', fontsize=8, ha='center')

        # 绘制最小包围圆
        circle = plt.Circle(center, max_dist, edgecolor='red',
                            facecolor='none', linestyle=':', linewidth=2,
                            label='最小包围圆')
        ax2.add_patch(circle)

        ax2.set_xlim(center[0] - max_dist * 3.5, center[0] + max_dist * 3.5)
        ax2.set_ylim(center[1] - max_dist * 3.5, center[1] + max_dist * 3.5)
        ax2.grid(True, alpha=0.3)
        ax2.set_title("超级三角形构建原理", fontsize=12, weight='bold')
        ax2.legend(loc='upper right')

        plt.tight_layout()
        plt.show()

        # 打印构建原理
        print("\n" + "=" * 60)
        print("超级三角形构建原理")
        print("=" * 60)
        print("1. 计算点集的：")
        print(f"   - 中心点: ({center[0]:.2f}, {center[1]:.2f})")
        print(f"   - 最大半径（到中心的最远距离）: {max_dist:.2f}")
        print(f"   - 边界框: [{min_coord[0]:.2f}, {max_coord[0]:.2f}] x [{min_coord[1]:.2f}, {max_coord[1]:.2f}]")
        print("\n2. 构建足够大的三角形：")
        print("   - 三角形的外接圆半径应 > 最大半径")
        print("   - 通常取 2-3 倍最大半径作为余量")
        print("   - 三角形顶点计算：")
        print("     * 左下: (中心x - 余量, 中心y - 余量)")
        print("     * 右下: (中心x + 余量, 中心y - 余量)")
        print("     * 上方: (中心x, 中心y + 余量)")
        print("\n3. 验证：确保所有点都在三角形内")


def demonstrate_correct_super_triangle():
    """演示正确的超级三角形构建"""
    # 创建测试点集（包含一些边缘点）
    np.random.seed(42)
    n_points = 10
    points = np.random.rand(n_points, 2) * 8 + 1

    # 添加一些边缘点
    points = np.vstack([
        points,
        np.array([[0.5, 0.5],  # 左下角附近
                  [9.5, 0.5],  # 右下角附近
                  [5, 9.5],  # 上方
                  [0.5, 9.5],  # 左上角
                  [9.5, 9.5]])  # 右上角
    ])

    print("测试点集坐标：")
    for i, (x, y) in enumerate(points):
        print(f"  P{i}: ({x:.2f}, {y:.2f})")

    # 运行修正后的算法
    triangulation = LawsonTriangulation(points)
    super_triangle = triangulation.run_correct_demo()

    # 展示算法完整过程
    demonstrate_full_algorithm(points, super_triangle)


def demonstrate_full_algorithm(points, super_triangle):
    """演示完整算法过程"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    # 重新创建三角化对象
    triangulation = LawsonTriangulation(points)

    # 将超级三角形顶点添加到点集
    all_points = np.vstack([points, super_triangle])
    triangulation.points = all_points
    n_original = len(points)

    # 步骤1: 初始状态（只有超级三角形）
    ax1 = axes[0]
    ax1.set_aspect('equal')

    # 绘制超级三角形
    super_poly = Polygon(super_triangle, closed=True,
                         edgecolor='red', facecolor='lightcoral',
                         alpha=0.2, linewidth=3)
    ax1.add_patch(super_poly)

    # 绘制所有点
    for i, (x, y) in enumerate(points):
        ax1.plot(x, y, 'bo', markersize=6)
        ax1.text(x + 0.1, y + 0.1, f'P{i}', fontsize=8)

    # 标注超级三角形顶点
    for i, (x, y) in enumerate(super_triangle):
        ax1.plot(x, y, 'rs', markersize=8)

    ax1.set_xlim(-5, 15)
    ax1.set_ylim(-5, 15)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("步骤1: 初始化超级三角形", fontsize=11, weight='bold')

    # 步骤2: 插入第一个点
    ax2 = axes[1]
    ax2.set_aspect('equal')

    # 选择一个点插入（例如P0）
    insert_point_idx = 0
    insert_point = points[insert_point_idx]

    # 绘制超级三角形
    ax2.add_patch(Polygon(super_triangle, closed=True,
                          edgecolor='red', facecolor='lightcoral',
                          alpha=0.1, linewidth=2))

    # 绘制所有点
    for i, (x, y) in enumerate(points):
        color = 'red' if i == insert_point_idx else 'blue'
        ax2.plot(x, y, 'o', color=color, markersize=6)
        ax2.text(x + 0.1, y + 0.1, f'P{i}', fontsize=8)

    # 高亮显示插入点
    ax2.plot(insert_point[0], insert_point[1], 'ro', markersize=10)

    # 绘制拆分线
    for vertex in super_triangle:
        ax2.plot([insert_point[0], vertex[0]],
                 [insert_point[1], vertex[1]],
                 'r--', alpha=0.5)

    ax2.set_xlim(-5, 15)
    ax2.set_ylim(-5, 15)
    ax2.grid(True, alpha=0.3)
    ax2.set_title(f"步骤2: 插入点 P{insert_point_idx}", fontsize=11, weight='bold')

    # 步骤3: 拆分三角形
    ax3 = axes[2]
    ax3.set_aspect('equal')

    # 模拟拆分后的三个三角形
    triangles = [
        [super_triangle[0], super_triangle[1], insert_point],
        [super_triangle[1], super_triangle[2], insert_point],
        [super_triangle[2], super_triangle[0], insert_point]
    ]

    # 绘制三个新三角形
    colors = ['lightblue', 'lightgreen', 'lightyellow']
    for i, tri in enumerate(triangles):
        poly = Polygon(tri, closed=True,
                       edgecolor='green', facecolor=colors[i],
                       alpha=0.4, linewidth=2)
        ax3.add_patch(poly)

    # 绘制点
    for i, (x, y) in enumerate(points):
        ax3.plot(x, y, 'bo', markersize=6, alpha=0.5)

    # 高亮显示插入点
    ax3.plot(insert_point[0], insert_point[1], 'ro', markersize=10)

    ax3.set_xlim(-5, 15)
    ax3.set_ylim(-5, 15)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("步骤3: 拆分三角形", fontsize=11, weight='bold')

    # 步骤4: Lawson翻转示例
    ax4 = axes[3]
    ax4.set_aspect('equal')

    # 创建一个需要翻转的场景
    flip_points = np.array([
        [3, 3],  # A
        [7, 7],  # B
        [9, 3],  # C
        [6, 4]  # D (在ABC的外接圆内)
    ])

    # 绘制初始三角剖分
    tri1 = Polygon([flip_points[0], flip_points[1], flip_points[2]],
                   closed=True, edgecolor='blue', facecolor='lightblue', alpha=0.3)
    tri2 = Polygon([flip_points[0], flip_points[2], flip_points[3]],
                   closed=True, edgecolor='blue', facecolor='lightblue', alpha=0.3)
    ax4.add_patch(tri1)
    ax4.add_patch(tri2)

    # 绘制点
    labels = ['A', 'B', 'C', 'D']
    for i, (x, y) in enumerate(flip_points):
        ax4.plot(x, y, 'ko', markersize=8)
        ax4.text(x + 0.2, y + 0.2, labels[i], fontsize=10)

    # 绘制需要翻转的边和高亮外接圆
    ax4.plot([flip_points[0, 0], flip_points[2, 0]],
             [flip_points[0, 1], flip_points[2, 1]],
             'r-', linewidth=3, alpha=0.7)

    # 计算并绘制外接圆
    center, radius, valid = triangulation.calculate_circumcircle(
        flip_points[0], flip_points[1], flip_points[2]
    )
    if valid:
        circle = Circle(center, radius, edgecolor='red',
                        facecolor='none', linestyle='--', linewidth=2, alpha=0.5)
        ax4.add_patch(circle)

    ax4.set_xlim(2, 10)
    ax4.set_ylim(2, 8)
    ax4.grid(True, alpha=0.3)
    ax4.set_title("步骤4: 检测到违反Delaunay性质", fontsize=11, weight='bold')

    # 步骤5: 执行翻转
    ax5 = axes[4]
    ax5.set_aspect('equal')

    # 绘制翻转后的三角形
    tri1_flipped = Polygon([flip_points[0], flip_points[1], flip_points[3]],
                           closed=True, edgecolor='green', facecolor='lightgreen', alpha=0.3)
    tri2_flipped = Polygon([flip_points[1], flip_points[2], flip_points[3]],
                           closed=True, edgecolor='green', facecolor='lightgreen', alpha=0.3)
    ax5.add_patch(tri1_flipped)
    ax5.add_patch(tri2_flipped)

    # 绘制点
    for i, (x, y) in enumerate(flip_points):
        ax5.plot(x, y, 'ko', markersize=8)
        ax5.text(x + 0.2, y + 0.2, labels[i], fontsize=10)

    # 绘制新对角线
    ax5.plot([flip_points[1, 0], flip_points[3, 0]],
             [flip_points[1, 1], flip_points[3, 1]],
             'g-', linewidth=3, alpha=0.7)

    ax5.set_xlim(2, 10)
    ax5.set_ylim(2, 8)
    ax5.grid(True, alpha=0.3)
    ax5.set_title("步骤5: 执行边交换", fontsize=11, weight='bold')

    # 步骤6: 最终结果
    ax6 = axes[5]
    ax6.set_aspect('equal')

    # 简单模拟最终三角网（实际需要运行完整算法）
    # 这里绘制一个示意性的最终结果

    # 首先运行一个简单的Delaunay三角化
    from scipy.spatial import Delaunay
    tri = Delaunay(points)

    # 绘制三角网
    ax6.triplot(points[:, 0], points[:, 1], tri.simplices, 'g-', alpha=0.7)

    # 绘制点
    for i, (x, y) in enumerate(points):
        ax6.plot(x, y, 'bo', markersize=6)

    ax6.set_xlim(np.min(points[:, 0]) - 1, np.max(points[:, 0]) + 1)
    ax6.set_ylim(np.min(points[:, 1]) - 1, np.max(points[:, 1]) + 1)
    ax6.grid(True, alpha=0.3)
    ax6.set_title("步骤6: 最终Delaunay三角网", fontsize=11, weight='bold')

    plt.tight_layout()
    plt.show()

    # 打印算法总结
    print("\n" + "=" * 60)
    print("Lawson算法关键修正点")
    print("=" * 60)
    print("1. 超级三角形构建：")
    print("   - 原问题：三角形不够大，有些点在外面")
    print("   - 修正：计算点集中心，构建足够大的三角形")
    print("   - 方法：三角形外接圆半径 > 点集最大半径 × 2")
    print()
    print("2. 点定位算法：")
    print("   - 使用重心坐标法判断点是否在三角形内")
    print("   - 公式：α = ((y2-y3)(x-x3) + (x3-x2)(y-y3)) / denom")
    print("   - 点在内当且仅当 α≥0, β≥0, γ≥0")
    print()
    print("3. 验证方法：")
    print("   - 构建后立即验证所有点是否在超级三角形内")
    print("   - 如果有在外面的点，扩大超级三角形重新构建")


# 运行修正后的演示
print("正在演示正确的超级三角形构建...")
demonstrate_correct_super_triangle()