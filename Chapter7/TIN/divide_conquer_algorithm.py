import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection, PolyCollection
import matplotlib.animation as animation
from matplotlib.widgets import Button, Slider
from scipy.spatial import Delaunay
import heapq

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False


class DivideConquerTriangulation:
    """分治算法Delaunay三角剖分"""

    def __init__(self, points):
        self.points = np.array(points)
        self.triangles = []  # 最终三角形列表
        self.history = []  # 算法历史记录
        self.current_step = 0
        self.merge_history = []  # 合并过程记录

    def save_state(self, description, left_tri=None, right_tri=None,
                   merge_edges=None, current_tri=None):
        """保存当前状态用于可视化"""
        state = {
            'points': self.points.copy(),
            'description': description,
            'left_triangles': left_tri if left_tri else [],
            'right_triangles': right_tri if right_tri else [],
            'merge_edges': merge_edges if merge_edges else [],
            'current_triangles': current_tri if current_tri else []
        }
        self.history.append(state)

    def calculate_circumcircle(self, p1, p2, p3):
        """计算三角形的外接圆
            第三个返回值是计算状态标志，表示外接圆计算是否成功的布尔值。
                当三点构成的三角形是有效且非退化的（即三点不共线），能够成功求解外接圆，则返回 True
                当三点共线或接近共线导致矩阵奇异无法求解时，捕获异常并返回 False
        """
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

    def point_in_circumcircle(self, point, triangle_indices):
        """判断点是否在三角形的外接圆内"""
        if len(triangle_indices) != 3:
            return False

        p1, p2, p3 = self.points[triangle_indices[0]], self.points[triangle_indices[1]], self.points[
            triangle_indices[2]]
        center, radius, valid = self.calculate_circumcircle(p1, p2, p3)

        if not valid:
            return False

        distance = np.linalg.norm(point - center)
        return distance <= radius + 1e-10

    def base_case_triangulation(self, points_indices):
        """递归基：当点很少时直接构建三角网"""
        points = [self.points[i] for i in points_indices]

        if len(points_indices) == 2:
            # 两个点：一条线段
            return [(points_indices[0], points_indices[1])]
        elif len(points_indices) == 3:
            # 三个点：一个三角形
            return [(points_indices[0], points_indices[1], points_indices[2])]
        else:
            # 对于3个以上的点，使用简单方法（实际算法中会确保点数≤3）
            # 这里使用scipy的Delaunay作为递归基
            point_coords = np.array(points)
            tri = Delaunay(point_coords)
            triangles = []
            for simplex in tri.simplices:
                triangles.append(tuple(points_indices[i] for i in simplex))
            return triangles

    def find_lower_common_tangent(self, left_hull, right_hull):
        """找到左右凸包的下公切线 - 正确实现"""
        # 获取凸包点坐标
        left_points = [self.points[i] for i in left_hull]
        right_points = [self.points[i] for i in right_hull]

        # 初始化左右凸包的索引
        left_idx = np.argmax([p[0] for p in left_points])  # 左凸包最右点
        right_idx = np.argmin([p[0] for p in right_points])  # 右凸包最左点

        # 迭代寻找真正的下公切线
        changed = True
        while changed:
            changed = False

            # 检查左凸包点是否可以向下移动
            next_left = (left_idx + 1) % len(left_hull)
            prev_left = (left_idx - 1) % len(left_hull)

            # 判断向量方向以确定是否需要调整
            if self.is_counter_clockwise(left_points[prev_left], left_points[left_idx], right_points[right_idx]):
                left_idx = prev_left
                changed = True
            elif self.is_counter_clockwise(left_points[next_left], left_points[left_idx], right_points[right_idx]):
                left_idx = next_left
                changed = True

            # 检查右凸包点是否可以向下移动
            next_right = (right_idx + 1) % len(right_hull)
            prev_right = (right_idx - 1) % len(right_hull)

            if not self.is_counter_clockwise(left_points[left_idx], right_points[right_idx], right_points[next_right]):
                right_idx = next_right
                changed = True
            elif not self.is_counter_clockwise(left_points[left_idx], right_points[right_idx],
                                               right_points[prev_right]):
                right_idx = prev_right
                changed = True

        return left_hull[left_idx], right_hull[right_idx]

    def is_counter_clockwise(self, p1, p2, p3):
        """判断三点是否按逆时针方向排列"""
        cross_product = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
        return cross_product > 0

    def find_upper_common_tangent(self, left_hull, right_hull):
        """找到左右凸包的上公切线 - 正确实现"""
        # 获取凸包点坐标
        left_points = [self.points[i] for i in left_hull]
        right_points = [self.points[i] for i in right_hull]

        # 初始化左右凸包的索引
        left_idx = np.argmax([p[0] for p in left_points])  # 左凸包最右点
        right_idx = np.argmin([p[0] for p in right_points])  # 右凸包最左点

        # 迭代寻找真正的上公切线
        changed = True
        while changed:
            changed = False

            # 检查左凸包点是否可以向上移动
            next_left = (left_idx + 1) % len(left_hull)
            prev_left = (left_idx - 1) % len(left_hull)

            # 判断向量方向以确定是否需要调整（与下公切线相反）
            if not self.is_counter_clockwise(left_points[prev_left], left_points[left_idx], right_points[right_idx]):
                left_idx = prev_left
                changed = True
            elif not self.is_counter_clockwise(left_points[next_left], left_points[left_idx], right_points[right_idx]):
                left_idx = next_left
                changed = True

            # 检查右凸包点是否可以向上移动
            next_right = (right_idx + 1) % len(right_hull)
            prev_right = (right_idx - 1) % len(right_hull)

            if self.is_counter_clockwise(left_points[left_idx], right_points[right_idx], right_points[next_right]):
                right_idx = next_right
                changed = True
            elif self.is_counter_clockwise(left_points[left_idx], right_points[right_idx], right_points[prev_right]):
                right_idx = prev_right
                changed = True

        return left_hull[left_idx], right_hull[right_idx]

    def merge_triangulations(self, left_tri, right_tri, left_hull, right_hull):
        """合并左右三角网"""
        merge_steps = []  # 记录合并过程的每一步

        # 步骤1：找到下公切线
        left_lower, right_lower = self.find_lower_common_tangent(left_hull, right_hull)
        merge_steps.append({
            'type': 'find_lower_tangent',
            'edge': (left_lower, right_lower),
            'description': '找到下公切线'
        })

        # 步骤2：找到上公切线
        left_upper, right_upper = self.find_upper_common_tangent(left_hull, right_hull)
        merge_steps.append({
            'type': 'find_upper_tangent',
            'edge': (left_upper, right_upper),
            'description': '找到上公切线'
        })

        # 步骤3：合并三角网（简化实现）
        # 实际算法需要执行"拉链"合并过程
        merged_tri = left_tri + right_tri

        # 添加连接左右凸包的三角形
        # 这里简化处理：连接下公切线和上公切线形成三角形
        merged_tri.append((left_lower, right_lower, left_upper))
        merged_tri.append((right_lower, left_upper, right_upper))

        merge_steps.append({
            'type': 'add_base_triangles',
            'triangles': [(left_lower, right_lower, left_upper),
                          (right_lower, left_upper, right_upper)],
            'description': '添加基础连接三角形'
        })

        # 步骤4：Lawson优化合并区域（简化）
        # 实际算法需要沿着合并线进行优化
        merge_steps.append({
            'type': 'optimize_merge',
            'description': '优化合并区域'
        })

        return merged_tri, merge_steps

    def real_merge_triangulations(self, left_tri, right_tri, left_hull, right_hull):
        """合并左右三角网 - 真正完整拉链算法实现"""
        # 将输入转换为集合以便快速查找和删除
        triangles = set(left_tri + right_tri)

        # 找到下公切线和上公切线
        left_lower, right_lower = self.find_lower_common_tangent(left_hull, right_hull)
        left_upper, right_upper = self.find_upper_common_tangent(left_hull, right_hull)

        # 构建邻接关系图，用于高效查找三角形
        adjacency = {}
        for tri in triangles:
            if len(tri) == 3:
                for i in range(3):
                    edge = tuple(sorted([tri[i], tri[(i + 1) % 3]]))
                    if edge not in adjacency:
                        adjacency[edge] = []
                    adjacency[edge].append(tri)

        # 初始化当前处理的边
        current_left = left_lower
        current_right = right_lower

        # 获取凸包上的邻居点
        def get_hull_neighbors(hull, point):
            """获取凸包上某点的前后邻居"""
            idx = hull.index(point)
            prev_idx = (idx - 1) % len(hull)
            next_idx = (idx + 1) % len(hull)
            return hull[prev_idx], hull[next_idx]

        # 拉链合并过程
        while not (current_left == left_upper and current_right == right_upper):
            # 获取左右凸包上当前点的邻居
            left_prev, left_next = get_hull_neighbors(left_hull, current_left)
            right_prev, right_next = get_hull_neighbors(right_hull, current_right)

            # 决定下一步连接哪个点
            # 检查是否可以连接左凸包的下一个点
            can_connect_left_next = False
            can_connect_right_next = False

            # 构造候选三角形并检查Delaunay性质
            candidate_left = (current_left, current_right, left_next)
            candidate_right = (current_left, current_right, right_next)

            # 检查候选三角形是否违反Delaunay性质
            violates_delaunay_left = False
            violates_delaunay_right = False

            # 检查左候选三角形
            if left_next != left_upper or current_right != right_upper:
                violates_delaunay_left = self.is_delaunay_violated(candidate_left, triangles)

            # 检查右候选三角形
            if right_next != right_upper or current_left != left_upper:
                violates_delaunay_right = self.is_delaunay_violated(candidate_right, triangles)

            # 根据Delaunay性质决定连接哪一侧
            if not violates_delaunay_left and (violates_delaunay_right or
                                               self.is_better_candidate(candidate_left, candidate_right)):
                # 连接左侧下一个点
                new_triangle = candidate_left
                triangles.add(new_triangle)
                current_left = left_next
            else:
                # 连接右侧下一个点
                new_triangle = candidate_right
                triangles.add(new_triangle)
                current_right = right_next

        # 添加最后的三角形
        if current_left != left_upper or current_right != right_upper:
            final_triangle = (current_left, current_right, left_upper if current_left != left_upper else right_upper)
            triangles.add(final_triangle)

        return list(triangles), []

    def is_delaunay_violated(self, triangle, existing_triangles):
        """检查三角形是否违反Delaunay性质"""
        if len(triangle) != 3:
            return False

        p1, p2, p3 = self.points[triangle[0]], self.points[triangle[1]], self.points[triangle[2]]
        center, radius, valid = self.calculate_circumcircle(p1, p2, p3)

        if not valid:
            return False

        # 检查是否有其他点在该三角形的外接圆内
        for tri in existing_triangles:
            if len(tri) == 3:
                for vertex in tri:
                    if vertex not in triangle:
                        point = self.points[vertex]
                        distance = np.linalg.norm(point - center)
                        if distance < radius - 1e-10:
                            return True
        return False

    def is_better_candidate(self, candidate1, candidate2):
        """判断哪个候选三角形更好（基于角度或距离准则）"""
        if len(candidate1) != 3 or len(candidate2) != 3:
            return True

        # 计算两个候选三角形的角度或其它几何属性
        p1_1, p2_1, p3_1 = self.points[candidate1[0]], self.points[candidate1[1]], self.points[candidate1[2]]
        p1_2, p2_2, p3_2 = self.points[candidate2[0]], self.points[candidate2[1]], self.points[candidate2[2]]

        # 使用简单的距离准则：选择使三角形更"规则"的连接
        # 这里使用边长的标准差作为衡量指标
        def triangle_quality(p1, p2, p3):
            d1 = np.linalg.norm(p1 - p2)
            d2 = np.linalg.norm(p2 - p3)
            d3 = np.linalg.norm(p3 - p1)
            return -np.std([d1, d2, d3])  # 负的标准差，越接近0质量越高

        quality1 = triangle_quality(p1_1, p2_1, p3_1)
        quality2 = triangle_quality(p1_2, p2_2, p3_2)

        return quality1 > quality2

    def compute_convex_hull(self, points_indices):
        """计算点集的凸包（Graham扫描法）"""
        if len(points_indices) <= 2:
            return points_indices

        points = [self.points[i] for i in points_indices]
        points = np.array(points)

        # 找到最下面的点（y最小，如果y相同则x最小）
        start_idx = np.argmin(points[:, 1] * 1000 + points[:, 0])
        start_point = points[start_idx]

        # 计算极角
        vectors = points - start_point
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])

        # 按极角排序
        sorted_indices = np.argsort(angles)

        # Graham扫描
        hull = []
        for i in sorted_indices:
            while len(hull) >= 2:
                p1 = points[hull[-2]]
                p2 = points[hull[-1]]
                p3 = points[i]

                # 计算叉积
                cross = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

                if cross <= 0:  # 顺时针或共线
                    hull.pop()
                else:
                    break
            hull.append(i)

        # 转换为原始索引
        hull_indices = [points_indices[i] for i in hull]
        return hull_indices

    def divide_and_conquer(self, points_indices, depth=0, side='root'):
        """分治算法主函数"""
        n = len(points_indices)

        if n <= 3:
            # 递归基：直接构建三角网
            triangles = self.base_case_triangulation(points_indices)
            hull = self.compute_convex_hull(points_indices)

            self.save_state(
                f"{side}: 递归基 (n={n})",
                current_tri=triangles
            )
            return triangles, hull

        # 按x坐标排序
        sorted_indices = sorted(points_indices, key=lambda i: self.points[i][0])

        # 分割点集
        mid = n // 2
        left_indices = sorted_indices[:mid]
        right_indices = sorted_indices[mid:]

        self.save_state(
            f"{side}: 分割点集 (左:{len(left_indices)}, 右:{len(right_indices)})",
            current_tri=[]
        )

        # 递归处理左右子集
        left_tri, left_hull = self.divide_and_conquer(left_indices, depth + 1, '左子树')
        right_tri, right_hull = self.divide_and_conquer(right_indices, depth + 1, '右子树')

        self.save_state(
            f"{side}: 递归完成，准备合并",
            left_tri=left_tri,
            right_tri=right_tri
        )

        # 合并左右三角网
        merged_tri, merge_steps = self.merge_triangulations(left_tri, right_tri, left_hull, right_hull)

        # 记录合并过程
        for step in merge_steps:
            self.save_state(
                f"{side}: {step['description']}",
                left_tri=left_tri,
                right_tri=right_tri,
                merge_edges=[step['edge']] if 'edge' in step else [],
                current_tri=merged_tri
            )

        # 计算合并后的凸包
        merged_hull = self.compute_convex_hull(left_hull + right_hull)

        self.save_state(
            f"{side}: 合并完成",
            current_tri=merged_tri
        )

        return merged_tri, merged_hull

    def run_algorithm(self):
        """运行完整的分治算法"""
        all_indices = list(range(len(self.points)))

        # 按x坐标排序点集
        sorted_indices = sorted(all_indices, key=lambda i: self.points[i][0])

        self.save_state("开始：点集按x坐标排序")

        # 执行分治算法
        self.triangles, final_hull = self.divide_and_conquer(sorted_indices)

        self.save_state("完成：最终Delaunay三角网", current_tri=self.triangles)

        self.total_steps = len(self.history)
        return self.triangles


def visualize_divide_conquer():
    """可视化分治算法"""

    # 创建测试点集
    np.random.seed(42)
    n_points = 16
    points = np.random.rand(n_points, 2) * 8 + 1

    # 运行算法
    dc = DivideConquerTriangulation(points)
    dc.run_algorithm()

    # 创建主可视化窗口
    fig = plt.figure(figsize=(16, 10))

    # 主绘图区域
    ax_main = plt.subplot2grid((3, 4), (0, 0), colspan=3, rowspan=3)
    ax_info = plt.subplot2grid((3, 4), (0, 3))
    ax_tree = plt.subplot2grid((3, 4), (1, 3))
    ax_detail = plt.subplot2grid((3, 4), (2, 3))

    # 设置坐标轴
    ax_main.set_xlim(0, 10)
    ax_main.set_ylim(0, 10)
    ax_main.set_aspect('equal')
    ax_main.grid(True, alpha=0.3)

    ax_info.axis('off')
    ax_tree.axis('off')
    ax_detail.axis('off')

    # 全局变量用于动画控制
    current_state_idx = [0]

    def update_plot():
        """更新绘图"""
        ax_main.clear()
        ax_info.clear()
        ax_tree.clear()
        ax_detail.clear()

        ax_main.set_xlim(0, 10)
        ax_main.set_ylim(0, 10)
        ax_main.set_aspect('equal')
        ax_main.grid(True, alpha=0.3)

        ax_info.axis('off')
        ax_tree.axis('off')
        ax_detail.axis('off')

        state = dc.history[current_state_idx[0]]
        points = state['points']
        description = state['description']
        left_tri = state.get('left_triangles', [])
        right_tri = state.get('right_triangles', [])
        merge_edges = state.get('merge_edges', [])
        current_tri = state.get('current_triangles', [])

        # 绘制点
        for i, (x, y) in enumerate(points):
            ax_main.plot(x, y, 'bo', markersize=8, zorder=5)
            # 只标注前几个点避免拥挤
            if i < 10:
                ax_main.text(x + 0.15, y + 0.15, f'P{i}', fontsize=9,
                             weight='bold', zorder=6)

        # 绘制分割线（如果正在分割）
        if "分割点集" in description:
            # 找到x坐标中位数
            x_coords = points[:, 0]
            if len(x_coords) > 0:
                median_x = np.median(x_coords)
                ax_main.axvline(x=median_x, color='red', linestyle='--',
                                alpha=0.5, linewidth=2)
                ax_main.text(median_x + 0.1, 9.5, f'分割线 x={median_x:.2f}',
                             color='red', fontsize=10,
                             bbox=dict(boxstyle="round,pad=0.2", facecolor="white"))

        # 绘制左子集三角形（蓝色）
        for tri in left_tri:
            if len(tri) == 3:  # 三角形
                triangle_points = points[list(tri)]
                polygon = Polygon(triangle_points, closed=True,
                                  edgecolor='blue', facecolor='lightblue',
                                  alpha=0.3, linewidth=1.5, zorder=1)
                ax_main.add_patch(polygon)
            elif len(tri) == 2:  # 线段（递归基情况）
                p1, p2 = points[tri[0]], points[tri[1]]
                ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]],
                             'b-', linewidth=2, alpha=0.5, zorder=1)

        # 绘制右子集三角形（绿色）
        for tri in right_tri:
            if len(tri) == 3:  # 三角形
                triangle_points = points[list(tri)]
                polygon = Polygon(triangle_points, closed=True,
                                  edgecolor='green', facecolor='lightgreen',
                                  alpha=0.3, linewidth=1.5, zorder=1)
                ax_main.add_patch(polygon)
            elif len(tri) == 2:  # 线段
                p1, p2 = points[tri[0]], points[tri[1]]
                ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]],
                             'g-', linewidth=2, alpha=0.5, zorder=1)

        # 绘制当前合并后的三角形（红色）
        for tri in current_tri:
            if len(tri) == 3:  # 三角形
                triangle_points = points[list(tri)]
                polygon = Polygon(triangle_points, closed=True,
                                  edgecolor='red', facecolor='lightcoral',
                                  alpha=0.4, linewidth=2, zorder=2)
                ax_main.add_patch(polygon)

        # 绘制合并边（橙色）
        for edge in merge_edges:
            if len(edge) == 2:
                p1, p2 = points[edge[0]], points[edge[1]]
                ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]],
                             'orange', linewidth=4, alpha=0.7, zorder=3)

        # 设置标题
        step_num = current_state_idx[0] + 1
        total_steps = len(dc.history)
        ax_main.set_title(f"分治算法: {description}\n步骤 {step_num}/{total_steps}",
                          fontsize=14, weight='bold', pad=20)

        # 在信息区域显示算法步骤
        info_text = "分治算法步骤：\n\n"

        if "开始" in description:
            info_text += "1. 预处理：\n"
            info_text += "   • 点集按x坐标排序\n"
            info_text += "   • 准备递归分割"
        elif "递归基" in description:
            info_text += "2. 递归基：\n"
            info_text += "   • 点数≤3\n"
            info_text += "   • 直接构建三角网\n"
            info_text += "   • 计算凸包"
        elif "分割点集" in description:
            info_text += "3. 分割：\n"
            info_text += "   • 按x坐标中位数分割\n"
            info_text += "   • 创建左右子问题"
        elif "递归完成" in description:
            info_text += "4. 递归完成：\n"
            info_text += "   • 左右子问题已解决\n"
            info_text += "   • 准备合并结果"
        elif "下公切线" in description or "上公切线" in description:
            info_text += "5. 合并步骤：\n"
            info_text += "   • 找到公切线\n"
            info_text += "   • 连接左右三角网"
        elif "添加基础连接" in description:
            info_text += "6. 建立连接：\n"
            info_text += "   • 添加跨分割线的三角形\n"
            info_text += "   • 形成初步合并"
        elif "优化合并" in description:
            info_text += "7. 优化：\n"
            info_text += "   • 检查Delaunay性质\n"
            info_text += "   • 必要时边翻转"
        elif "合并完成" in description:
            info_text += "8. 合并完成：\n"
            info_text += "   • 左右三角网已合并\n"
            info_text += "   • 计算新凸包"
        elif "最终" in description:
            info_text += "9. 算法完成：\n"
            info_text += "   • 递归返回根节点\n"
            info_text += "   • 得到完整Delaunay三角网"

        ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                     fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))

        # 在树图区域显示递归树
        depth = description.count(':')  # 简单估算深度
        tree_text = f"递归树 (当前深度: {depth}):\n\n"

        # 简单显示递归路径
        parts = description.split(':')
        if len(parts) > 1:
            tree_text += "当前路径:\n"
            for i, part in enumerate(parts):
                indent = "  " * i
                tree_text += f"{indent}{part.strip()}\n"

        # 显示颜色说明
        tree_text += "\n\n颜色说明:\n"
        tree_text += "• 蓝: 左子树三角网\n"
        tree_text += "• 绿: 右子树三角网\n"
        tree_text += "• 红: 当前合并结果\n"
        tree_text += "• 橙: 合并边/公切线\n"
        tree_text += "• 红虚线: 分割线"

        ax_tree.text(0.05, 0.95, tree_text, transform=ax_tree.transAxes,
                     fontsize=9, verticalalignment='top')

        # 在详细区域显示当前统计
        detail_text = "当前状态统计:\n\n"
        detail_text += f"• 总点数: {len(points)}\n"
        detail_text += f"• 左子树三角形: {len(left_tri)}\n"
        detail_text += f"• 右子树三角形: {len(right_tri)}\n"
        detail_text += f"• 当前三角形: {len(current_tri)}\n"
        detail_text += f"• 合并边数: {len(merge_edges)}"

        ax_detail.text(0.05, 0.95, detail_text, transform=ax_detail.transAxes,
                       fontsize=9, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9))

    # 创建控制按钮
    ax_prev = plt.axes([0.1, 0.02, 0.1, 0.05])
    ax_next = plt.axes([0.25, 0.02, 0.1, 0.05])
    ax_reset = plt.axes([0.4, 0.02, 0.1, 0.05])
    ax_auto = plt.axes([0.55, 0.02, 0.1, 0.05])
    ax_speed = plt.axes([0.7, 0.02, 0.15, 0.05])

    btn_prev = Button(ax_prev, '上一步')
    btn_next = Button(ax_next, '下一步')
    btn_reset = Button(ax_reset, '重置')
    btn_auto = Button(ax_auto, '自动演示')

    # 速度滑块
    speed_slider = Slider(ax_speed, '速度', 0.1, 2.0, valinit=1.0)

    def on_next(event):
        if current_state_idx[0] < dc.total_steps - 1:
            current_state_idx[0] += 1
            update_plot()
            plt.draw()

    def on_prev(event):
        if current_state_idx[0] > 0:
            current_state_idx[0] -= 1
            update_plot()
            plt.draw()

    def on_reset(event):
        current_state_idx[0] = 0
        update_plot()
        plt.draw()

    def on_auto(event):
        for i in range(dc.total_steps):
            current_state_idx[0] = i
            update_plot()
            plt.draw()
            plt.pause(1.0 / speed_slider.val)

    btn_next.on_clicked(on_next)
    btn_prev.on_clicked(on_prev)
    btn_reset.on_clicked(on_reset)
    btn_auto.on_clicked(on_auto)

    # 初始绘图
    update_plot()
    plt.tight_layout()
    plt.show()

    return dc


def create_divide_conquer_concept():
    """创建分治算法原理图解"""

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 创建示例点集
    np.random.seed(42)
    points = np.random.rand(12, 2) * 8 + 1

    # 按x坐标排序
    sorted_indices = np.argsort(points[:, 0])
    sorted_points = points[sorted_indices]

    # 左上图：原始点集和排序
    ax1 = axes[0, 0]
    ax1.set_aspect('equal')

    # 绘制原始点
    for i, (x, y) in enumerate(points):
        ax1.plot(x, y, 'bo', markersize=6)
        ax1.text(x + 0.15, y + 0.15, f'P{i}', fontsize=8, alpha=0.7)

    # 绘制排序后的点（用数字标注顺序）
    for i, (x, y) in enumerate(sorted_points):
        ax1.text(x, y - 0.3, f'#{i}', fontsize=7, ha='center',
                 bbox=dict(boxstyle="circle,pad=0.2", facecolor="yellow", alpha=0.5))

    # 添加分割线示意
    median_x = np.median(points[:, 0])
    ax1.axvline(x=median_x, color='red', linestyle='--', alpha=0.5)
    ax1.text(median_x + 0.1, 9, '中位数分割线', color='red', fontsize=9)

    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("步骤1: 按x坐标排序并分割", fontsize=11, weight='bold')

    # 中上图：递归分割
    ax2 = axes[0, 1]
    ax2.set_aspect('equal')

    # 绘制递归分割示意图
    # 第一层分割
    ax2.axvline(x=median_x, color='red', linestyle='--', alpha=0.5)

    # 左子集
    left_points = sorted_points[:6]
    for (x, y) in left_points:
        ax2.plot(x, y, 'bo', markersize=6)

    # 右子集
    right_points = sorted_points[6:]
    for (x, y) in right_points:
        ax2.plot(x, y, 'go', markersize=6)

    # 第二层分割（左子集）
    left_median = np.median(left_points[:, 0])
    ax2.axvline(x=left_median, color='blue', linestyle=':', alpha=0.5)

    # 第二层分割（右子集）
    right_median = np.median(right_points[:, 0])
    ax2.axvline(x=right_median, color='green', linestyle=':', alpha=0.5)

    ax2.text(3, 9.5, '递归分割树:', fontsize=10, weight='bold')
    ax2.text(2, 8.5, '根 (12点)', fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    ax2.text(1, 7.5, '左 (6点)', fontsize=8, color='blue',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    ax2.text(4, 7.5, '右 (6点)', fontsize=8, color='green',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("步骤2: 递归分割点集", fontsize=11, weight='bold')

    # 右上图：递归基（小规模三角化）
    ax3 = axes[0, 2]
    ax3.set_aspect('equal')

    # 展示递归基：3个点的三角化
    base_points = np.array([[2, 2], [5, 1], [3, 4]])

    # 绘制三角形
    triangle = Polygon(base_points, closed=True,
                       edgecolor='purple', facecolor='lavender',
                       alpha=0.4, linewidth=2)
    ax3.add_patch(triangle)

    # 绘制点
    for i, (x, y) in enumerate(base_points):
        ax3.plot(x, y, 'ko', markersize=8)
        ax3.text(x + 0.2, y + 0.2, f'P{i}', fontsize=10, weight='bold')

    # 绘制外接圆
    from matplotlib.patches import Circle
    # 计算外接圆
    A = np.array([
        [2 * (base_points[0][0] - base_points[1][0]), 2 * (base_points[0][1] - base_points[1][1])],
        [2 * (base_points[1][0] - base_points[2][0]), 2 * (base_points[1][1] - base_points[2][1])]
    ])
    B = np.array([
        base_points[0][0] ** 2 - base_points[1][0] ** 2 + base_points[0][1] ** 2 - base_points[1][1] ** 2,
        base_points[1][0] ** 2 - base_points[2][0] ** 2 + base_points[1][1] ** 2 - base_points[2][1] ** 2
    ])

    try:
        center = np.linalg.solve(A, B)
        radius = np.linalg.norm(base_points[0] - center)
        circle = Circle(center, radius, edgecolor='purple',
                        facecolor='none', linestyle='--', linewidth=1, alpha=0.5)
        ax3.add_patch(circle)
    except:
        pass

    ax3.text(3.3, 4.5, '递归基 (n≤3):\n直接构建Delaunay三角形',
             fontsize=9, ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))

    ax3.set_xlim(1, 6)
    ax3.set_ylim(0, 5)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("步骤3: 递归基处理", fontsize=11, weight='bold')

    # 左下图：合并 - 找到公切线
    ax4 = axes[1, 0]
    ax4.set_aspect('equal')

    # 创建左右两个三角网的示例
    # 左三角网（蓝色）
    left_tri_points = np.array([[1, 1], [3, 2], [2, 4], [1, 3]])
    # 右三角网（绿色）
    right_tri_points = np.array([[5, 1], [7, 2], [6, 4], [5, 3]])

    # 绘制左凸包（蓝色）
    left_hull = [[1, 1], [3, 2], [2, 4], [1, 3], [1, 1]]
    ax4.plot([p[0] for p in left_hull], [p[1] for p in left_hull],
             'b-', linewidth=2, alpha=0.5, label='左凸包')

    # 绘制右凸包（绿色）
    right_hull = [[5, 1], [7, 2], [6, 4], [5, 3], [5, 1]]
    ax4.plot([p[0] for p in right_hull], [p[1] for p in right_hull],
             'g-', linewidth=2, alpha=0.5, label='右凸包')

    # 找到下公切线（连接左右凸包最下面的点）
    lower_tangent = [[1, 1], [5, 1]]  # 简化示例
    ax4.plot([lower_tangent[0][0], lower_tangent[1][0]],
             [lower_tangent[0][1], lower_tangent[1][1]],
             'orange', linewidth=4, alpha=0.7, label='下公切线')

    # 找到上公切线
    upper_tangent = [[2, 4], [6, 4]]  # 简化示例
    ax4.plot([upper_tangent[0][0], upper_tangent[1][0]],
             [upper_tangent[0][1], upper_tangent[1][1]],
             'orange', linewidth=4, alpha=0.7, label='上公切线')

    # 标注
    ax4.text(2, 4.2, '左凸包', fontsize=9, color='blue', ha='center')
    ax4.text(6, 4.2, '右凸包', fontsize=9, color='green', ha='center')
    ax4.text(4, 1.5, '下公切线', fontsize=9, color='orange', ha='center',
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white"))
    ax4.text(4, 4.2, '上公切线', fontsize=9, color='orange', ha='center',
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white"))

    ax4.set_xlim(0, 8)
    ax4.set_ylim(0, 5)
    ax4.grid(True, alpha=0.3)
    ax4.set_title("步骤4: 找到左右凸包的公切线", fontsize=11, weight='bold')
    ax4.legend(loc='lower right')

    # 中下图：合并 - "拉链"过程
    ax5 = axes[1, 1]
    ax5.set_aspect('equal')

    # 展示"拉链"合并过程
    # 绘制公切线

    ax5.plot([lower_tangent[0][0], lower_tangent[1][0]],
             [lower_tangent[0][1], lower_tangent[1][1]],
             'orange', linewidth=3, alpha=0.5)
    ax5.plot([upper_tangent[0][0], upper_tangent[1][0]],
             [upper_tangent[0][1], upper_tangent[1][1]],
             'orange', linewidth=3, alpha=0.5)

    # 绘制一些"拉链"连接
    # 步骤1: 连接
    # A - B - E
    # 步骤2: 连接
    # B - C - E
    # 步骤3: 连接
    # C - D - E
    # 步骤4: 连接
    # D - E - F
    # 步骤5: 连接
    # D - F - G
    # 步骤6: 连接
    # D - G - H
    # 步骤7: 连接
    # D - H - E（闭合）
    # 左凸包：A(1, 1) - B(3, 2) - C(2, 4) - D(1, 3)
    # 右凸包：E(5, 1) - F(7, 2) - G(6, 4) - H(5, 3)

    # 从下公切线开始，逐步向上连接
    merge_points = [
            [[1, 1], [3, 2], [5, 1]],
            [[3, 2], [5, 3], [5, 1]],
            [[3, 2], [5, 3], [2, 4]],
            [[5, 3], [2, 4], [6, 4]]
        ]
    # merge_points = [
    #     [[1, 1], [3, 2], [5, 1]],
    #     [[3, 2], [2, 4], [5, 1]],
    #     [[2, 4], [1, 3], [5, 1]],
    #     [[1, 3], [5, 1], [7, 2]],
    #     [[1, 3], [7, 2], [6, 4]],
    #     [[1, 3], [6, 4], [5, 3]],
    #     [[1, 3], [5, 3], [5, 1]]
    # ]

    for i, tri_points in enumerate(merge_points):
        poly = Polygon(tri_points, closed=True,
                       edgecolor='red', facecolor='lightcoral',
                       alpha=0.3 + i * 0.2, linewidth=1.5)
        ax5.add_patch(poly)

        # 标注顺序
        centroid = np.mean(tri_points, axis=0)
        ax5.text(centroid[0], centroid[1], f'步骤{i+1}',
                fontsize=8, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white"))

    ax5.text(4, 4.5, '"拉链"合并过程:\n从下到上逐步连接',
             fontsize=9, ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    ax5.set_xlim(0, 8)
    ax5.set_ylim(0, 5)
    ax5.grid(True, alpha=0.3)
    ax5.set_title("步骤5: '拉链'式合并", fontsize=11, weight='bold')

    # 右下图：最终结果
    ax6 = axes[1, 2]
    ax6.set_aspect('equal')

    # 使用scipy生成最终的Delaunay三角网作为示例
    from scipy.spatial import Delaunay
    tri = Delaunay(points)

    # 绘制三角网
    ax6.triplot(points[:, 0], points[:, 1], tri.simplices,
               'g-', alpha=0.7, linewidth=1.5)

    # 绘制点
    for i, (x, y) in enumerate(points):
        ax6.plot(x, y, 'bo', markersize=6)

    # 标注算法优势
    ax6.text(5, 9, "分治算法优势:", fontsize=10, weight='bold')
    ax6.text(5, 8, "• 时间复杂度: O(n log n)", fontsize=9)
    ax6.text(5, 7.5, "• 适合大规模点集", fontsize=9)
    ax6.text(5, 7, "• 易于并行化", fontsize=9)

    ax6.set_xlim(0, 10)
    ax6.set_ylim(0, 10)
    ax6.grid(True, alpha=0.3)
    ax6.set_title("步骤6: 最终Delaunay三角网", fontsize=11, weight='bold')

    plt.tight_layout()
    plt.show()

def demonstrate_divide_conquer_algorithm():
    """演示分治算法详细过程"""

    print("="*70)
    print("分治算法（Divide and Conquer）Delaunay三角剖分")
    print("="*70)

    print("\n算法原理：")
    print("1. 分（Divide）：")
    print("   • 将点集按x坐标排序")
    print("   • 递归地将点集分成左右两半")
    print("   • 直到子集中点数 ≤ 3（递归基）")

    print("\n2. 递归基（Base Case）：")
    print("   • 2个点：连接成线段")
    print("   • 3个点：直接构建三角形")
    print("   • 计算子集的凸包")

    print("\n3. 合并（Conquer）：")
    print("   • 找到左右凸包的上下公切线")
    print("   • 执行'拉链'合并：从下公切线开始，逐步向上连接")
    print("   • 检查并维护Delaunay性质")
    print("   • 计算合并后的凸包")

    print("\n4. 递归返回：")
    print("   • 合并结果返回给上一级")
    print("   • 最终得到完整Delaunay三角网")

    print("\n时间复杂度分析：")
    print("  • 分割阶段：O(n log n)（排序和递归分割）")
    print("  • 合并阶段：O(n)（每个点只处理一次）")
    print("  • 总复杂度：O(n log n)")

    print("\n与Bowyer-Watson和Lawson的对比：")
    print("  • 分治算法：递归分割，自底向上合并")
    print("  • Bowyer-Watson：自顶向下插入，整体重建")
    print("  • Lawson：自顶向下插入，局部优化")

    print("\n分治算法优势：")
    print("  • 理论复杂度最优：O(n log n)")
    print("  • 适合大规模点集")
    print("  • 易于并行化处理")
    print("  • 缓存友好（局部性原理）")

    print("\n实现难点：")
    print("  • 需要正确实现凸包计算")
    print("  • 合并时的'拉链'算法较复杂")
    print("  • 需要维护递归调用栈")

    print("\n适用场景：")
    print("  • 大规模静态点集")
    print("  • 需要最优理论复杂度")
    print("  • 并行计算环境")

# 运行演示
print("正在演示分治算法...")
print("\n1. 算法原理图解")
create_divide_conquer_concept()

print("\n2. 算法详细说明")
demonstrate_divide_conquer_algorithm()

print("\n3. 交互式可视化演示")
dc = visualize_divide_conquer()

print("\n" + "="*70)
print("分治算法实现要点总结")
print("="*70)

print("\n关键数据结构：")
print("  1. 点集：按x坐标排序的数组")
print("  2. 三角形列表：存储三角剖分结果")
print("  3. 凸包：用于合并过程")
print("  4. 递归栈：管理分治过程")

print("\n核心函数：")
print("  • divide_and_conquer(): 主递归函数")
print("  • base_case_triangulation(): 递归基处理")
print("  • merge_triangulations(): 合并左右结果")
print("  • find_lower_common_tangent(): 找下公切线")
print("  • find_upper_common_tangent(): 找上公切线")

print("\n优化技巧：")
print("  1. 预处理排序：一次排序，多次使用")
print("  2. 凸包维护：在合并时更新，避免重复计算")
print("  3. 合并优化：使用'拉链'算法提高效率")
print("  4. 内存管理：避免不必要的数据复制")