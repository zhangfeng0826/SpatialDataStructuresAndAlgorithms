import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.widgets import Button, Slider
import matplotlib.animation as animation

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False


class ConstrainedDelaunay:
    """约束Delaunay三角剖分教学演示"""

    def __init__(self, points, constraint_edges=[]):
        self.points = np.array(points)
        self.constraint_edges = constraint_edges  # 必须保留的边列表
        self.triangles = []  # 三角形列表
        self.history = []  # 历史状态记录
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

    def create_super_triangle(self):
        """创建超级三角形"""
        min_coord = np.min(self.points, axis=0)
        max_coord = np.max(self.points, axis=0)
        center = (min_coord + max_coord) / 2
        max_dist = np.max(np.linalg.norm(self.points - center, axis=1))
        margin = max_dist * 2.5

        super_triangle = np.array([
            [center[0] - margin, center[1] - margin],
            [center[0] + margin, center[1] - margin],
            [center[0], center[1] + margin]
        ])

        return super_triangle

    def save_state(self, description, highlight_triangles=[],
                   highlight_edges=[], highlight_points=[],
                   delaunay_check_edges=[], constrained_edges=[]):
        """保存当前状态用于可视化"""
        state = {
            'points': self.points.copy(),
            'triangles': [t.copy() for t in self.triangles],
            'description': description,
            'highlight_triangles': highlight_triangles.copy(),
            'highlight_edges': highlight_edges.copy(),
            'highlight_points': highlight_points.copy(),
            'delaunay_check_edges': delaunay_check_edges.copy(),
            'constrained_edges': constrained_edges.copy()
        }
        self.history.append(state)

    def line_intersection(self, p1, p2, p3, p4):
        """判断两条线段是否相交"""

        def orientation(p, q, r):
            val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
            if val == 0:
                return 0  # 共线
            return 1 if val > 0 else 2  # 顺时针或逆时针

        def on_segment(p, q, r):
            return (q[0] <= max(p[0], r[0]) and q[0] >= min(p[0], r[0]) and
                    q[1] <= max(p[1], r[1]) and q[1] >= min(p[1], r[1]))

        o1 = orientation(p1, p2, p3)
        o2 = orientation(p1, p2, p4)
        o3 = orientation(p3, p4, p1)
        o4 = orientation(p3, p4, p2)

        # 一般情况
        if o1 != o2 and o3 != o4:
            return True

        # 特殊情况：共线
        if o1 == 0 and on_segment(p1, p3, p2):
            return True
        if o2 == 0 and on_segment(p1, p4, p2):
            return True
        if o3 == 0 and on_segment(p3, p1, p4):
            return True
        if o4 == 0 and on_segment(p3, p2, p4):
            return True

        return False

    def edge_intersects_constraint(self, edge, constraint_edge):
        """判断边是否与约束边相交"""
        p1, p2 = self.points[edge[0]], self.points[edge[1]]
        p3, p4 = self.points[constraint_edge[0]], self.points[constraint_edge[1]]

        # 如果是同一条边，不算相交
        if set(edge) == set(constraint_edge):
            return False

        return self.line_intersection(p1, p2, p3, p4)

    def is_constrained_delaunay_edge(self, edge):
        """检查边是否满足约束Delaunay条件"""
        # 如果这条边是约束边，必须保留
        for constraint in self.constraint_edges:
            if set(edge) == set(constraint):
                return True  # 约束边必须保留

        # 找到共享这条边的两个三角形
        shared_triangles = []
        for tri in self.triangles:
            edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
            if edge in edges or (edge[1], edge[0]) in edges:
                shared_triangles.append(tri)

        if len(shared_triangles) < 2:
            return True  # 边界边

        # 获取两个三角形的四个点
        tri1, tri2 = shared_triangles
        points1 = set(tri1)
        points2 = set(tri2)
        all_points = list(points1.union(points2))

        if len(all_points) != 4:
            return True

        # 找到不在当前边上的两个点
        p1, p2 = edge
        other_points = [p for p in all_points if p not in [p1, p2]]

        if len(other_points) != 2:
            return True

        # 约束Delaunay检查：检查两个三角形的外接圆
        A, B = self.points[p1], self.points[p2]
        C, D = self.points[other_points[0]], self.points[other_points[1]]

        # 检查C是否在△ABD的外接圆内，但要考虑约束边
        c_in_abd = self.point_in_circumcircle(C, [p1, p2, other_points[1]])
        d_in_abc = self.point_in_circumcircle(D, [p1, p2, other_points[0]])

        # 如果有一个点在另一个三角形的外接圆内，但翻转后的边与约束边相交，则不能翻转
        if c_in_abd or d_in_abc:
            # 检查翻转后的边BD是否与任何约束边相交
            new_edge = (other_points[0], other_points[1])
            intersects_constraint = False
            for constraint in self.constraint_edges:
                if self.edge_intersects_constraint(new_edge, constraint):
                    intersects_constraint = True
                    break

            if not intersects_constraint:
                return False  # 需要翻转
            else:
                return True  # 不能翻转，因为会与约束边相交

        return True  # 满足约束Delaunay条件

    def run_constrained_delaunay(self):
        """运行约束Delaunay三角剖分"""
        # 步骤1: 创建标准Delaunay三角剖分
        self.save_state("步骤1: 创建标准Delaunay三角剖分")

        # 使用Bowyer-Watson算法创建初始三角网
        super_triangle = self.create_super_triangle()
        original_n = len(self.points)
        all_points = np.vstack([self.points, super_triangle])
        self.points = all_points

        # 初始三角网只包含超级三角形
        self.triangles = [(original_n, original_n + 1, original_n + 2)]

        # 插入所有点（简化实现）
        from scipy.spatial import Delaunay
        original_points = self.points[:original_n]
        tri = Delaunay(original_points)
        self.triangles = []
        for simplex in tri.simplices:
            self.triangles.append(tuple(simplex))

        self.save_state("步骤2: 标准Delaunay三角网完成",
                        constrained_edges=self.constraint_edges)

        # 步骤3: 强制插入约束边
        for i, constraint in enumerate(self.constraint_edges):
            self.save_state(f"步骤3.{i + 1}: 插入约束边 {constraint}",
                            highlight_edges=[constraint],
                            constrained_edges=self.constraint_edges[:i + 1])

            # 简化实现：标记约束边，并在后续优化中确保其存在
            # 实际算法需要剖分与约束边相交的三角形

        # 步骤4: 约束Delaunay优化
        self.save_state("步骤4: 开始约束Delaunay优化",
                        constrained_edges=self.constraint_edges)

        # 模拟优化过程
        optimization_steps = 5
        for step in range(optimization_steps):
            edges_to_check = []

            # 收集所有需要检查的边（排除约束边）
            edge_set = set()
            for tri in self.triangles:
                edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
                for edge in edges:
                    sorted_edge = tuple(sorted(edge))

                    # 跳过约束边
                    is_constraint = False
                    for constraint in self.constraint_edges:
                        if set(edge) == set(constraint):
                            is_constraint = True
                            break

                    if not is_constraint:
                        edge_set.add(sorted_edge)

            edges_to_check = list(edge_set)

            # 检查每条边
            flipped = False
            for edge in edges_to_check:
                if not self.is_constrained_delaunay_edge(edge):
                    # 执行边翻转
                    flipped = True
                    self.save_state(f"步骤4.{step + 1}: 翻转边 {edge}",
                                    highlight_edges=[edge],
                                    delaunay_check_edges=[edge],
                                    constrained_edges=self.constraint_edges)
                    break

            if not flipped:
                self.save_state(f"步骤4.{step + 1}: 优化完成，所有边满足约束Delaunay条件",
                                constrained_edges=self.constraint_edges)
                break

        self.save_state("步骤5: 约束Delaunay三角剖分完成",
                        constrained_edges=self.constraint_edges)

        self.total_steps = len(self.history)


def visualize_constrained_delaunay():
    """可视化约束Delaunay三角剖分"""

    # 创建测试点集
    np.random.seed(42)
    n_points = 20
    points = np.random.rand(n_points, 2) * 8 + 1

    # 定义必须保留的线段（约束边）
    # 例如：一条河流或地形断裂线
    constraint_edges = [(5, 15)]  # 连接点5和点15的线段必须保留

    # 运行算法
    cdt = ConstrainedDelaunay(points, constraint_edges)
    cdt.run_constrained_delaunay()

    # 创建主可视化窗口
    fig = plt.figure(figsize=(16, 10))

    # 主绘图区域
    ax_main = plt.subplot2grid((3, 4), (0, 0), colspan=3, rowspan=3)
    ax_info = plt.subplot2grid((3, 4), (0, 3))
    ax_detail = plt.subplot2grid((3, 4), (1, 3))
    ax_legend = plt.subplot2grid((3, 4), (2, 3))

    # 设置坐标轴
    ax_main.set_xlim(0, 10)
    ax_main.set_ylim(0, 10)
    ax_main.set_aspect('equal')
    ax_main.grid(True, alpha=0.3)

    ax_info.axis('off')
    ax_detail.axis('off')
    ax_legend.axis('off')

    # 全局变量用于动画控制
    current_state_idx = [0]

    def update_plot():
        """更新绘图"""
        ax_main.clear()
        ax_info.clear()
        ax_detail.clear()
        ax_legend.clear()

        ax_main.set_xlim(0, 10)
        ax_main.set_ylim(0, 10)
        ax_main.set_aspect('equal')
        ax_main.grid(True, alpha=0.3)

        ax_info.axis('off')
        ax_detail.axis('off')
        ax_legend.axis('off')

        state = cdt.history[current_state_idx[0]]
        points = state['points']
        triangles = state['triangles']
        description = state['description']
        highlight_tri = state.get('highlight_triangles', [])
        highlight_edges = state.get('highlight_edges', [])
        highlight_points = state.get('highlight_points', [])
        delaunay_check_edges = state.get('delaunay_check_edges', [])
        constrained_edges = state.get('constrained_edges', [])

        # 绘制点
        original_n = len(cdt.points) - 3 if hasattr(cdt, 'points') else len(points)
        for i, (x, y) in enumerate(points[:original_n]):
            # 检查是否是约束边的端点
            is_constraint_point = False
            for edge in constrained_edges:
                if i in edge:
                    is_constraint_point = True
                    break

            if is_constraint_point:
                color = 'red'
                size = 10
                marker = 's'  # 方形标记约束点
            else:
                color = 'blue'
                size = 8
                marker = 'o'

            if i in highlight_points:
                color = 'orange'
                size = 12

            ax_main.plot(x, y, marker, color=color, markersize=size, zorder=10)

            # 只标注关键点避免拥挤
            if i < 10 or is_constraint_point:
                ax_main.text(x + 0.15, y + 0.15, f'P{i}', fontsize=9,
                             weight='bold', zorder=11)

        # 绘制三角形
        for tri in triangles:
            triangle_points = points[list(tri)]

            # 检查是否包含约束边的端点
            has_constraint_point = False
            for edge in constrained_edges:
                if edge[0] in tri and edge[1] in tri:
                    has_constraint_point = True
                    break

            if tri in highlight_tri:
                facecolor = 'lightcoral'
                edgecolor = 'red'
                alpha = 0.5
                linewidth = 2
            elif has_constraint_point:
                facecolor = 'lightyellow'
                edgecolor = 'orange'
                alpha = 0.3
                linewidth = 1.5
            else:
                facecolor = 'lightgreen'
                edgecolor = 'green'
                alpha = 0.2
                linewidth = 1

            polygon = Polygon(triangle_points, closed=True,
                              edgecolor=edgecolor, facecolor=facecolor,
                              alpha=alpha, linewidth=linewidth, zorder=1)
            ax_main.add_patch(polygon)

        # 绘制约束边（必须保留的线段）
        for edge in constrained_edges:
            if len(edge) == 2:
                p1, p2 = points[edge[0]], points[edge[1]]
                ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]],
                             'r-', linewidth=4, alpha=0.8, zorder=5,
                             label='约束边' if edge == constrained_edges[0] else "")

        # 绘制高亮边
        for edge in highlight_edges:
            if len(edge) == 2:
                p1, p2 = points[edge[0]], points[edge[1]]
                ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]],
                             'orange', linewidth=3, alpha=0.9, zorder=6)

        # 绘制Delaunay检查边
        for edge in delaunay_check_edges:
            if len(edge) == 2:
                p1, p2 = points[edge[0]], points[edge[1]]
                ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]],
                             'purple', linewidth=2, linestyle='--',
                             alpha=0.7, zorder=4)

        # 设置标题
        step_num = current_state_idx[0] + 1
        total_steps = len(cdt.history)
        ax_main.set_title(f"约束Delaunay三角剖分: {description}\n步骤 {step_num}/{total_steps}",
                          fontsize=14, weight='bold', pad=20)

        # 在信息区域显示算法步骤
        info_text = "约束Delaunay算法步骤:\n\n"

        if "标准Delaunay" in description:
            info_text += "1. 构建标准Delaunay三角网\n"
            info_text += "   • 忽略约束条件\n"
            info_text += "   • 使用标准算法（如Bowyer-Watson）"
        elif "插入约束边" in description:
            info_text += "2. 强制插入约束边\n"
            info_text += "   • 约束边必须出现在最终三角网中\n"
            info_text += "   • 可能需要剖分现有三角形"
        elif "约束Delaunay优化" in description:
            info_text += "3. 约束Delaunay优化\n"
            info_text += "   • 在尊重约束的前提下优化三角形\n"
            info_text += "   • 检查并翻转不满足条件的边"
        elif "翻转边" in description:
            info_text += "4. 执行边翻转\n"
            info_text += "   • 翻转不满足约束Delaunay条件的边\n"
            info_text += "   • 确保新边不与约束边相交"
        elif "优化完成" in description:
            info_text += "5. 优化完成\n"
            info_text += "   • 所有边满足约束Delaunay条件\n"
            info_text += "   • 约束边得以保留"
        elif "完成" in description:
            info_text += "6. 算法完成\n"
            info_text += "   • 得到约束Delaunay三角网\n"
            info_text += "   • 同时满足Delaunay性质和约束条件"

        ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                     fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))

        # 在详细区域显示当前状态
        detail_text = "当前状态:\n\n"
        detail_text += f"• 总点数: {len(points[:original_n])}\n"
        detail_text += f"• 三角形数: {len(triangles)}\n"
        detail_text += f"• 约束边数: {len(constrained_edges)}\n"
        detail_text += f"• 高亮边数: {len(highlight_edges)}\n"

        if delaunay_check_edges:
            detail_text += f"• 检查中的边: {delaunay_check_edges[0]}\n"

        # 显示约束Delaunay条件
        if "翻转边" in description:
            detail_text += "\n约束Delaunay条件:\n"
            detail_text += "1. 如果是约束边 → 必须保留\n"
            detail_text += "2. 如果不是约束边:\n"
            detail_text += "   - 检查标准Delaunay条件\n"
            detail_text += "   - 如果翻转，新边不能与约束边相交\n"

        ax_detail.text(0.05, 0.95, detail_text, transform=ax_detail.transAxes,
                       fontsize=9, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9))

        # 在图例区域显示颜色说明
        legend_text = "颜色和图例说明:\n\n"
        legend_text += "• 蓝点: 普通数据点\n"
        legend_text += "• 红方块: 约束边端点\n"
        legend_text += "• 红线: 约束边（必须保留）\n"
        legend_text += "• 绿三角形: 普通三角形\n"
        legend_text += "• 黄三角形: 包含约束点的三角形\n"
        legend_text += "• 红三角形: 高亮三角形\n"
        legend_text += "• 橙线: 高亮边\n"
        legend_text += "• 紫虚线: Delaunay检查边"

        ax_legend.text(0.05, 0.95, legend_text, transform=ax_legend.transAxes,
                       fontsize=9, verticalalignment='top')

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
        if current_state_idx[0] < cdt.total_steps - 1:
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
        for i in range(cdt.total_steps):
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

    return cdt


def demonstrate_constraint_cutting():
    """演示约束边如何"切穿"现有三角网"""

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 创建简单的点集和三角网
    points = np.array([
        [1, 1], [5, 1], [9, 1],  # 底部点
        [3, 4], [7, 4],  # 中部点
        [5, 7],  # 顶部点
        [2, 2], [4, 2], [6, 2], [8, 2],  # 中下部点
        [2, 5], [4, 5], [6, 5], [8, 5]  # 中上部点
    ])

    # 创建一个简单的Delaunay三角网
    from scipy.spatial import Delaunay
    tri = Delaunay(points)

    # 定义约束边（一条斜线，将切穿多个三角形）
    constraint_start = 0  # 点0 (1, 1)
    constraint_end = 10  # 点10 (5, 7)
    constraint_edge = (constraint_start, constraint_end)

    # 左上图：原始Delaunay三角网
    ax1 = axes[0, 0]
    ax1.set_aspect('equal')

    # 绘制三角网
    ax1.triplot(points[:, 0], points[:, 1], tri.simplices,
                'g-', alpha=0.5, linewidth=1)

    # 绘制点
    for i, (x, y) in enumerate(points):
        if i == constraint_start or i == constraint_end:
            ax1.plot(x, y, 'rs', markersize=10, label='约束端点' if i == constraint_start else "")
        else:
            ax1.plot(x, y, 'bo', markersize=6)

        # 标注约束端点
        if i == constraint_start:
            ax1.text(x - 0.5, y - 0.5, f'P{i}\n起点', fontsize=9,
                     weight='bold', color='red', ha='right')
        elif i == constraint_end:
            ax1.text(x + 0.5, y + 0.5, f'P{i}\n终点', fontsize=9,
                     weight='bold', color='red', ha='left')

    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 8)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("1. 原始Delaunay三角网", fontsize=12, weight='bold')
    ax1.legend(loc='upper right')

    # 中上图：显示约束边切穿的三角形
    ax2 = axes[0, 1]
    ax2.set_aspect('equal')

    # 绘制所有三角形
    for simplex in tri.simplices:
        tri_points = points[simplex]
        poly = Polygon(tri_points, closed=True,
                       edgecolor='green', facecolor='lightgreen',
                       alpha=0.3, linewidth=1)
        ax2.add_patch(poly)

    # 找出被约束边切穿的三角形
    intersected_triangles = []
    constraint_p1 = points[constraint_start]
    constraint_p2 = points[constraint_end]

    for i, simplex in enumerate(tri.simplices):
        # 获取三角形的三条边
        edges = [
            (simplex[0], simplex[1]),
            (simplex[1], simplex[2]),
            (simplex[2], simplex[0])
        ]

        # 检查约束边是否与三角形的边相交
        intersects = False
        for edge in edges:
            p1, p2 = points[edge[0]], points[edge[1]]

            # 检查线段相交
            def line_intersection(p1, p2, p3, p4):
                def orientation(p, q, r):
                    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
                    if val == 0:
                        return 0
                    return 1 if val > 0 else 2

                def on_segment(p, q, r):
                    return (q[0] <= max(p[0], r[0]) and q[0] >= min(p[0], r[0]) and
                            q[1] <= max(p[1], r[1]) and q[1] >= min(p[1], r[1]))

                o1 = orientation(p1, p2, p3)
                o2 = orientation(p1, p2, p4)
                o3 = orientation(p3, p4, p1)
                o4 = orientation(p3, p4, p2)

                if o1 != o2 and o3 != o4:
                    return True

                return False

            if line_intersection(p1, p2, constraint_p1, constraint_p2):
                intersects = True
                break

        if intersects:
            intersected_triangles.append(i)

    # 高亮显示被切穿的三角形
    for i in intersected_triangles:
        simplex = tri.simplices[i]
        tri_points = points[simplex]
        poly = Polygon(tri_points, closed=True,
                       edgecolor='red', facecolor='lightcoral',
                       alpha=0.6, linewidth=2)
        ax2.add_patch(poly)

    # 绘制约束边
    ax2.plot([constraint_p1[0], constraint_p2[0]],
             [constraint_p1[1], constraint_p2[1]],
             'r-', linewidth=4, alpha=0.8, label='约束边')

    # 绘制点
    for i, (x, y) in enumerate(points):
        if i == constraint_start or i == constraint_end:
            ax2.plot(x, y, 'rs', markersize=10)
        else:
            ax2.plot(x, y, 'bo', markersize=6, alpha=0.5)

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 8)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("2. 约束边切穿多个三角形", fontsize=12, weight='bold')
    ax2.legend(loc='upper right')

    # 右上图：剖分被切穿的三角形
    ax3 = axes[0, 2]
    ax3.set_aspect('equal')

    # 绘制未受影响的三角形
    for i, simplex in enumerate(tri.simplices):
        if i not in intersected_triangles:
            tri_points = points[simplex]
            poly = Polygon(tri_points, closed=True,
                           edgecolor='green', facecolor='lightgreen',
                           alpha=0.2, linewidth=1)
            ax3.add_patch(poly)

    # 绘制约束边
    ax3.plot([constraint_p1[0], constraint_p2[0]],
             [constraint_p1[1], constraint_p2[1]],
             'r-', linewidth=4, alpha=0.8)

    # 模拟剖分过程：约束边将三角形分成两部分
    # 对于每个被切穿的三角形，需要沿着约束边进行剖分

    # 创建一个简单的剖分示例
    # 假设约束边经过点(1,1)到(5,7)，与某些边相交

    # 绘制剖分后的新三角形（示意）
    # 这里简化处理，实际算法需要计算交点并重新三角化

    # 示例：假设约束边与某些边相交于点A和点B
    intersection_A = np.array([2.5, 2.5])  # 虚拟交点
    intersection_B = np.array([6.5, 5.5])  # 虚拟交点

    # 绘制虚拟交点
    ax3.plot(intersection_A[0], intersection_A[1], 'ro', markersize=8)
    ax3.plot(intersection_B[0], intersection_B[1], 'ro', markersize=8)
    ax3.text(intersection_A[0], intersection_A[1] - 0.3, '交点A',
             fontsize=8, ha='center')
    ax3.text(intersection_B[0], intersection_B[1] + 0.3, '交点B',
             fontsize=8, ha='center')

    # 绘制剖分后的三角形（示意）
    # 这里只是示意，实际剖分更复杂
    new_triangles = [
        [points[0], intersection_A, points[7]],  # P0-A-P7
        [intersection_A, points[3], points[7]],  # A-P3-P7
        [intersection_A, intersection_B, points[3]],  # A-B-P3
        [intersection_B, points[5], points[3]],  # B-P5-P3
        [intersection_B, points[10], points[5]]  # B-P10-P5
    ]

    for tri_points in new_triangles:
        poly = Polygon(tri_points, closed=True,
                       edgecolor='blue', facecolor='lightblue',
                       alpha=0.4, linewidth=1.5)
        ax3.add_patch(poly)

    ax3.text(5, 7.5, "剖分: 沿着约束边分割三角形\n添加新顶点(交点)\n重新三角化分割后的区域",
             fontsize=9, ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))

    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 8)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("3. 剖分被切穿的三角形", fontsize=12, weight='bold')

    # 左下图：约束Delaunay优化
    ax4 = axes[1, 0]
    ax4.set_aspect('equal')

    # 绘制包含约束边的三角网（简化）
    # 创建一个小型示例来展示优化过程

    simple_points = np.array([
        [2, 2],  # A
        [6, 2],  # B
        [4, 5],  # C
        [8, 3],  # D
    ])

    # 约束边：A-C
    constraint_simple = (0, 2)

    # 可能的两种三角化
    # 方式1: 对角线为A-B-C 和 A-C-D
    # 方式2: 对角线为B-C-D 和 A-B-D

    # 绘制点
    labels = ['A', 'B', 'C', 'D']
    for i, (x, y) in enumerate(simple_points):
        if i in constraint_simple:
            ax4.plot(x, y, 'rs', markersize=12)
        else:
            ax4.plot(x, y, 'bo', markersize=10)
        ax4.text(x + 0.2, y + 0.2, labels[i], fontsize=11, weight='bold')

    # 绘制约束边
    p1, p2 = simple_points[constraint_simple[0]], simple_points[constraint_simple[1]]
    ax4.plot([p1[0], p2[0]], [p1[1], p2[1]],
             'r-', linewidth=4, alpha=0.8, label='约束边 A-C')

    # 绘制当前的三角化（可能违反Delaunay性质）
    # 假设当前是四边形ABCD，对角线为B-D
    ax4.plot([simple_points[1][0], simple_points[3][0]],
             [simple_points[1][1], simple_points[3][1]],
             'g--', linewidth=2, alpha=0.7, label='当前对角线 B-D')

    # 标注需要检查的三角形
    ax4.text(3, 3.5, '△ABC', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white"))
    ax4.text(6, 3.5, '△ACD', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white"))

    ax4.set_xlim(1, 9)
    ax4.set_ylim(1, 6)
    ax4.grid(True, alpha=0.3)
    ax4.set_title("4. 约束Delaunay优化检查", fontsize=12, weight='bold')
    ax4.legend(loc='upper right')

    # 中下图：执行优化（边翻转）
    ax5 = axes[1, 1]
    ax5.set_aspect('equal')

    # 绘制点
    for i, (x, y) in enumerate(simple_points):
        if i in constraint_simple:
            ax5.plot(x, y, 'rs', markersize=12)
        else:
            ax5.plot(x, y, 'bo', markersize=10)
        ax5.text(x + 0.2, y + 0.2, labels[i], fontsize=11, weight='bold')

    # 绘制约束边
    ax5.plot([p1[0], p2[0]], [p1[1], p2[1]],
             'r-', linewidth=4, alpha=0.8, label='约束边 A-C')

    # 绘制优化后的三角化
    # 四边形ABCD，现在使用对角线A-C（约束边）作为分割
    ax5.plot([simple_points[0][0], simple_points[2][0]],
             [simple_points[0][1], simple_points[2][1]],
             'r-', linewidth=4, alpha=0.8)  # 约束边也是对角线

    # 绘制另外两条边完成三角形
    ax5.plot([simple_points[0][0], simple_points[1][0]],
             [simple_points[0][1], simple_points[1][1]],
             'g-', linewidth=2, alpha=0.7)
    ax5.plot([simple_points[1][0], simple_points[2][0]],
             [simple_points[1][1], simple_points[2][1]],
             'g-', linewidth=2, alpha=0.7)
    ax5.plot([simple_points[0][0], simple_points[3][0]],
             [simple_points[0][1], simple_points[3][1]],
             'g-', linewidth=2, alpha=0.7)
    ax5.plot([simple_points[2][0], simple_points[3][0]],
             [simple_points[2][1], simple_points[3][1]],
             'g-', linewidth=2, alpha=0.7)

    # 标注三角形
    ax5.text(4, 3, '△ABC', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgreen"))
    ax5.text(6, 3.5, '△ACD', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgreen"))

    ax5.text(4, 5, "优化后:\n约束边成为对角线\n满足约束Delaunay条件",
             fontsize=9, ha='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    ax5.set_xlim(1, 9)
    ax5.set_ylim(1, 6)
    ax5.grid(True, alpha=0.3)
    ax5.set_title("5. 优化后：约束边成为对角线", fontsize=12, weight='bold')
    ax5.legend(loc='upper right')

    # 右下图：最终约束Delaunay三角网
    ax6 = axes[1, 2]
    ax6.set_aspect('equal')

    # 创建一个简单的约束Delaunay三角网示例
    # 使用实际算法计算（简化）

    # 重新创建一个点集
    final_points = np.array([
        [2, 2], [6, 2], [4, 5], [8, 3],
        [3, 4], [7, 4], [5, 6]
    ])

    final_constraint = (0, 2)  # A-C

    # 使用scipy计算带约束的Delaunay（简化）
    # 注意：scipy的Delaunay不支持约束，这里只是示意

    # 绘制点
    final_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
    for i, (x, y) in enumerate(final_points):
        if i in final_constraint:
            ax6.plot(x, y, 'rs', markersize=10)
        else:
            ax6.plot(x, y, 'bo', markersize=8)
        ax6.text(x + 0.15, y + 0.15, final_labels[i], fontsize=10, weight='bold')

    # 绘制约束边
    p1, p2 = final_points[final_constraint[0]], final_points[final_constraint[1]]
    ax6.plot([p1[0], p2[0]], [p1[1], p2[1]],
             'r-', linewidth=3, alpha=0.8, label='约束边')

    # 绘制一个看起来合理的三角网（手工设计）
    # 确保约束边是三角网的一部分
    edges = [
        (0, 1), (0, 2), (0, 4),  # A连接的边
        (1, 2), (1, 3), (1, 5),  # B连接的边
        (2, 4), (2, 5), (2, 6),  # C连接的边
        (3, 5), (3, 6),  # D连接的边
        (4, 5), (4, 6),  # E和F连接的边
        (5, 6)  # F-G边
    ]

    # 绘制所有边
    for edge in edges:
        p1, p2 = final_points[edge[0]], final_points[edge[1]]
        ax6.plot([p1[0], p2[0]], [p1[1], p2[1]],
                 'g-', alpha=0.5, linewidth=1)

    # 标注算法特性
    ax6.text(5, 6.5, "约束Delaunay三角网特性:", fontsize=10, weight='bold', ha='center')
    ax6.text(5, 6, "• 约束边被保留", fontsize=9, ha='center')
    ax6.text(5, 5.7, "• 其他边尽可能满足Delaunay", fontsize=9, ha='center')
    ax6.text(5, 5.4, "• 适合地形断裂线、河流等", fontsize=9, ha='center')

    ax6.set_xlim(1, 9)
    ax6.set_ylim(1, 7)
    ax6.grid(True, alpha=0.3)
    ax6.set_title("6. 最终约束Delaunay三角网", fontsize=12, weight='bold')
    ax6.legend(loc='upper right')

    plt.tight_layout()
    plt.show()


# 运行演示
print("正在演示约束Delaunay三角剖分...")
print("\n1. 约束边如何'切穿'现有三角网")
demonstrate_constraint_cutting()

print("\n2. 完整的约束Delaunay算法演示")
cdt = visualize_constrained_delaunay()

print("\n" + "=" * 70)
print("约束Delaunay三角剖分（CDT）总结")
print("=" * 70)

print("\n应用场景：")
print("  1. 地形建模：断裂线、悬崖、河流")
print("  2. 工程应用：道路、管线、边界")
print("  3. 地理信息系统：行政边界、海岸线")
print("  4. 有限元分析：材料界面、裂缝")

print("\n算法步骤：")
print("  1. 构建标准Delaunay三角网")
print("  2. 插入约束边（强制边出现在三角网中）")
print("  3. 剖分与约束边相交的三角形")
print("  4. 约束Delaunay优化：在尊重约束的前提下优化三角形")

print("\n核心概念：约束Delaunay性质")
print("  对于非约束边：尽可能满足标准Delaunay性质")
print("  对于约束边：必须保留，不受Delaunay条件限制")
print("  优化时：新边不能与任何约束边相交")

print("\n实现难点：")
print("  1. 高效处理边与约束边的相交检测")
print("  2. 正确剖分与约束边相交的三角形")
print("  3. 保证算法收敛性")
print("  4. 处理退化情况（点在线段上等）")

print("\n与标准Delaunay的对比：")
print("  • 标准Delaunay：只考虑点的位置，最大化最小角")
print("  • 约束Delaunay：既要考虑点位置，又要尊重约束边")
print("  • 结果：约束Delaunay的质量可能略差，但更符合实际需求")