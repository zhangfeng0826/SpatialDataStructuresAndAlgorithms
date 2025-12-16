import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.widgets import Button, Slider
import matplotlib.animation as animation
from matplotlib.collections import LineCollection, PolyCollection

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False



class BowyerWatson:
    """Bowyer-Watson算法实现"""

    def __init__(self, points):
        self.original_points = np.array(points)  #
        self.points = np.array(points)
        self.triangles = []  # 存储三角形索引
        self.super_triangle = None
        self.history = []  # 存储历史状态用于可视化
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
        if triangle_indices is None or len(triangle_indices) != 3:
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
        # 计算点集的边界框
        min_coord = np.min(self.points, axis=0)
        max_coord = np.max(self.points, axis=0)
        center = (min_coord + max_coord) / 2

        # 计算最大半径
        max_dist = np.max(np.linalg.norm(self.points - center, axis=1))
        margin = max_dist * 3  # 3倍余量确保包含所有点

        # 创建足够大的三角形
        super_triangle = np.array([
            [center[0] - margin, center[1] - margin],  # 左下
            [center[0] + margin, center[1] - margin],  # 右下
            [center[0], center[1] + margin]  # 正上方
        ])

        return super_triangle

    def get_triangle_edges(self, triangle):
        """获取三角形的三条边"""
        return [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0])
        ]

    def save_state(self, description, highlight_triangles=None,
                   highlight_edges=None, highlight_points=None,
                   delaunay_check_edges=None, constrained_edges=None,
                   bad_triangles=None, hole_edges=None):
        """保存当前状态用于可视化"""
        state = {
            'points': self.points.copy(),
            'triangles': [list(t) for t in self.triangles],
            'description': description,
            'highlight_triangles': highlight_triangles if highlight_triangles is not None else [],
            'highlight_edges': highlight_edges if highlight_edges is not None else [],
            'highlight_points': highlight_points if highlight_points is not None else [],
            'delaunay_check_edges': delaunay_check_edges if delaunay_check_edges is not None else [],
            'constrained_edges': constrained_edges if constrained_edges is not None else [],
            'bad_triangles': bad_triangles if bad_triangles is not None else [],
            'hole_edges': hole_edges if hole_edges is not None else []
        }
        self.history.append(state)

    def run_algorithm(self):
        """运行Bowyer-Watson算法"""
        # 步骤1: 创建超级三角形
        self.super_triangle = self.create_super_triangle()

        # 将超级三角形顶点添加到点集
        original_n = len(self.points)
        all_points = np.vstack([self.points, self.super_triangle])
        self.points = all_points

        # 初始三角网只包含超级三角形
        self.triangles = [(original_n, original_n + 1, original_n + 2)]
        self.save_state("初始化：创建超级三角形")

        # 步骤2: 逐点插入
        for i in range(original_n):
            point = self.points[i]
            self.save_state(f"准备插入点 P{i}", highlight_points=[i])

            # 步骤2.1: 找到所有外接圆包含当前点的三角形（坏三角形）
            bad_triangles = []
            for tri in self.triangles:
                if self.point_in_circumcircle(point, tri):
                    bad_triangles.append(tri)

            self.save_state(f"找到 {len(bad_triangles)} 个坏三角形",
                            highlight_points=[i], bad_triangles=bad_triangles)

            # 步骤2.2: 找到空洞的边界
            hole_edges = []
            for tri in bad_triangles:
                edges = self.get_triangle_edges(tri)
                for edge in edges:
                    # 检查这条边是否被两个坏三角形共享
                    edge_count = 0
                    for other_tri in bad_triangles:
                        if tri is other_tri:
                            continue
                        other_edges = self.get_triangle_edges(other_tri)
                        if edge in other_edges or (edge[1], edge[0]) in other_edges:
                            edge_count += 1

                    # 如果边只被一个坏三角形使用，它就是空洞边界
                    if edge_count == 0:
                        hole_edges.append(edge)

            self.save_state(f"找到空洞边界 ({len(hole_edges)} 条边)",
                            highlight_points=[i], hole_edges=hole_edges)

            # 步骤2.3: 删除所有坏三角形
            self.triangles = [tri for tri in self.triangles if tri not in bad_triangles]
            self.save_state(f"删除坏三角形，剩余 {len(self.triangles)} 个三角形",
                            highlight_points=[i])

            # 步骤2.4: 用新点与空洞边界重新三角化
            for edge in hole_edges:
                new_triangle = (edge[0], edge[1], i)
                self.triangles.append(new_triangle)

            self.save_state(f"重新三角化，新增 {len(hole_edges)} 个三角形",
                            highlight_points=[i])

        # 步骤3: 删除包含超级三角形顶点的三角形
        final_triangles = []
        for tri in self.triangles:
            if not any(v >= original_n for v in tri):
                final_triangles.append(tri)

        self.triangles = final_triangles
        self.save_state(f"最终：删除超级三角形，剩余 {len(self.triangles)} 个三角形")

        self.total_steps = len(self.history)
        return self.triangles


def visualize_bowyer_watson():
    """可视化Bowyer-Watson算法"""
    # 创建测试点集
    np.random.seed(42)
    n_points = 15
    points = np.random.rand(n_points, 2) * 8 + 1

    # 运行算法
    bw = BowyerWatson(points)
    bw.run_algorithm()

    # 创建主可视化窗口
    fig = plt.figure(figsize=(16, 10))

    # 主绘图区域
    ax_main = plt.subplot2grid((3, 4), (0, 0), colspan=3, rowspan=3)
    ax_info = plt.subplot2grid((3, 4), (0, 3))
    ax_detail = plt.subplot2grid((3, 4), (1, 3))
    ax_legend = plt.subplot2grid((3, 4), (2, 3))

    # 设置坐标轴
    ax_main.set_xlim(-5, 15)
    ax_main.set_ylim(-5, 15)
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

        state = bw.history[current_state_idx[0]]
        points = state['points']
        triangles = state['triangles']
        description = state['description']
        highlight_point = state.get('highlight_point')
        bad_triangles = state.get('bad_triangles', [])
        hole_edges = state.get('hole_edges', [])

        # 绘制点
        original_n = len(bw.original_points)
        for i, (x, y) in enumerate(points):
            if i < original_n:
                # 原始数据点
                if highlight_point == i:
                    color = 'red'
                    size = 12
                    zorder = 10
                else:
                    color = 'blue'
                    size = 8
                    zorder = 5

                ax_main.plot(x, y, 'o', color=color, markersize=size, zorder=zorder)

                # 只标注前几个点，避免太拥挤
                if i < 10:
                    ax_main.text(x + 0.2, y + 0.2, f'P{i}', fontsize=9,
                                 weight='bold', zorder=6)
            else:
                # 超级三角形顶点
                ax_main.plot(x, y, 's', color='gray', markersize=6, alpha=0.5, zorder=4)

        # 绘制三角形
        for tri in triangles:
            triangle_points = points[list(tri)]

            # 检查是否是坏三角形
            is_bad = any(np.array_equal(tri, bad_tri) for bad_tri in bad_triangles)

            if is_bad:
                # 坏三角形用红色高亮
                facecolor = 'lightcoral'
                edgecolor = 'red'
                alpha = 0.5
                linewidth = 2
            else:
                # 正常三角形
                facecolor = 'lightgreen'
                edgecolor = 'green'
                alpha = 0.3
                linewidth = 1

            polygon = Polygon(triangle_points, closed=True,
                              edgecolor=edgecolor, facecolor=facecolor,
                              alpha=alpha, linewidth=linewidth, zorder=1)
            ax_main.add_patch(polygon)

            # 标注三角形（只标注小的）
            if len(triangles) < 20:
                centroid = np.mean(triangle_points, axis=0)
                ax_main.text(centroid[0], centroid[1],
                             f'({tri[0]},{tri[1]},{tri[2]})',
                             fontsize=7, ha='center', va='center', alpha=0.7)

        # 绘制空洞边界（如果有）
        if hole_edges:
            for edge in hole_edges:
                p1, p2 = points[edge[0]], points[edge[1]]
                ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]],
                             'orange', linewidth=3, alpha=0.7, zorder=3,
                             label='空洞边界' if edge == hole_edges[0] else "")

        # 绘制当前插入点（如果有）的外接圆检查
        if highlight_point is not None:
            point = points[highlight_point]

            # 为每个坏三角形绘制外接圆
            for tri in bad_triangles:
                p1, p2, p3 = points[tri[0]], points[tri[1]], points[tri[2]]
                center, radius, valid = bw.calculate_circumcircle(p1, p2, p3)

                if valid:
                    circle = Circle(center, radius, edgecolor='red',
                                    facecolor='none', linestyle='--',
                                    linewidth=1, alpha=0.5, zorder=2)
                    ax_main.add_patch(circle)

                    # 绘制从圆心到点的连线
                    ax_main.plot([center[0], point[0]], [center[1], point[1]],
                                 'r:', alpha=0.3, linewidth=1)

            # 高亮点
            ax_main.plot(point[0], point[1], 'ro', markersize=15,
                         alpha=0.7, zorder=9)
            ax_main.text(point[0], point[1] + 0.5, f'插入点 P{highlight_point}',
                         fontsize=11, weight='bold', color='red',
                         ha='center', bbox=dict(boxstyle="round,pad=0.3",
                                                facecolor="yellow", alpha=0.8))

        # 设置主图属性
        ax_main.set_xlim(-5, 15)
        ax_main.set_ylim(-5, 15)
        ax_main.set_aspect('equal')
        ax_main.grid(True, alpha=0.3)
        ax_main.set_title(f"Bowyer-Watson算法: {description}",
                          fontsize=14, weight='bold', pad=20)

        # 在信息区域显示算法步骤
        step_num = current_state_idx[0] + 1
        total_steps = len(bw.history)

        ax_info.text(0.05, 0.95, f"步骤 {step_num}/{total_steps}",
                     transform=ax_info.transAxes, fontsize=12, weight='bold',
                     verticalalignment='top')

        # 根据描述显示不同信息
        info_text = ""
        if "初始化" in description:
            info_text = "步骤1: 初始化\n"
            info_text += "• 创建超级三角形\n"
            info_text += "• 包含所有数据点\n"
            info_text += "• 作为初始三角网"
        elif "准备插入" in description:
            info_text = "步骤2: 准备插入点\n"
            info_text += "• 选择下一个数据点\n"
            info_text += "• 准备查找坏三角形"
        elif "坏三角形" in description:
            info_text = "步骤3: 查找坏三角形\n"
            info_text += "• 检查所有三角形\n"
            info_text += "• 外接圆包含新点的三角形\n"
            info_text += "• 称为'坏三角形'"
        elif "空洞边界" in description:
            info_text = "步骤4: 找到空洞边界\n"
            info_text += "• 坏三角形的边\n"
            info_text += "• 不被其他坏三角形共享\n"
            info_text += "• 形成多边形空洞"
        elif "删除坏三角形" in description:
            info_text = "步骤5: 删除坏三角形\n"
            info_text += "• 从三角网中移除\n"
            info_text += "• 留下空洞区域"
        elif "重新三角化" in description:
            info_text = "步骤6: 重新三角化\n"
            info_text += "• 新点与空洞边界连接\n"
            info_text += "• 形成新三角形"
        elif "最终" in description:
            info_text = "步骤7: 清理完成\n"
            info_text += "• 删除超级三角形\n"
            info_text += "• 得到Delaunay三角网"

        ax_info.text(0.05, 0.8, info_text, transform=ax_info.transAxes,
                     fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))

        # 在详细区域显示当前统计
        detail_text = f"当前状态统计:\n\n"
        detail_text += f"• 总点数: {len(points)}\n"
        detail_text += f"• 三角形数: {len(triangles)}\n"
        detail_text += f"• 坏三角形数: {len(bad_triangles)}\n"
        detail_text += f"• 空洞边数: {len(hole_edges)}\n"

        if highlight_point is not None:
            detail_text += f"\n当前插入点: P{highlight_point}\n"
            detail_text += f"坐标: ({points[highlight_point][0]:.2f}, "
            detail_text += f"{points[highlight_point][1]:.2f})"

        ax_detail.text(0.05, 0.95, detail_text, transform=ax_detail.transAxes,
                       fontsize=9, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9))

        # 在legend区域显示图例
        legend_text = "图例说明:\n\n"
        legend_text += "• 蓝点: 数据点\n"
        legend_text += "• 红点: 当前插入点\n"
        legend_text += "• 灰方块: 超级三角形顶点\n"
        legend_text += "• 绿三角形: 正常三角形\n"
        legend_text += "• 红三角形: 坏三角形\n"
        legend_text += "• 红色虚线圆: 外接圆\n"
        legend_text += "• 橙色粗线: 空洞边界\n"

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
        if current_state_idx[0] < bw.total_steps - 1:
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
        for i in range(bw.total_steps):
            current_state_idx[0] = i
            update_plot()
            plt.draw()
            plt.pause(1.0 / speed_slider.val)  # 根据速度调整暂停时间

    btn_next.on_clicked(on_next)
    btn_prev.on_clicked(on_prev)
    btn_reset.on_clicked(on_reset)
    btn_auto.on_clicked(on_auto)

    # 初始绘图
    update_plot()
    plt.tight_layout()
    plt.show()

    return bw


def create_bowyer_watson_comparison():
    """创建Bowyer-Watson与Lawson的对比"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 创建测试点集
    np.random.seed(42)
    points = np.random.rand(8, 2) * 8 + 1

    # 运行Bowyer-Watson算法
    bw = BowyerWatson(points)
    bw.run_algorithm()

    # 左上图：初始状态对比
    ax1 = axes[0, 0]
    ax1.set_aspect('equal')

    # 绘制超级三角形
    super_tri = bw.super_triangle
    super_poly = Polygon(super_tri, closed=True,
                         edgecolor='gray', facecolor='lightgray',
                         alpha=0.3, linewidth=2)
    ax1.add_patch(super_poly)

    # 绘制点
    for i, (x, y) in enumerate(points):
        ax1.plot(x, y, 'bo', markersize=8)

    ax1.set_xlim(-5, 15)
    ax1.set_ylim(-5, 15)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Bowyer-Watson: 初始超级三角形", fontsize=11, weight='bold')

    # 中上图：Lawson插入点
    ax2 = axes[0, 1]
    ax2.set_aspect('equal')

    # 模拟Lawson插入第一个点
    ax2.add_patch(Polygon(super_tri, closed=True,
                          edgecolor='gray', facecolor='lightgray',
                          alpha=0.1, linewidth=1))

    # 绘制点
    for i, (x, y) in enumerate(points[:3]):
        ax2.plot(x, y, 'bo', markersize=8)
        if i == 0:
            ax2.plot(x, y, 'ro', markersize=12, label='插入点P0')

    # 绘制Lawson拆分
    p0 = points[0]
    for vertex in super_tri:
        ax2.plot([p0[0], vertex[0]], [p0[1], vertex[1]],
                 'r--', alpha=0.5, linewidth=2)

    ax2.set_xlim(-5, 15)
    ax2.set_ylim(-5, 15)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("Lawson: 插入点并拆分", fontsize=11, weight='bold')
    ax2.legend(loc='upper right')

    # 右上图：Bowyer-Watson插入点
    ax3 = axes[0, 2]
    ax3.set_aspect('equal')

    # 找到Bowyer-Watson插入第一个点后的状态
    for state in bw.history:
        if "准备插入点 P0" in state['description']:
            # 绘制超级三角形
            ax3.add_patch(Polygon(super_tri, closed=True,
                                  edgecolor='gray', facecolor='lightgray',
                                  alpha=0.1, linewidth=1))

            # 绘制点
            for i, (x, y) in enumerate(points[:3]):
                ax3.plot(x, y, 'bo', markersize=8)
                if i == 0:
                    ax3.plot(x, y, 'ro', markersize=12, label='插入点P0')

            # 绘制坏三角形（整个超级三角形）
            tri_points = super_tri
            poly = Polygon(tri_points, closed=True,
                           edgecolor='red', facecolor='lightcoral',
                           alpha=0.4, linewidth=2)
            ax3.add_patch(poly)

            # 绘制外接圆
            center, radius, valid = bw.calculate_circumcircle(
                super_tri[0], super_tri[1], super_tri[2]
            )
            if valid:
                circle = Circle(center, radius, edgecolor='red',
                                facecolor='none', linestyle='--',
                                linewidth=1, alpha=0.5)
                ax3.add_patch(circle)

            break

    ax3.set_xlim(-5, 15)
    ax3.set_ylim(-5, 15)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("Bowyer-Watson: 识别坏三角形", fontsize=11, weight='bold')
    ax3.legend(loc='upper right')

    # 左下图：Lawson优化
    ax4 = axes[1, 0]
    ax4.set_aspect('equal')

    # 创建一个需要翻转的情况
    flip_points = np.array([
        [3, 3], [7, 7], [9, 3], [6, 4]
    ])

    # 绘制两个三角形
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

    # 绘制需要翻转的边
    ax4.plot([flip_points[0, 0], flip_points[2, 0]],
             [flip_points[0, 1], flip_points[2, 1]],
             'r-', linewidth=3, alpha=0.7, label='检查此边')

    ax4.set_xlim(2, 10)
    ax4.set_ylim(2, 8)
    ax4.grid(True, alpha=0.3)
    ax4.set_title("Lawson: 边翻转优化", fontsize=11, weight='bold')
    ax4.legend(loc='upper right')

    # 中下图：Bowyer-Watson空洞
    ax5 = axes[1, 1]
    ax5.set_aspect('equal')

    # 模拟Bowyer-Watson的空洞边界
    # 删除坏三角形后留下的空洞
    hole_points = super_tri  # 使用超级三角形的三个顶点作为空洞边界

    # 绘制空洞边界
    for i in range(len(hole_points)):
        p1 = hole_points[i]
        p2 = hole_points[(i + 1) % len(hole_points)]
        ax5.plot([p1[0], p2[0]], [p1[1], p2[1]],
                 'orange', linewidth=4, alpha=0.7)

    # 绘制插入点
    ax5.plot(points[0, 0], points[0, 1], 'ro', markersize=12)

    # 绘制新三角形
    for i in range(len(hole_points)):
        p1 = hole_points[i]
        p2 = hole_points[(i + 1) % len(hole_points)]
        tri_points = [p1, p2, points[0]]
        poly = Polygon(tri_points, closed=True,
                       edgecolor='green', facecolor='lightgreen',
                       alpha=0.4, linewidth=1.5)
        ax5.add_patch(poly)

    ax5.set_xlim(-5, 15)
    ax5.set_ylim(-5, 15)
    ax5.grid(True, alpha=0.3)
    ax5.set_title("Bowyer-Watson: 空洞重新三角化", fontsize=11, weight='bold')

    # 右下图：最终结果对比
    ax6 = axes[1, 2]
    ax6.set_aspect('equal')

    # 绘制最终的Delaunay三角网
    from scipy.spatial import Delaunay
    tri = Delaunay(points)

    ax6.triplot(points[:, 0], points[:, 1], tri.simplices, 'g-', alpha=0.7)

    # 绘制点
    for i, (x, y) in enumerate(points):
        ax6.plot(x, y, 'bo', markersize=8)

    ax6.set_xlim(np.min(points[:, 0]) - 1, np.max(points[:, 0]) + 1)
    ax6.set_ylim(np.min(points[:, 1]) - 1, np.max(points[:, 1]) + 1)
    ax6.grid(True, alpha=0.3)
    ax6.set_title("最终Delaunay三角网", fontsize=11, weight='bold')

    plt.tight_layout()
    plt.show()


def demonstrate_bowyer_watson_algorithm():
    """演示Bowyer-Watson算法原理"""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 创建简单的点集用于演示
    points = np.array([
        [2, 2], [5, 1], [8, 2], [6, 4], [3, 5]
    ])

    # 运行算法
    bw = BowyerWatson(points)
    bw.run_algorithm()

    # 子图1：算法概述
    ax1 = axes[0, 0]
    ax1.axis('off')

    algorithm_text = r"""
    Bowyer-Watson算法步骤：

    1. 初始化：
       • 创建超级三角形
       • 包含所有数据点

    2. 对每个点重复：
       a) 查找所有外接圆包含该点的三角形
          （称为"坏三角形"）

       b) 删除所有坏三角形，形成"空洞"

       c) 将新点与空洞边界连接
          形成新三角形

    3. 清理：
       • 删除包含超级三角形顶点的三角形

    时间复杂度：O(n²) 最坏情况
                O(n log n) 平均情况

    优点：逻辑清晰，易于实现
    缺点：需要检查所有三角形查找坏三角形
    """

    ax1.text(0.05, 0.95, algorithm_text, transform=ax1.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))

    ax1.set_title("算法概述", fontsize=12, weight='bold')

    # 子图2：坏三角形查找
    ax2 = axes[0, 1]
    ax2.set_aspect('equal')

    # 绘制一个三角形和测试点
    triangle = np.array([[2, 2], [6, 1], [4, 5]])
    test_point = np.array([4, 3])

    # 绘制三角形
    tri_patch = Polygon(triangle, closed=True,
                        edgecolor='blue', facecolor='lightblue',
                        alpha=0.3, linewidth=2)
    ax2.add_patch(tri_patch)

    # 绘制顶点
    for i, (x, y) in enumerate(triangle):
        ax2.plot(x, y, 'bo', markersize=8)
        ax2.text(x + 0.1, y + 0.1, chr(65 + i), fontsize=11, weight='bold')

    # 绘制测试点
    ax2.plot(test_point[0], test_point[1], 'ro', markersize=10)
    ax2.text(test_point[0] + 0.2, test_point[1] + 0.2, 'P', fontsize=11,
             weight='bold', color='red')

    # 计算并绘制外接圆
    center, radius, valid = bw.calculate_circumcircle(
        triangle[0], triangle[1], triangle[2]
    )

    if valid:
        circle = Circle(center, radius, edgecolor='red',
                        facecolor='none', linestyle='--',
                        linewidth=2, alpha=0.5)
        ax2.add_patch(circle)

        # 计算距离
        distance = np.linalg.norm(test_point - center)

        # 显示判断结果
        result = "在圆内" if distance <= radius else "在圆外"
        ax2.text(4, 5.5, f"距离: {distance:.2f}\n半径: {radius:.2f}\n{result}",
                 fontsize=10, ha='center',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    ax2.set_xlim(1, 7)
    ax2.set_ylim(0, 6)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("坏三角形判断：点在圆内？", fontsize=12, weight='bold')

    # 子图3：空洞形成
    ax3 = axes[1, 0]
    ax3.set_aspect('equal')

    # 模拟多个坏三角形形成的空洞
    # 创建几个相邻的三角形
    triangles = [
        [[2, 2], [5, 2], [3.5, 4]],
        [[5, 2], [8, 2], [6.5, 4]],
        [[3.5, 4], [5, 2], [6.5, 4]],
        [[2, 2], [3.5, 4], [2, 6]],
        [[3.5, 4], [6.5, 4], [5, 6]]
    ]

    # 绘制所有三角形
    for tri in triangles:
        poly = Polygon(tri, closed=True,
                       edgecolor='blue', facecolor='lightblue',
                       alpha=0.3, linewidth=1)
        ax3.add_patch(poly)

    # 标记一些为坏三角形
    bad_triangles = [0, 1, 2]  # 前三个是坏三角形
    for idx in bad_triangles:
        tri = triangles[idx]
        poly = Polygon(tri, closed=True,
                       edgecolor='red', facecolor='lightcoral',
                       alpha=0.5, linewidth=2)
        ax3.add_patch(poly)

    # 绘制空洞边界（坏三角形的不共享边）
    hole_edges = [
        ([2, 2], [2, 6]),  # 左侧边
        ([2, 6], [5, 6]),  # 上边
        ([5, 6], [8, 2]),  # 右上斜边
        ([8, 2], [2, 2])  # 下边
    ]

    for edge in hole_edges:
        p1, p2 = edge
        ax3.plot([p1[0], p2[0]], [p1[1], p2[1]],
                 'orange', linewidth=4, alpha=0.7)

    # 绘制插入点
    insert_point = [5, 4]
    ax3.plot(insert_point[0], insert_point[1], 'ro', markersize=12)
    ax3.text(insert_point[0], insert_point[1] + 0.3, '新点',
             fontsize=11, weight='bold', ha='center')

    ax3.set_xlim(1, 9)
    ax3.set_ylim(1, 7)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("空洞形成与边界", fontsize=12, weight='bold')

    # 子图4：重新三角化
    ax4 = axes[1, 1]
    ax4.set_aspect('equal')

    # 绘制空洞边界
    for edge in hole_edges:
        p1, p2 = edge
        ax4.plot([p1[0], p2[0]], [p1[1], p2[1]],
                 'orange', linewidth=2, alpha=0.5)

    # 绘制从新点到空洞边界的连接
    for edge in hole_edges:
        p1, p2 = edge
        # 绘制三角形
        tri_points = [p1, p2, insert_point]
        poly = Polygon(tri_points, closed=True,
                       edgecolor='green', facecolor='lightgreen',
                       alpha=0.4, linewidth=1.5)
        ax4.add_patch(poly)

    # 绘制点
    ax4.plot(insert_point[0], insert_point[1], 'ro', markersize=12)

    ax4.set_xlim(1, 9)
    ax4.set_ylim(1, 7)
    ax4.grid(True, alpha=0.3)
    ax4.set_title("重新三角化", fontsize=12, weight='bold')

    plt.tight_layout()
    plt.show()

    


# 运行演示
print("正在演示Bowyer-Watson算法...")
print("\n1. 算法原理演示")
demonstrate_bowyer_watson_algorithm()

print("\n2. 与Lawson算法对比")
create_bowyer_watson_comparison()

print("\n3. 交互式可视化演示")
bw = visualize_bowyer_watson()

# 打印算法总结
print("\n" + "=" * 70)
print("Bowyer-Watson算法总结")
print("=" * 70)
print("\n核心思想：")
print("  1. 一次性删除所有'坏三角形'（外接圆包含新点的三角形）")
print("  2. 形成'空洞'（多边形区域）")
print("  3. 将新点与空洞边界连接，形成新三角形")
print("\n与Lawson算法的对比：")
print("  Lawson算法：")
print("    • 逐点插入，逐个三角形拆分")
print("    • 局部边翻转优化")
print("    • 渐进式构建")
print("\n  Bowyer-Watson算法：")
print("    • 批量删除坏三角形")
print("    • 整体重新三角化")
print("    • 逻辑更简洁清晰")
print("\n时间复杂度：")
print("  • 最坏情况: O(n²)")
print("  • 平均情况: O(n log n)（使用空间索引时）")
print("  • 实际性能取决于坏三角形查找的效率")