import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# 设置中文字体
# 在字体设置部分添加更多备选字体：
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS', 'Segoe UI Emoji', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False


def demonstrate_hole_evolution():
    """演示空洞从简单到复杂的演变"""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 情况1：单个坏三角形
    ax1 = axes[0, 0]
    ax1.set_aspect('equal')

    # 单个三角形
    A, B, C = np.array([1, 1]), np.array([5, 1]), np.array([3, 4])
    P = np.array([3, 2])

    # 绘制三角形
    tri = Polygon([A, B, C], closed=True,
                  edgecolor='red', facecolor='lightcoral', alpha=0.3)
    ax1.add_patch(tri)

    # 标注
    for point, label in [(A, 'A'), (B, 'B'), (C, 'C'), (P, 'P')]:
        ax1.plot(point[0], point[1], 'ko', markersize=8)
        ax1.text(point[0] + 0.1, point[1] + 0.1, label, fontsize=10)

    ax1.text(3, 4.5, "情况1: 单个坏三角形\n空洞=三角形ABC\n边界: AB, BC, CA",
             ha='center', fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))

    ax1.set_xlim(0, 6)
    ax1.set_ylim(0, 5)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("单个坏三角形", fontsize=11, weight='bold')

    # 情况2：两个相邻坏三角形
    ax2 = axes[0, 1]
    ax2.set_aspect('equal')

    # 两个三角形共享一条边
    A, B, C, D = np.array([1, 1]), np.array([5, 1]), np.array([5, 4]), np.array([1, 4])
    P = np.array([3, 2.5])

    # 两个三角形
    tri1 = Polygon([A, B, C], closed=True,
                   edgecolor='red', facecolor='lightcoral', alpha=0.3)
    tri2 = Polygon([A, C, D], closed=True,
                   edgecolor='red', facecolor='lightcoral', alpha=0.3)
    ax2.add_patch(tri1)
    ax2.add_patch(tri2)

    # 标注
    for point, label in [(A, 'A'), (B, 'B'), (C, 'C'), (D, 'D'), (P, 'P')]:
        ax2.plot(point[0], point[1], 'ko', markersize=8)
        ax2.text(point[0] + 0.1, point[1] + 0.1, label, fontsize=10)

    # 高亮共享边AC（内部边）
    ax2.plot([A[0], C[0]], [A[1], C[1]], 'r-', linewidth=3, alpha=0.5)
    ax2.text(3, 2.5, "共享边AC", fontsize=9, ha='center')

    ax2.text(3, 4.5, "情况2: 两个坏三角形\n空洞=四边形ABCD\n边界: AB, BC, CD, DA",
             ha='center', fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))

    ax2.set_xlim(0, 6)
    ax2.set_ylim(0, 5)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("两个相邻坏三角形", fontsize=11, weight='bold')

    # 情况3：三个坏三角形
    ax3 = axes[1, 0]
    ax3.set_aspect('equal')

    # 三个三角形
    A, B, C, D = np.array([2, 1]), np.array([6, 1]), np.array([6, 4]), np.array([2, 4])
    E = np.array([4, 3])  # 中心点

    triangles = [
        [A, B, E],
        [B, C, E],
        [C, D, E]
    ]

    for tri in triangles:
        poly = Polygon(tri, closed=True,
                       edgecolor='red', facecolor='lightcoral', alpha=0.3)
        ax3.add_patch(poly)

    # 标注
    points_list = [A, B, C, D, E]
    labels = ['A', 'B', 'C', 'D', 'E']
    for point, label in zip(points_list, labels):
        ax3.plot(point[0], point[1], 'ko', markersize=8)
        ax3.text(point[0] + 0.1, point[1] + 0.1, label, fontsize=10)

    ax3.text(4, 4.5, "情况3: 三个坏三角形\n空洞=多边形ABDE\n边界: AB, BD, DE, EA",
             ha='center', fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))

    ax3.set_xlim(1, 7)
    ax3.set_ylim(0, 5)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("三个坏三角形", fontsize=11, weight='bold')

    # 情况4：多个坏三角形形成复杂空洞
    ax4 = axes[1, 1]
    ax4.set_aspect('equal')

    # 创建更复杂的形状
    import matplotlib.path as mpath
    import matplotlib.patches as mpatches

    # 绘制一个星形区域表示复杂空洞
    star_vertices = [
        [3, 1], [4, 3], [6, 3], [4.5, 4], [5, 6],
        [3, 5], [1, 6], [1.5, 4], [0, 3], [2, 3]
    ]

    star_patch = mpatches.Polygon(star_vertices, closed=True,
                                  edgecolor='red', facecolor='lightcoral',
                                  alpha=0.3, linewidth=2)
    ax4.add_patch(star_patch)

    # 标注
    ax4.text(3, 6.5, "情况4: 多个坏三角形\n空洞=复杂多边形\n算法自动找到外边界",
             ha='center', fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))

    # 在空洞内绘制点P
    P_complex = np.array([3, 3.5])
    ax4.plot(P_complex[0], P_complex[1], 'ro', markersize=10)
    ax4.text(P_complex[0] + 0.2, P_complex[1] + 0.2, 'P', fontsize=11, weight='bold')

    ax4.set_xlim(-1, 7)
    ax4.set_ylim(0, 7)
    ax4.grid(True, alpha=0.3)
    ax4.set_title("多个坏三角形形成复杂空洞", fontsize=11, weight='bold')

    plt.tight_layout()
    plt.show()


demonstrate_hole_evolution()