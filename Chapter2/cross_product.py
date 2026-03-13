import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def plot_cross_product_test():
    """绘制叉积判断左右侧的示意图"""

    # 定义点
    A = np.array([0, 0])  # 线段起点
    B = np.array([4, 0])  # 线段终点

    # 测试点
    P_left = np.array([2, 2])  # 左侧点
    P_right = np.array([2, -2])  # 右侧点
    P_on = np.array([2, 0])  # 线上点

    # 计算叉积
    AB = B - A

    def cross_product(P):
        AP = P - A
        return AB[0] * AP[1] - AB[1] * AP[0]

    cross_left = cross_product(P_left)  # 正值
    cross_right = cross_product(P_right)  # 负值
    cross_on = cross_product(P_on)  # 零

    # 创建图形（分成三个子图）
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 子图 1: 左侧点
    ax1 = axes[0]
    ax1.arrow(A[0], A[1], B[0] - A[0], B[1] - A[1],
              head_width=0.2, head_length=0.3,
              fc='blue', ec='blue', linewidth=2,
              length_includes_head=True)
    ax1.plot(A[0], A[1], 'bo', markersize=10)
    ax1.plot(B[0], B[1], 'bo', markersize=10)
    ax1.plot(P_left[0], P_left[1], 'go', markersize=12)

    # 绘制向量
    ax1.arrow(A[0], A[1], P_left[0] - A[0], P_left[1] - A[1],
              head_width=0.15, head_length=0.25,
              fc='green', ec='green', linestyle='--',
              alpha=0.6, length_includes_head=True)

    # 标注点
    ax1.text(A[0] - 0.3, A[1] - 0.3, 'A', fontsize=14, fontweight='bold', color='blue')
    ax1.text(B[0] + 0.1, B[1] - 0.3, 'B', fontsize=14, fontweight='bold', color='blue')
    ax1.text(P_left[0] + 0.2, P_left[1] + 0.2, 'P', fontsize=14, fontweight='bold', color='green')

    # 绘制角度弧
    angle = np.linspace(0, np.arctan2(P_left[1] - A[1], P_left[0] - A[0]), 100)
    arc_x = 0.8 * np.cos(angle)
    arc_y = 0.8 * np.sin(angle)
    ax1.plot(arc_x, arc_y, 'r-', linewidth=2)
    ax1.text(1.0, 0.3, 'θ', fontsize=12, fontweight='bold', color='red')

    ax1.set_title(f'左侧：叉积 = {cross_left:.1f} > 0', fontsize=12)
    ax1.set_xlim(-1, 5)
    ax1.set_ylim(-1, 3)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')

    # 子图 2: 右侧点
    ax2 = axes[1]
    ax2.arrow(A[0], A[1], B[0] - A[0], B[1] - A[1],
              head_width=0.2, head_length=0.3,
              fc='blue', ec='blue', linewidth=2,
              length_includes_head=True)
    ax2.plot(A[0], A[1], 'bo', markersize=10)
    ax2.plot(B[0], B[1], 'bo', markersize=10)
    ax2.plot(P_right[0], P_right[1], 'ro', markersize=12)

    # 绘制向量
    ax2.arrow(A[0], A[1], P_right[0] - A[0], P_right[1] - A[1],
              head_width=0.15, head_length=0.25,
              fc='red', ec='red', linestyle='--',
              alpha=0.6, length_includes_head=True)

    # 标注点
    ax2.text(A[0] - 0.3, A[1] - 0.3, 'A', fontsize=14, fontweight='bold', color='blue')
    ax2.text(B[0] + 0.1, B[1] - 0.3, 'B', fontsize=14, fontweight='bold', color='blue')
    ax2.text(P_right[0] + 0.2, P_right[1] - 0.5, 'P', fontsize=14, fontweight='bold', color='red')

    # 绘制角度弧（顺时针）
    angle = np.linspace(0, np.arctan2(P_right[1] - A[1], P_right[0] - A[0]), 100)
    arc_x = 0.8 * np.cos(angle)
    arc_y = 0.8 * np.sin(angle)
    ax2.plot(arc_x, arc_y, 'r-', linewidth=2)
    ax2.text(1.0, -0.5, 'θ', fontsize=12, fontweight='bold', color='red')

    ax2.set_title(f'右侧：叉积 = {cross_right:.1f} < 0', fontsize=12)
    ax2.set_xlim(-1, 5)
    ax2.set_ylim(-3, 1)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    # 子图 3: 线上点
    ax3 = axes[2]
    ax3.arrow(A[0], A[1], B[0] - A[0], B[1] - A[1],
              head_width=0.2, head_length=0.3,
              fc='blue', ec='blue', linewidth=2,
              length_includes_head=True)
    ax3.plot(A[0], A[1], 'bo', markersize=10)
    ax3.plot(B[0], B[1], 'bo', markersize=10)
    ax3.plot(P_on[0], P_on[1], 'mo', markersize=12)

    # 绘制向量
    ax3.arrow(A[0], A[1], P_on[0] - A[0], P_on[1] - A[1],
              head_width=0.15, head_length=0.25,
              fc='magenta', ec='magenta', linestyle='--',
              alpha=0.6, length_includes_head=True)

    # 标注点
    ax3.text(A[0] - 0.3, A[1] - 0.3, 'A', fontsize=14, fontweight='bold', color='blue')
    ax3.text(B[0] + 0.1, B[1] - 0.3, 'B', fontsize=14, fontweight='bold', color='blue')
    ax3.text(P_on[0] + 0.2, P_on[1] + 0.3, 'P', fontsize=14, fontweight='bold', color='magenta')

    ax3.set_title(f'线上：叉积 = {cross_on:.1f} = 0', fontsize=12)
    ax3.set_xlim(-1, 5)
    ax3.set_ylim(-1, 3)
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')

    # 整体标题
    fig.suptitle('叉积判断点与有向线段的位置关系\n' +
                 '公式：cross = (Bx - Ax)(Py - Ay) - (By - Ay)(Px - Ax)',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.show()

    # 打印计算结果
    print("=" * 60)
    print("叉积计算结果:")
    print(f"左侧点 P{P_left}: 叉积 = {cross_left:.1f} > 0 → 点在左侧 ✅")
    print(f"右侧点 P{P_right}: 叉积 = {cross_right:.1f} < 0 → 点在右侧 ✅")
    print(f"线上点 P{P_on}: 叉积 = {cross_on:.1f} = 0 → 点在线上 ✅")
    print("=" * 60)


# 运行绘图
if __name__ == "__main__":
    plot_cross_product_test()
