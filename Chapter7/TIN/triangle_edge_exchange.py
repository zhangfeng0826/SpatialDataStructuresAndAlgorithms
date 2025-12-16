import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.collections import PatchCollection

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

"""
不满足该性质的三角网（一个三角形的外接圆内包含一个点），然后通过“边交换”将其变为满足性质的三角网
教学演示。这个例子能够直观展示 **“空外接圆性质”** 和 **“边交换/对角线翻转”** 是如何运作的。

### **第一步：构造一个不满足Delaunay性质的三角网**

假设我们有四个点：**A**, **B**, **C**, **D**。我们以一种“糟糕的”方式将它们三角化。

1.  **点的位置（可以这样画）**：
    *   **A** 和 **C** 相对较远，在水平方向。
    *   **B** 和 **D** 在 **A** 和 **C** 之间，一上一下。
    *   具体来说：A(0,0)， B(3,2)， C(6,0)， D(3,-1)。

2.  **“糟糕的”三角剖分**：
    *   我们选择连接 **A-B-C** 构成一个三角形，再连接 **A-C-D** 构成另一个三角形。
    *   这两个三角形共用边 **AC**，四个点形成四边形 **AB**↔**BC**↔**CD**↔**DA**。
    *   此时，**对角线是 AC**。

    

3.  **验证它违反了“空外接圆性质”**：
    *   让我们重点看三角形 **ABC**。
    *   画出三角形 **ABC** 的**外接圆**（经过A、B、C三点的圆）。你可以用几何软件，或者估算：圆心在AC的中垂线和AB/BC中垂线的交点附近。
    *   **关键观察**：点 **D** 的位置，正好落入了这个外接圆的**内部**！
    *   **结论**：这个三角网**不满足Delaunay性质**，因为三角形ABC的外接圆包含了另一个点D。

### **第二步：进行“边交换”或“对角线翻转”**

Lawson算法的核心思想就是检测并修复这种情况。

1.  **识别凸四边形**：
    *   四边形 **ABCD** 是凸四边形（所有内角都小于180度）。这是进行边交换的前提。

2.  **执行翻转**：
    *   当前的对角线是 **AC**。
    *   我们将其**删除**。
    *   连接另一条对角线 **BD**。
    *   现在，三角网变成了由三角形 **ABD** 和三角形 **BCD** 组成。

    

### **第三步：验证新三角网满足Delaunay性质**

1.  **检查新三角形 ABD**：
    *   画出三角形 ABD 的外接圆。
    *   观察点 **C** 是否在这个圆内？你会发现，点 **C** 在这个圆**之外**。
2.  **检查新三角形 BCD**：
    *   画出三角形 BCD 的外接圆。
    *   观察点 **A** 是否在这个圆内？你会发现，点 **A** 也在这个圆**之外**。

3.  **结论**：
    *   经过边交换后，**每一个三角形的外接圆内部都不再包含其他顶点**。
    *   新的三角网**满足Delaunay的空外接圆性质**。

### **第四步：直观感受为什么交换后更优**

让学生比较交换前后的三角形形状：
*   **交换前**：三角形ABC和ADC可能都比较“瘦长”，尤其是角A和角C可能非常尖锐。
*   **交换后**：三角形ABD和BCD看起来更“匀称”，所有内角都变得更接近，最小内角增大了。

这正是 **“最大化最小角性质”** 的直观体现！通过这次翻转，我们获得了质量更高的三角形网格。

---

### **教学要点总结（可以这样向学生解释）**

1.  **判据**：Delaunay三角剖分有一个简单的**局部测试方法**——检查任意两个相邻三角形构成的凸四边形的对角线是否需要交换。
2.  **方法**：如果四边形的两个三角形不满足空外接圆性质（即其中一个三角形的外接圆包含了第四点），那么**交换对角线**一定能使它们满足。
3.  **过程**：这个“检查-交换”的过程可以像波浪一样传播出去，直到整个三角网的每一个局部都满足这个性质，那么整个网络就是Delaunay三角网。
4.  **算法联系**：**Lawson算法**就是在每次插入新点后，在其周围不断进行这种局部检查和交换，直到无法再交换为止。**Bowyer-Watson算法**中的“空洞”边界，在重新连接时，本质上也是为了保证生成的新三角形满足这个性质。

这个简单的四点是理解所有Delaunay三角剖分算法的**基石**。掌握了这个例子，学生就理解了Delaunay算法的核心优化机制。


这段代码将生成两个主要图像：

第一组图（4个子图）展示了完整的边交换过程：
步骤1：初始的"糟糕"三角剖分，对角线是AC

步骤2：显示三角形ABC的外接圆包含了点D，证明违反了Delaunay性质

步骤3：展示边交换过程，从对角线AC翻转到对角线BD

步骤4：交换后的三角网，验证满足Delaunay性质

第二组图对比了交换前后的三角形质量：
左侧：交换前的三角形，标注了各个内角度数，最小内角较小

右侧：交换后的三角形，标注了内角度数，最小内角明显增大

关键教学点体现在代码中：
calculate_circumcircle()函数：计算三角形的外接圆圆心和半径

is_point_in_circle()函数：判断点是否在圆内，用于验证空外接圆性质

边交换的可视化：清晰展示对角线从AC翻转到BD的过程

三角形质量对比：通过计算和显示内角度数，直观展示"最大化最小角"性质

这个可视化示例完美地展示了Delaunay三角剖分的核心机制，非常适合课堂教学使用！


"""



# 定义四个点的坐标
points = {
    'A': np.array([0, 0]),
    'B': np.array([3, 2]),
    'C': np.array([6, 0]),
    'D': np.array([3, -1])
}


def calculate_circumcircle(p1, p2, p3):
    """计算三角形的外接圆"""
    # 解线性方程求圆心
    A = np.array([
        [2 * (p1[0] - p2[0]), 2 * (p1[1] - p2[1])],
        [2 * (p2[0] - p3[0]), 2 * (p2[1] - p3[1])]
    ])
    B = np.array([
        p1[0] ** 2 - p2[0] ** 2 + p1[1] ** 2 - p2[1] ** 2,
        p2[0] ** 2 - p3[0] ** 2 + p2[1] ** 2 - p3[1] ** 2
    ])

    # 解方程求圆心
    try:
        center = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        # 如果三点共线，返回None
        return None, 0

    # 计算半径
    radius = np.linalg.norm(p1 - center)

    return center, radius


def is_point_in_circle(point, center, radius, epsilon=1e-6):
    """判断点是否在圆内（包括边界）"""
    distance = np.linalg.norm(point - center)
    return distance <= radius + epsilon


def plot_triangulation(ax, points_dict, triangles, title, show_circle=None, highlight_quad=False):
    """绘制三角剖分"""
    ax.clear()

    # 绘制所有点
    for name, coord in points_dict.items():
        ax.plot(coord[0], coord[1], 'ko', markersize=10, zorder=5)
        ax.text(coord[0] + 0.1, coord[1] + 0.1, name, fontsize=12, weight='bold', zorder=6)

    # 绘制三角形
    for i, (p1_name, p2_name, p3_name) in enumerate(triangles):
        p1, p2, p3 = points_dict[p1_name], points_dict[p2_name], points_dict[p3_name]
        triangle = Polygon([p1, p2, p3], closed=True,
                           edgecolor='blue', facecolor='lightblue',
                           alpha=0.3, linewidth=2)
        ax.add_patch(triangle)

        # 标记三角形序号
        centroid = (p1 + p2 + p3) / 3
        ax.text(centroid[0], centroid[1], f'T{i + 1}', fontsize=10,
                weight='bold', color='darkblue', ha='center', va='center')

    # 如果需要显示外接圆
    if show_circle is not None:
        center, radius = show_circle
        circle = Circle(center, radius, edgecolor='red', facecolor='none',
                        linewidth=2, linestyle='--', alpha=0.7)
        ax.add_patch(circle)

        # 标记圆心
        ax.plot(center[0], center[1], 'rx', markersize=8)

    # 如果需要高亮四边形
    if highlight_quad:
        # 获取四边形顶点
        quad_points = [points_dict['A'], points_dict['B'],
                       points_dict['C'], points_dict['D']]
        polygon = Polygon(quad_points, closed=True,
                          edgecolor='green', facecolor='none',
                          linewidth=3, linestyle=':', alpha=0.8)
        ax.add_patch(polygon)

    # 设置坐标轴
    ax.set_xlim(-1, 7)
    ax.set_ylim(-2, 3)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=14, weight='bold', pad=15)

    # 添加图例
    ax.plot([], [], 'ko', markersize=8, label='数据点')
    ax.plot([], [], color='blue', linewidth=2, label='三角形边')
    if show_circle is not None:
        ax.plot([], [], color='red', linewidth=2, linestyle='--', label='外接圆')
    if highlight_quad:
        ax.plot([], [], color='green', linewidth=3, linestyle=':', label='凸四边形')
    ax.legend(loc='upper right')


def create_animation_style_plots():
    """创建动画风格的多图展示"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    # 步骤1：初始的"糟糕"三角剖分
    triangles_before = [('A', 'B', 'C'), ('A', 'C', 'D')]
    plot_triangulation(axes[0], points, triangles_before,
                       "步骤1: 初始三角剖分 (违反Delaunay性质)")

    # 步骤2：显示三角形ABC的外接圆包含点D
    center_abc, radius_abc = calculate_circumcircle(points['A'], points['B'], points['C'])
    plot_triangulation(axes[1], points, triangles_before,
                       "步骤2: 验证违反空外接圆性质",
                       show_circle=(center_abc, radius_abc),
                       highlight_quad=True)

    # 在图上标注关键信息
    # 检查点D是否在圆内
    d_in_circle = is_point_in_circle(points['D'], center_abc, radius_abc)
    axes[1].text(3, -1.5, f"点D在圆内: {d_in_circle}",
                 fontsize=11, style='italic', color='red',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))
    axes[1].text(center_abc[0], center_abc[1] + radius_abc + 0.2,
                 "三角形ABC的外接圆", fontsize=9, color='red', ha='center')

    # 步骤3：进行边交换（对角线翻转）
    # 绘制交换过程
    axes[2].clear()

    # 绘制四边形和两条对角线
    quad_points = [points['A'], points['B'], points['C'], points['D']]
    polygon = Polygon(quad_points, closed=True,
                      edgecolor='green', facecolor='none',
                      linewidth=3, linestyle=':', alpha=0.8)
    axes[2].add_patch(polygon)

    # 绘制点
    for name, coord in points.items():
        axes[2].plot(coord[0], coord[1], 'ko', markersize=10)
        axes[2].text(coord[0] + 0.1, coord[1] + 0.1, name, fontsize=12, weight='bold')

    # 绘制旧对角线（红色虚线）
    axes[2].plot([points['A'][0], points['C'][0]],
                 [points['A'][1], points['C'][1]],
                 'r--', linewidth=2, label='旧对角线 (AC)')

    # 绘制新对角线（绿色实线）
    axes[2].plot([points['B'][0], points['D'][0]],
                 [points['B'][1], points['D'][1]],
                 'g-', linewidth=3, label='新对角线 (BD)')

    # 添加翻转箭头
    mid_ac = (points['A'] + points['C']) / 2
    mid_bd = (points['B'] + points['D']) / 2
    axes[2].annotate('翻转', xy=mid_ac, xytext=mid_bd,
                     arrowprops=dict(arrowstyle='<->', color='purple', lw=2),
                     fontsize=12, weight='bold', color='purple',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    axes[2].set_xlim(-1, 7)
    axes[2].set_ylim(-2, 3)
    axes[2].set_aspect('equal', adjustable='box')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_title("步骤3: 边交换（对角线翻转）", fontsize=14, weight='bold', pad=15)
    axes[2].legend(loc='upper right')

    # 步骤4：交换后的Delaunay三角剖分
    triangles_after = [('A', 'B', 'D'), ('B', 'C', 'D')]

    # 检查新三角形的外接圆
    center_abd, radius_abd = calculate_circumcircle(points['A'], points['B'], points['D'])
    center_bcd, radius_bcd = calculate_circumcircle(points['B'], points['C'], points['D'])

    plot_triangulation(axes[3], points, triangles_after,
                       "步骤4: 交换后的Delaunay三角剖分",
                       highlight_quad=False)

    # 添加验证信息
    # 检查三角形ABD的外接圆是否包含点C
    c_in_abd = is_point_in_circle(points['C'], center_abd, radius_abd)
    # 检查三角形BCD的外接圆是否包含点A
    a_in_bcd = is_point_in_circle(points['A'], center_bcd, radius_bcd)

    info_text = f"验证结果：\n"
    info_text += f"• 点C在圆ABD内: {c_in_abd}\n"
    info_text += f"• 点A在圆BCD内: {a_in_bcd}\n"
    info_text += f"✓ 满足Delaunay性质: {not (c_in_abd or a_in_bcd)}"

    axes[3].text(0.5, -1.8, info_text, fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.9),
                 transform=axes[3].transData)

    plt.tight_layout()
    plt.show()

    # 额外绘制三角形质量对比图
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 绘制交换前的三角形
    plot_triangulation(ax1, points, triangles_before,
                       "交换前：三角形质量较差", highlight_quad=True)

    # 计算并标注角度
    def calculate_angles(p1, p2, p3):
        """计算三角形的三个内角（角度制）"""
        # 顶点p1处的角
        v1 = p2 - p1
        v2 = p3 - p1
        angle1 = np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))))

        # 顶点p2处的角
        v1 = p1 - p2
        v2 = p3 - p2
        angle2 = np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))))

        # 顶点p3处的角（用180度减去前两个角）
        angle3 = 180.0 - angle1 - angle2

        return angle1, angle2, angle3

    # 标注交换前三角形的角度
    angles_abc = calculate_angles(points['A'], points['B'], points['C'])
    angles_acd = calculate_angles(points['A'], points['C'], points['D'])

    # 在三角形ABC内部标注角度
    centroid_abc = (points['A'] + points['B'] + points['C']) / 3
    for i, angle in enumerate(angles_abc):
        pos = centroid_abc + 0.5 * (np.array([np.cos(i * 2 * np.pi / 3), np.sin(i * 2 * np.pi / 3)]))
        ax1.text(pos[0], pos[1], f"{angle:.1f}°", fontsize=9, color='darkred',
                 ha='center', va='center', bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))

    ax1.text(1, 2.5, f"最小内角: {min(min(angles_abc), min(angles_acd)):.1f}°",
             fontsize=11, color='red', weight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))

    # 绘制交换后的三角形
    plot_triangulation(ax2, points, triangles_after,
                       "交换后：三角形质量改善", highlight_quad=False)

    # 标注交换后三角形的角度
    angles_abd = calculate_angles(points['A'], points['B'], points['D'])
    angles_bcd = calculate_angles(points['B'], points['C'], points['D'])

    # 在三角形ABD内部标注角度
    centroid_abd = (points['A'] + points['B'] + points['D']) / 3
    for i, angle in enumerate(angles_abd):
        pos = centroid_abd + 0.5 * (np.array([np.cos(i * 2 * np.pi / 3), np.sin(i * 2 * np.pi / 3)]))
        ax2.text(pos[0], pos[1], f"{angle:.1f}°", fontsize=9, color='darkgreen',
                 ha='center', va='center', bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))

    ax2.text(1, 2.5, f"最小内角: {min(min(angles_abd), min(angles_bcd)):.1f}°",
             fontsize=11, color='green', weight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))

    plt.tight_layout()
    plt.show()


def create_interactive_example():
    """创建一个交互式示例，让用户可以点击进行边交换"""
    from matplotlib.widgets import Button

    fig, ax = plt.subplots(figsize=(8, 6))
    plt.subplots_adjust(bottom=0.2)

    # 初始状态
    triangles = [('A', 'B', 'C'), ('A', 'C', 'D')]
    is_flipped = False

    def update_plot():
        ax.clear()
        if not is_flipped:
            plot_triangulation(ax, points, triangles,
                               "点击按钮进行边交换", highlight_quad=True)
            # 显示外接圆
            center_abc, radius_abc = calculate_circumcircle(points['A'], points['B'], points['C'])
            circle = Circle(center_abc, radius_abc, edgecolor='red', facecolor='none',
                            linewidth=2, linestyle='--', alpha=0.7)
            ax.add_patch(circle)
            ax.text(3, -1.5, "当前: 违反Delaunay性质",
                    fontsize=11, color='red', weight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))
        else:
            triangles_flipped = [('A', 'B', 'D'), ('B', 'C', 'D')]
            plot_triangulation(ax, points, triangles_flipped,
                               "边交换完成 - 满足Delaunay性质")
            ax.text(3, -1.5, "当前: 满足Delaunay性质",
                    fontsize=11, color='green', weight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))

    def flip_triangles(event):
        nonlocal is_flipped
        is_flipped = not is_flipped
        update_plot()
        plt.draw()

    # 创建按钮
    ax_button = plt.axes([0.4, 0.05, 0.2, 0.075])
    button = Button(ax_button, '执行边交换')
    button.on_clicked(flip_triangles)

    update_plot()
    plt.show()


# 运行主绘图函数
print("正在绘制Delaunay边交换教学图示...")
create_animation_style_plots()

print("\n" + "=" * 60)
print("算法要点总结:")
print("=" * 60)
print("1. Delaunay三角剖分的核心性质：")
print("   • 空外接圆性质：任意三角形的外接圆内不包含其他点")
print("   • 最大化最小角性质：在所有三角剖分中最小内角最大")
print("\n2. 边交换（对角线翻转）过程：")
print("   • 检测凸四边形中违反空外接圆性质的相邻三角形")
print("   • 交换四边形的对角线")
print("   • 局部优化，传播到整个网格")
print("\n3. 教学演示展示了：")
print("   • 初始三角网违反Delaunay性质")
print("   • 通过边交换修复问题")
print("   • 交换后三角形质量得到改善")

# 如果要运行交互式示例，取消下面的注释
# print("\n正在启动交互式示例...")
# create_interactive_example()