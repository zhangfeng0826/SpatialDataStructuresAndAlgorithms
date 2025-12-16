import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import matplotlib.font_manager as fm


# 目标点到NW象限的最小可能距离计算图示
"""
图中包含的关键信息：
(1)当前节点点 (tx, ty): 红色圆点，坐标为(5,5)
(2)目标点 (x, y): 蓝色圆点，坐标为(8,7)
(3)NW象限区域: 蓝色虚线框标识的区域，范围为 [(-∞,tx]×ty,+∞)
(4)最近点计算:
closest_x = min(target_x, center_x) = min(8, 5) = 5
closest_y = max(target_y, center_y) = max(7, 5) = 7
(5)最小可能距离: 绿色连线表示目标点到最近点的距离
代码中关键部分的图示体现：
(1)min_x = min(target_point.x, node.point.x) 对应图中的 closest_x 计算
(2)max_y = max(target_point.y, node.point.y) 对应图中的 closest_y 计算
(3)距离计算公式 √[(target_point.x - min_x)² + (target_point.y - max_y)²] 在图中以标注形式显示
该图清晰地展示了如何计算目标点到NW象限区域的最小可能距离，用于四叉树最近邻搜索中的剪枝判断。

"""
# 获取系统可用字体
fonts = [f.name for f in fm.fontManager.ttflist]
print("可用字体:", fonts)

# 选择一个支持中文的字体
plt.rcParams['font.family'] = 'Microsoft YaHei'  # 或其他中文字体

# 创建图形
fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# 设置坐标轴
ax.set_xlim(-2, 12)
ax.set_ylim(-2, 12)
ax.set_aspect('equal')

# 当前节点点 (中心点)
center_x, center_y = 5, 5
ax.plot(center_x, center_y, 'ro', markersize=8, label='当前节点点 (tx, ty)')

# 目标点
target_x, target_y = 8, 7
ax.plot(target_x, target_y, 'bo', markersize=8, label='目标点 (x, y)')

# 绘制四个象限边界线
ax.axhline(y=center_y, color='k', linestyle='--', alpha=0.5)
ax.axvline(x=center_x, color='k', linestyle='--', alpha=0.5)

# 标注象限区域
ax.text(2.5, 7.5, 'NW\n(-∞,tx]×[ty,+∞)', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
ax.text(7.5, 7.5, 'NE\n[tx,+∞)×[ty,+∞)', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
ax.text(2.5, 2.5, 'SW\n(-∞,tx]×(-∞,ty]', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
ax.text(7.5, 2.5, 'SE\n[tx,+∞)×(-∞,ty]', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightpink", alpha=0.7))

# 以NW象限为例，绘制最小距离计算
# NW象限范围: x <= center_x, y >= center_y
nw_rect = patches.Rectangle((-2, center_y), center_x+2, 7-center_y,
                           linewidth=2, edgecolor='blue', facecolor='none', hatch='///')
ax.add_patch(nw_rect)

# 计算目标点到NW象限的最近点
closest_x = min(target_x, center_x)  # closest_x = center_x = 5
closest_y = max(target_y, center_y)  # closest_y = target_y = 7
ax.plot(closest_x, closest_y, 'go', markersize=8, label='最近点 (5, 7)')

# 绘制距离线
ax.plot([target_x, closest_x], [target_y, closest_y], 'g-', linewidth=2, label='最小可能距离')

# 添加标注
ax.annotate(f'最小距离 = {np.sqrt((target_x-closest_x)**2 + (target_y-closest_y)**2):.2f}',
            xy=((target_x+closest_x)/2, (target_y+closest_y)/2),
            xytext=(9, 9),
            arrowprops=dict(arrowstyle='->', color='green'),
            fontsize=10, color='green')

# 添加图例
ax.legend(loc='upper left', bbox_to_anchor=(0, 1))

# 设置网格
ax.grid(True, alpha=0.3)

plt.title('目标点到NW象限的最小可能距离计算')
plt.xlabel('X 坐标')
plt.ylabel('Y 坐标')

plt.tight_layout()
plt.show()
