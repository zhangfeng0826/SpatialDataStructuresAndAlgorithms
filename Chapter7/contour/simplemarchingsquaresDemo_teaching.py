"""
Marching Squares 原理图解（只出示意图，不算等高线）
对应教材 7.x 节：等值线追踪算法的几何原理

说明：
1. 本文件是纯绘图脚本：画网格单元、顶点与边的编号、状态编码示例、16 种情形与算法流程，
   末尾保存 marching_squares_principle.png，适合直接放进 PPT 或教材插图。
2. 与同目录 SimpleMarchingSquaresDemo.py 的区别：该文件用 5×5 真实高程数据按 8 个步骤
   实际计算并绘制等值线；本文件不处理任何真实数据，只讲"为什么这样做"。
   讲概念用本文件，演示算法的完整流程用 Demo 版。
3. 需要可直接复用的算法代码时，见 ContourGenerationAlgorithm/marching_squares.py。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
import matplotlib.gridspec as gridspec

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False



# 算法原理图解
fig_principle, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 12))

# 图1：Marching Squares核心思想
ax1.set_title('Marching Squares核心思想', fontsize=16, fontweight='bold', pad=15)

# 绘制一个网格单元
unit_x = [0, 1, 1, 0, 0]
unit_y = [0, 0, 1, 1, 0]
ax1.plot(unit_x, unit_y, 'b-', linewidth=2)

# 标记顶点
vertices = [(0, 0), (1, 0), (1, 1), (0, 1)]
for k, (x, y) in enumerate(vertices):
    ax1.plot(x, y, 'ro', markersize=10)
    ax1.text(x + 0.1, y + 0.1, f'v{k}', fontsize=12, fontweight='bold')

# 标记边
edges = ['边0(底)', '边1(右)', '边2(顶)', '边3(左)']
edge_pos = [(0.5, -0.2), (1.2, 0.5), (0.5, 1.2), (-0.2, 0.5)]
for label, (x, y) in zip(edges, edge_pos):
    ax1.text(x, y, label, fontsize=11,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))

# 状态编码示意
ax1.text(-0.5, 0.5, '状态编码:\n4位二进制\nb₃b₂b₁b₀', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow'))

# 查找表示意
ax1.text(1.5, 0.5, '16种情况\n查找表', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='orange'))

ax1.set_xlim(-1, 2)
ax1.set_ylim(-0.5, 1.5)
ax1.set_aspect('equal')
ax1.axis('off')

# 图2：状态编码示例
ax2.set_title('状态编码示例 (4种情况)', fontsize=16, fontweight='bold', pad=15)

cases = [
    (0, "0000", "全低于阈值", [(0, 0), (1, 0), (1, 1), (0, 1)], [0, 0, 0, 0]),
    (5, "0101", "对角线高", [(0, 0), (1, 0), (1, 1), (0, 1)], [1, 0, 1, 0]),
    (10, "1010", "对角线高", [(0, 0), (1, 0), (1, 1), (0, 1)], [0, 1, 0, 1]),
    (15, "1111", "全高于阈值", [(0, 0), (1, 0), (1, 1), (0, 1)], [1, 1, 1, 1])
]

for idx, (state, binary, desc, vertices, bits) in enumerate(cases):
    # 计算子图位置
    row = idx // 2
    col = idx % 2
    x_offset = col * 1.5
    y_offset = row * 1.5

    # 绘制单元
    x_vals = [v[0] + x_offset for v in vertices] + [vertices[0][0] + x_offset]
    y_vals = [v[1] + y_offset for v in vertices] + [vertices[0][1] + y_offset]

    ax2.plot(x_vals, y_vals, 'b-', linewidth=1.5)

    # 标记顶点状态
    for k, (x, y, bit) in enumerate(zip(x_vals[:-1], y_vals[:-1], bits)):
        color = 'green' if bit else 'red'
        ax2.plot(x, y, 'o', markersize=8, color=color, markeredgecolor='black')
        ax2.text(x, y - 0.15, str(bit), fontsize=10, fontweight='bold', ha='center')

    # 显示状态信息
    ax2.text(x_offset + 0.5, y_offset + 1.2, f'{binary} ({state})',
             fontsize=11, ha='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow'))
    ax2.text(x_offset + 0.5, y_offset - 0.3, desc, fontsize=9, ha='center')

ax2.set_xlim(-0.5, 3)
ax2.set_ylim(-0.5, 3)
ax2.set_aspect('equal')
ax2.axis('off')

# 图3：线性插值原理
ax3.set_title('线性插值计算原理', fontsize=16, fontweight='bold', pad=15)

# 绘制一条边
x_edge = [0, 3]
z_edge = [15, 30]  # 高程值
threshold = 22

ax3.plot(x_edge, z_edge, 'b-', linewidth=3, label='边上的高程变化')
ax3.plot(x_edge, [threshold, threshold], 'r--', linewidth=2, label=f'阈值={threshold}')

# 计算交点
t = (threshold - z_edge[0]) / (z_edge[1] - z_edge[0])
x_int = x_edge[0] + t * (x_edge[1] - x_edge[0])

# 标记点
ax3.plot(x_edge, z_edge, 'ko', markersize=8)
ax3.text(x_edge[0], z_edge[0] - 1, f'z₁={z_edge[0]}', fontsize=11, ha='center')
ax3.text(x_edge[1], z_edge[1] + 1, f'z₂={z_edge[1]}', fontsize=11, ha='center')

# 标记交点
ax3.plot([x_int], [threshold], 'ro', markersize=12, label='插值交点')
ax3.plot([x_int, x_int], [0, threshold], 'k:', linewidth=1)
ax3.plot([0, x_int], [threshold, threshold], 'k:', linewidth=1)

# 显示插值公式
formula = f"t = (C - z₁) / (z₂ - z₁)\n  = ({threshold} - {z_edge[0]}) / ({z_edge[1]} - {z_edge[0]})\n  = {t:.2f}"
ax3.text(1.5, 25, formula, fontsize=11,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue'))

ax3.set_xlabel('边的位置', fontsize=12)
ax3.set_ylabel('高程值', fontsize=12)
ax3.set_xlim(-0.5, 3.5)
ax3.set_ylim(10, 35)
ax3.grid(True, alpha=0.3)
ax3.legend(loc='lower right')

# 图4：算法流程图
ax4.set_title('Marching Squares算法流程', fontsize=16, fontweight='bold', pad=15)
ax4.axis('off')

# 绘制流程图
steps = [
    ("输入", "高程网格数据", (0.2, 0.8)),
    ("二值化", f"阈值={threshold}", (0.2, 0.65)),
    ("遍历单元", "每个2×2网格", (0.2, 0.5)),
    ("状态编码", "4位二进制", (0.2, 0.35)),
    ("查找表", "16种情况", (0.2, 0.2)),
    ("线性插值", "计算交点", (0.6, 0.35)),
    ("连接线段", "形成等高线", (0.6, 0.5)),
    ("输出", "等高线矢量", (0.6, 0.65))
]

# 绘制框和箭头
for i, (title, desc, (x, y)) in enumerate(steps):
    # 绘制框
    facecolor = 'lightblue' if i < 5 else 'lightgreen'
    rect = plt.Rectangle((x - 0.08, y - 0.05), 0.16, 0.1,
                         facecolor=facecolor, edgecolor='blue',
                         linewidth=2, alpha=0.8)
    ax4.add_patch(rect)

    # 添加文本
    ax4.text(x, y + 0.02, title, fontsize=11, fontweight='bold',
             ha='center', va='center')
    ax4.text(x, y - 0.02, desc, fontsize=9, ha='center', va='center')

    # 绘制箭头（垂直方向）
    if i < len(steps) - 1 and steps[i + 1][2][0] == x:
        ax4.annotate('', xy=(x, y - 0.05), xytext=(x, y - 0.15),
                     arrowprops=dict(arrowstyle='->', lw=2))

    # 绘制箭头（水平方向）
    if i == 4:  # 从查找表到线性插值
        ax4.annotate('', xy=(0.36, 0.2), xytext=(0.44, 0.2),
                     arrowprops=dict(arrowstyle='->', lw=2))
        ax4.annotate('', xy=(0.36, 0.35), xytext=(0.44, 0.35),
                     arrowprops=dict(arrowstyle='->', lw=2))

# 添加说明
ax4.text(0.1, 0.95, 'Marching Squares算法特点:', fontsize=12, fontweight='bold')
features = [
    "• 扫描所有网格单元",
    "• 16种标准化情况",
    "• 线性插值保证精度",
    "• 适用于规则网格数据",
    "• 效率高，实现简单"
]

for i, feature in enumerate(features):
    ax4.text(0.1, 0.85 - i * 0.05, feature, fontsize=10)

plt.suptitle('Marching Squares算法原理图解', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('marching_squares_principle.png', dpi=300, bbox_inches='tight')
print("已保存: marching_squares_principle.png")
plt.show()

print("\n所有图片生成完成！适合用于PPT和教材。")