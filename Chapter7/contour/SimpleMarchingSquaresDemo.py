"""
Marching Squares 分步演示（5×5 手工高程矩阵，8 个步骤出图）
对应教材 7.x 节：等值线生成过程的分步讲解

说明：
1. 本文件用 5×5 手工高程矩阵和简化查找表，按"原始数据→二值化→划网格→状态编码→
   查表→线性插值→等值线段→完整等高线"的顺序逐步画图并保存 step*.png，面向课堂讲解。
2. 与同目录 simplemarchingsquaresDemo_teaching.py 的区别：后者只画原理示意图
   （单元、顶点、边编号、16 种情形），不产生任何真实等高线数据；本文件会实际算等值线段。
   讲原理看 teaching 版，看完整流程看图 → 用本文件。
3. 注意：第 8 步的完整等高线是直接调用 skimage.measure.find_contours 得到的，前面几步
   才是自写的状态编码与插值；自写实现的完整版见 ContourGenerationAlgorithm/marching_squares.py。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
import matplotlib.gridspec as gridspec

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建示例数据
np.random.seed(42)
x = np.linspace(0, 4, 5)
y = np.linspace(0, 4, 5)
X, Y = np.meshgrid(x, y)

# 创建一个有趣的地形
Z = np.array([
    [10, 15, 25, 20, 12],
    [12, 22, 28, 25, 15],
    [15, 25, 32, 28, 18],
    [18, 28, 30, 25, 20],
    [20, 22, 25, 22, 18]
])

threshold = 24  # 等高线阈值

# Marching Squares查找表（简化）
lookup_table = {
    0: [], 1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)],
    4: [(1, 2)], 5: [(3, 0), (1, 2)], 6: [(0, 2)], 7: [(3, 2)],
    8: [(2, 3)], 9: [(0, 2)], 10: [(3, 0), (1, 2)], 11: [(1, 2)],
    12: [(1, 3)], 13: [(0, 1)], 14: [(3, 0)], 15: []
}

# ============================= 步骤1：原始高程数据 =============================
fig1, ax1 = plt.subplots(figsize=(10, 8))
ax1.set_title('步骤1: 原始高程数据', fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('X坐标', fontsize=12)
ax1.set_ylabel('Y坐标', fontsize=12)

# 绘制高程点
for i in range(5):
    for j in range(5):
        # 绘制点
        ax1.plot(X[i, j], Y[i, j], 'ko', markersize=10, markeredgewidth=2)

        # 显示高程值
        ax1.text(X[i, j] + 0.12, Y[i, j] + 0.12, f'{Z[i, j]}',
                 fontsize=11, ha='left', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='lightyellow',
                           edgecolor='orange',
                           alpha=0.8))

# 绘制网格线
for i in range(5):
    ax1.plot(X[i, :], Y[i, :], 'gray', linestyle='--', linewidth=0.8, alpha=0.5)
for j in range(5):
    ax1.plot(X[:, j], Y[:, j], 'gray', linestyle='--', linewidth=0.8, alpha=0.5)

ax1.set_xlim(-0.5, 4.5)
ax1.set_ylim(-0.5, 4.5)
ax1.set_aspect('equal')
ax1.grid(True, alpha=0.3)
ax1.text(2, 4.8, '每个点的高程值已知', ha='center', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('step1_original_data.png', dpi=300, bbox_inches='tight')
print("已保存: step1_original_data.png")
plt.show()

# ============================= 步骤2：二值化处理 =============================
fig2, ax2 = plt.subplots(figsize=(10, 8))
ax2.set_title(f'步骤2: 二值化处理 (阈值={threshold})', fontsize=16, fontweight='bold', pad=20)

# 绘制二值化结果
for i in range(5):
    for j in range(5):
        # 根据阈值确定颜色
        if Z[i, j] >= threshold:
            color = '#4CAF50'  # 绿色
            status = '高'
        else:
            color = '#F44336'  # 红色
            status = '低'

        # 绘制彩色方块
        rect = Rectangle((X[i, j] - 0.4, Y[i, j] - 0.4), 0.8, 0.8,
                         facecolor=color, alpha=0.6,
                         edgecolor='black', linewidth=1.5)
        ax2.add_patch(rect)

        # 显示高程和状态
        ax2.text(X[i, j], Y[i, j], f'{Z[i, j]}\n({status})',
                 fontsize=10, ha='center', va='center', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='white',
                           edgecolor=color,
                           linewidth=2))

# 绘制网格线
for i in range(5):
    ax2.plot(X[i, :], Y[i, :], 'gray', linestyle='--', linewidth=0.8, alpha=0.5)
for j in range(5):
    ax2.plot(X[:, j], Y[:, j], 'gray', linestyle='--', linewidth=0.8, alpha=0.5)

ax2.set_xlim(-0.5, 4.5)
ax2.set_ylim(-0.5, 4.5)
ax2.set_aspect('equal')
ax2.set_xlabel('X坐标', fontsize=12)
ax2.set_ylabel('Y坐标', fontsize=12)

# 添加图例
from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor='#4CAF50', alpha=0.6, label='≥阈值 (高)'),
    Patch(facecolor='#F44336', alpha=0.6, label='<阈值 (低)')
]
ax2.legend(handles=legend_elements, loc='upper right', fontsize=11)

ax2.text(2, 4.8, f'将所有点标记为"高"(≥{threshold})或"低"(<{threshold})',
         ha='center', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('step2_binarization.png', dpi=300, bbox_inches='tight')
print("已保存: step2_binarization.png")
plt.show()

# ============================= 步骤3：划分网格单元 =============================
fig3, ax3 = plt.subplots(figsize=(10, 8))
ax3.set_title('步骤3: 划分网格单元', fontsize=16, fontweight='bold', pad=20)

# 绘制所有点
for i in range(5):
    for j in range(5):
        ax3.plot(X[i, j], Y[i, j], 'ko', markersize=6)

# 突出显示一个示例单元
i, j = 2, 2  # 选择中心单元
x_vals = [X[i, j], X[i, j + 1], X[i + 1, j + 1], X[i + 1, j]]
y_vals = [Y[i, j], Y[i, j + 1], Y[i + 1, j + 1], Y[i + 1, j]]

# 绘制高亮单元
poly = Polygon(list(zip(x_vals, y_vals)),
               facecolor='#2196F3', alpha=0.2,
               edgecolor='blue', linewidth=3)
ax3.add_patch(poly)

# 标记顶点顺序
vertex_labels = ['v00', 'v10', 'v11', 'v01']
vertex_offsets = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]

for k, (x, y) in enumerate(zip(x_vals, y_vals)):
    dx, dy = vertex_offsets[k]
    ax3.text(x + dx, y + dy, vertex_labels[k],
             fontsize=12, fontweight='bold', color='blue',
             bbox=dict(boxstyle='round,pad=0.3',
                       facecolor='lightblue',
                       edgecolor='blue',
                       alpha=0.8))

    # 显示高程值
    z_value = Z[i + k // 2, j + k % 2] if k < 2 else Z[i + 1, j + k - 2]
    ax3.text(x, y - 0.15, f'z={z_value}',
             fontsize=9, ha='center', va='top')

# 标记边
edge_labels = ['边0 (底边)', '边1 (右边)', '边2 (顶边)', '边3 (左边)']
edge_positions = [
    ((x_vals[0] + x_vals[1]) / 2, (y_vals[0] + y_vals[1]) / 2 - 0.2),
    ((x_vals[1] + x_vals[2]) / 2 + 0.2, (y_vals[1] + y_vals[2]) / 2),
    ((x_vals[2] + x_vals[3]) / 2, (y_vals[2] + y_vals[3]) / 2 + 0.2),
    ((x_vals[3] + x_vals[0]) / 2 - 0.2, (y_vals[3] + y_vals[0]) / 2)
]

for k, (x, y) in enumerate(edge_positions):
    ax3.text(x, y, edge_labels[k], fontsize=10,
             bbox=dict(boxstyle='round,pad=0.3',
                       facecolor='lightgreen',
                       edgecolor='green',
                       alpha=0.8))

# 绘制所有网格线
for i in range(5):
    ax3.plot(X[i, :], Y[i, :], 'gray', linestyle='--', linewidth=0.8, alpha=0.5)
for j in range(5):
    ax3.plot(X[:, j], Y[:, j], 'gray', linestyle='--', linewidth=0.8, alpha=0.5)

ax3.set_xlim(-0.5, 4.5)
ax3.set_ylim(-0.5, 4.5)
ax3.set_aspect('equal')
ax3.set_xlabel('X坐标', fontsize=12)
ax3.set_ylabel('Y坐标', fontsize=12)

ax3.text(2, 4.8, '将网格划分为正方形单元，每个单元有4个顶点',
         ha='center', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('step3_grid_cells.png', dpi=300, bbox_inches='tight')
print("已保存: step3_grid_cells.png")
plt.show()


# ============================= 步骤4：计算单元状态编码 =============================
def calculate_state(i, j, threshold):
    """计算单元状态码"""
    values = [
        Z[i, j], Z[i, j + 1], Z[i + 1, j + 1], Z[i + 1, j]
    ]

    state = 0
    if values[0] >= threshold: state |= 1
    if values[1] >= threshold: state |= 2
    if values[2] >= threshold: state |= 4
    if values[3] >= threshold: state |= 8

    return state, values


fig4, ax4 = plt.subplots(figsize=(10, 8))
ax4.set_title('步骤4: 计算单元状态编码', fontsize=16, fontweight='bold', pad=20)

# 计算并显示所有单元的状态
for i in range(4):
    for j in range(4):
        state, values = calculate_state(i, j, threshold)

        # 单元顶点
        x_vals = [X[i, j], X[i, j + 1], X[i + 1, j + 1], X[i + 1, j]]
        y_vals = [Y[i, j], Y[i, j + 1], Y[i + 1, j + 1], Y[i + 1, j]]

        # 绘制单元边框
        ax4.plot(x_vals + [x_vals[0]], y_vals + [y_vals[0]],
                 'k-', linewidth=1, alpha=0.5)

        # 单元中心
        center_x = np.mean(x_vals)
        center_y = np.mean(y_vals)

        # 显示状态码（二进制和十进制）
        binary_str = format(state, '04b')
        ax4.text(center_x, center_y, f'{binary_str}\n({state})',
                 fontsize=11, ha='center', va='center', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='yellow',
                           edgecolor='orange',
                           alpha=0.9))

        # 在顶点处显示状态位
        for k, value in enumerate(values):
            x = x_vals[k]
            y = y_vals[k]
            bit = 1 if value >= threshold else 0

            # 用不同颜色标记1和0
            color = '#4CAF50' if bit else '#F44336'
            ax4.text(x, y - 0.12, f'位{k}: {bit}',
                     fontsize=9, ha='center', va='top', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.2',
                               facecolor=color,
                               alpha=0.7))

# 绘制网格点
for i in range(5):
    for j in range(5):
        color = '#4CAF50' if Z[i, j] >= threshold else '#F44336'
        ax4.plot(X[i, j], Y[i, j], 'o',
                 markersize=8, color=color, markeredgecolor='black')

ax4.set_xlim(-0.5, 4.5)
ax4.set_ylim(-0.5, 4.5)
ax4.set_aspect('equal')
ax4.set_xlabel('X坐标', fontsize=12)
ax4.set_ylabel('Y坐标', fontsize=12)

# 添加说明框
info_text = "状态编码规则:\n"
info_text += "• 位0 (v00): 1 if z≥阈值, 0 otherwise\n"
info_text += "• 位1 (v10): 1 if z≥阈值, 0 otherwise\n"
info_text += "• 位2 (v11): 1 if z≥阈值, 0 otherwise\n"
info_text += "• 位3 (v01): 1 if z≥阈值, 0 otherwise\n"
info_text += f"共有2⁴=16种可能状态"

ax4.text(0.02, 0.98, info_text, transform=ax4.transAxes,
         fontsize=10, va='top',
         bbox=dict(boxstyle='round,pad=0.3',
                   facecolor='lightblue',
                   edgecolor='blue',
                   alpha=0.8))

ax4.text(2, 4.8, '为每个单元计算4位二进制状态码',
         ha='center', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('step4_state_coding.png', dpi=300, bbox_inches='tight')
print("已保存: step4_state_coding.png")
plt.show()

# ============================= 步骤5：查找表匹配 =============================
fig5, ax5 = plt.subplots(figsize=(12, 9))
gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1])

ax5_main = plt.subplot(gs[0])
ax5_table = plt.subplot(gs[1])

# 主图：显示一个示例单元
ax5_main.set_title('单元状态与查找表匹配', fontsize=14, fontweight='bold')
i, j = 2, 2
state, values = calculate_state(i, j, threshold)

# 绘制示例单元
x_vals = [X[i, j], X[i, j + 1], X[i + 1, j + 1], X[i + 1, j]]
y_vals = [Y[i, j], Y[i, j + 1], Y[i + 1, j + 1], Y[i + 1, j]]

# 填充单元颜色
facecolor = '#E3F2FD'  # 浅蓝色
poly = Polygon(list(zip(x_vals, y_vals)),
               facecolor=facecolor, alpha=0.8,
               edgecolor='blue', linewidth=3)
ax5_main.add_patch(poly)

# 显示顶点值
for k, (x, y, z) in enumerate(zip(x_vals, y_vals, values)):
    color = '#4CAF50' if z >= threshold else '#F44336'
    ax5_main.plot(x, y, 'o', markersize=12, color=color, markeredgecolor='black')
    ax5_main.text(x, y - 0.15, f'{z}', fontsize=10, ha='center', va='top',
                  bbox=dict(boxstyle='round,pad=0.2', facecolor='white'))

# 显示状态码
binary_str = format(state, '04b')
ax5_main.text(np.mean(x_vals), np.mean(y_vals) + 0.3,
              f'状态码: {binary_str} ({state})',
              fontsize=12, ha='center', va='center', fontweight='bold',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow'))

# 查找等高线连接方式
if state in lookup_table:
    edges = lookup_table[state]
    if edges:
        edge_desc = "\n".join([f"边{edge[0]}-边{edge[1]}" for edge in edges])
    else:
        edge_desc = "无等高线"
else:
    edge_desc = "未知状态"

ax5_main.text(np.mean(x_vals), np.mean(y_vals) - 0.3,
              f'查找结果:\n{edge_desc}',
              fontsize=11, ha='center', va='center',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))

ax5_main.set_xlim(-0.5, 4.5)
ax5_main.set_ylim(-0.5, 4.5)
ax5_main.set_aspect('equal')
ax5_main.set_xlabel('X坐标', fontsize=12)
ax5_main.set_ylabel('Y坐标', fontsize=12)

# 右图：显示查找表
ax5_table.set_title('Marching Squares 查找表', fontsize=14, fontweight='bold')
ax5_table.axis('off')

# 显示查找表（16种情况）
table_text = "状态码 | 二进制 | 等高线连接\n"
table_text += "-" * 40 + "\n"

for state_code in range(16):
    binary = format(state_code, '04b')
    if state_code in lookup_table:
        edges = lookup_table[state_code]
        if edges:
            connections = ", ".join([f"{e[0]}-{e[1]}" for e in edges])
        else:
            connections = "无"
    else:
        connections = "?"

    # 高亮显示当前状态
    if state_code == state:
        table_text += f"▶ {state_code:2d}   {binary}    {connections}\n"
    else:
        table_text += f"  {state_code:2d}   {binary}    {connections}\n"

ax5_table.text(0.1, 0.95, table_text, fontfamily='monospace', fontsize=10,
               va='top', transform=ax5_table.transAxes,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='#F5F5F5'))

# 添加歧义情况说明
ambiguity_note = "注意：状态5(0101)和10(1010)\n是歧义情况，需要特殊处理"
ax5_table.text(0.5, 0.05, ambiguity_note, fontsize=10, ha='center',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFEBEE'))

plt.suptitle('步骤5: 查找表匹配', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('step5_lookup_table.png', dpi=300, bbox_inches='tight')
print("已保存: step5_lookup_table.png")
plt.show()

# ============================= 步骤6：线性插值计算 =============================
fig6, ax6 = plt.subplots(figsize=(10, 8))
ax6.set_title('步骤6: 线性插值计算交点', fontsize=16, fontweight='bold', pad=20)

# 选择一个与等高线相交的单元
i, j = 2, 1
state, values = calculate_state(i, j, threshold)

# 单元顶点
vertices = [
    (X[i, j], Y[i, j]),
    (X[i, j + 1], Y[i, j + 1]),
    (X[i + 1, j + 1], Y[i + 1, j + 1]),
    (X[i + 1, j], Y[i + 1, j])
]

# 绘制单元
x_vals = [v[0] for v in vertices] + [vertices[0][0]]
y_vals = [v[1] for v in vertices] + [vertices[0][1]]

ax6.plot(x_vals, y_vals, 'b-', linewidth=2.5)
ax6.fill(x_vals[:-1], y_vals[:-1], '#E3F2FD', alpha=0.5)

# 绘制顶点和高程值
vertex_names = ['v00', 'v10', 'v11', 'v01']
for k, (v, z, name) in enumerate(zip(vertices, values, vertex_names)):
    color = '#4CAF50' if z >= threshold else '#F44336'
    ax6.plot(v[0], v[1], 'o', markersize=14, color=color, markeredgecolor='black')

    # 显示高程值
    ax6.text(v[0], v[1] + 0.2, f'z={z}', fontsize=11,
             ha='center', va='bottom', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white'))

    # 显示顶点名称
    ax6.text(v[0], v[1] - 0.15, name, fontsize=11,
             ha='center', va='top', fontweight='bold')

# 查找需要插值的边
if state in lookup_table:
    edges = lookup_table[state]

    for edge_idx, (edge1, edge2) in enumerate(edges):
        # 边的端点索引
        edge_pairs = {0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (3, 0)}

        # 第一条边
        v1_idx, v2_idx = edge_pairs[edge1]
        p1 = vertices[v1_idx]
        p2 = vertices[v2_idx]
        z1 = values[v1_idx]
        z2 = values[v2_idx]

        # 绘制边（红色高亮）
        ax6.plot([p1[0], p2[0]], [p1[1], p2[1]],
                 'r-', linewidth=4, alpha=0.7, zorder=2)

        # 线性插值计算交点
        if abs(z2 - z1) > 1e-10:
            t = (threshold - z1) / (z2 - z1)
            t = max(0, min(1, t))
            x_int = p1[0] + t * (p2[0] - p1[0])
            y_int = p1[1] + t * (p2[1] - p1[1])

            # 绘制交点
            ax6.plot(x_int, y_int, 'yo', markersize=16,
                     markeredgecolor='black', zorder=3)

            # 显示插值计算
            formula = f"t = ({threshold} - {z1}) / ({z2} - {z1}) = {t:.2f}"
            ax6.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.3,
                     formula, fontsize=10, ha='center',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow'))

            # 显示交点坐标
            ax6.text(x_int, y_int - 0.25,
                     f"({x_int:.2f}, {y_int:.2f})", fontsize=10,
                     ha='center', va='top',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))

ax6.set_xlim(-0.5, 4.5)
ax6.set_ylim(-0.5, 4.5)
ax6.set_aspect('equal')
ax6.set_xlabel('X坐标', fontsize=12)
ax6.set_ylabel('Y坐标', fontsize=12)

# 添加插值原理说明
interp_text = "线性插值公式:\n"
interp_text += "P = P₁ + t × (P₂ - P₁)\n"
interp_text += f"其中 t = (阈值 - z₁) / (z₂ - z₁)\n"
interp_text += "红色边为等高线穿过的边\n"
interp_text += "黄色点为插值计算得到的交点"

ax6.text(0.02, 0.98, interp_text, transform=ax6.transAxes,
         fontsize=10, va='top',
         bbox=dict(boxstyle='round,pad=0.3',
                   facecolor='lightblue',
                   edgecolor='blue',
                   alpha=0.8))

ax6.text(2, 4.8, '在等高线穿过的边上计算精确的交点坐标',
         ha='center', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('step6_interpolation.png', dpi=300, bbox_inches='tight')
print("已保存: step6_interpolation.png")
plt.show()

# ============================= 步骤7：生成等高线段 =============================
fig7, ax7 = plt.subplots(figsize=(10, 8))
ax7.set_title('步骤7: 生成等高线段', fontsize=16, fontweight='bold', pad=20)

# 计算所有单元的等高线段
all_segments = []

for i in range(4):
    for j in range(4):
        state, values = calculate_state(i, j, threshold)

        if state in lookup_table:
            edges = lookup_table[state]

            if edges:
                # 单元顶点
                vertices = [
                    (X[i, j], Y[i, j]),
                    (X[i, j + 1], Y[i, j + 1]),
                    (X[i + 1, j + 1], Y[i + 1, j + 1]),
                    (X[i + 1, j], Y[i + 1, j])
                ]

                # 边索引映射
                edge_pairs = {0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (3, 0)}

                # 对每条需要插值的边计算交点
                for edge1, edge2 in edges:
                    # 第一条边
                    v1_idx, v2_idx = edge_pairs[edge1]
                    p1 = vertices[v1_idx]
                    p2 = vertices[v2_idx]
                    z1 = values[v1_idx]
                    z2 = values[v2_idx]

                    # 线性插值
                    if abs(z2 - z1) > 1e-10:
                        t = (threshold - z1) / (z2 - z1)
                        point1 = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
                    else:
                        point1 = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)

                    # 第二条边
                    v1_idx, v2_idx = edge_pairs[edge2]
                    p1 = vertices[v1_idx]
                    p2 = vertices[v2_idx]
                    z1 = values[v1_idx]
                    z2 = values[v2_idx]

                    if abs(z2 - z1) > 1e-10:
                        t = (threshold - z1) / (z2 - z1)
                        point2 = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
                    else:
                        point2 = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)

                    all_segments.append((point1, point2))

# 绘制原始网格（淡色）
for i in range(5):
    ax7.plot(X[i, :], Y[i, :], 'gray', linestyle='--', linewidth=0.8, alpha=0.3)
for j in range(5):
    ax7.plot(X[:, j], Y[:, j], 'gray', linestyle='--', linewidth=0.8, alpha=0.3)

# 绘制所有等高线段
colors = plt.cm.Set1(np.linspace(0, 1, len(all_segments)))
for idx, (p1, p2) in enumerate(all_segments):
    # 绘制线段
    ax7.plot([p1[0], p2[0]], [p1[1], p2[1]],
             color=colors[idx], linewidth=3, alpha=0.8, zorder=3)

    # 标记端点
    ax7.plot(p1[0], p1[1], 'o', markersize=10,
             color=colors[idx], markeredgecolor='black', zorder=4)
    ax7.plot(p2[0], p2[1], 'o', markersize=10,
             color=colors[idx], markeredgecolor='black', zorder=4)

    # 标记线段编号
    mid_x = (p1[0] + p2[0]) / 2
    mid_y = (p1[1] + p2[1]) / 2
    ax7.text(mid_x, mid_y + 0.1, f'L{idx + 1}', fontsize=9,
             ha='center', va='bottom', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white'))

# 绘制原始高程点
for i in range(5):
    for j in range(5):
        color = '#4CAF50' if Z[i, j] >= threshold else '#F44336'
        ax7.plot(X[i, j], Y[i, j], 'o', markersize=8,
                 color=color, markeredgecolor='black', alpha=0.5, zorder=2)

ax7.set_xlim(-0.5, 4.5)
ax7.set_ylim(-0.5, 4.5)
ax7.set_aspect('equal')
ax7.set_xlabel('X坐标', fontsize=12)
ax7.set_ylabel('Y坐标', fontsize=12)

# 添加统计信息
segments_count = len(all_segments)
ax7.text(0.02, 0.98, f'生成的等高线段: {segments_count}条',
         transform=ax7.transAxes, fontsize=11, va='top',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))

ax7.text(2, 4.8, '在每个单元内生成等高线段，连接插值得到的交点',
         ha='center', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('step7_contour_segments.png', dpi=300, bbox_inches='tight')
print("已保存: step7_contour_segments.png")
plt.show()

# ============================= 步骤8：完整等高线 =============================
fig8, ax8 = plt.subplots(figsize=(10, 8))
ax8.set_title(f'步骤8: 完整等高线 (高程={threshold})', fontsize=16, fontweight='bold', pad=20)


# 方法1：使用Marching Squares算法计算等高线
def marching_squares_contour(Z, threshold):
    """简化的Marching Squares实现"""
    from skimage import measure

    contours = measure.find_contours(Z, threshold)
    return contours


# 生成等高线
contours = marching_squares_contour(Z, threshold)

# 绘制原始网格背景
for i in range(5):
    ax8.plot(X[i, :], Y[i, :], 'gray', linestyle=':', linewidth=0.8, alpha=0.3)
for j in range(5):
    ax8.plot(X[:, j], Y[:, j], 'gray', linestyle=':', linewidth=0.8, alpha=0.3)

# 绘制原始高程点
for i in range(5):
    for j in range(5):
        color = '#4CAF50' if Z[i, j] >= threshold else '#F44336'
        ax8.plot(X[i, j], Y[i, j], 'o', markersize=8,
                 color=color, markeredgecolor='black', alpha=0.5)

# 绘制等高线
if contours:
    for idx, contour in enumerate(contours):
        y_coords, x_coords = contour[:, 0], contour[:, 1]

        # 将像素坐标转换为实际坐标
        x_coords = np.interp(x_coords, [0, 4], [0, 4])
        y_coords = np.interp(y_coords, [0, 4], [4, 0])  # 注意y轴方向

        # 绘制等高线
        ax8.plot(x_coords, y_coords, 'b-', linewidth=4, alpha=0.8, zorder=3)

        # 添加等高线标签
        if len(x_coords) > 10:
            # 找到合适的位置添加标签
            mid_idx = len(x_coords) // 2
            label_x = x_coords[mid_idx]
            label_y = y_coords[mid_idx]

            # 计算标签方向
            dx = x_coords[mid_idx + 1] - x_coords[mid_idx - 1]
            dy = y_coords[mid_idx + 1] - y_coords[mid_idx - 1]
            angle = np.degrees(np.arctan2(dy, dx))

            ax8.text(label_x, label_y, f'{threshold}',
                     fontsize=12, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.3',
                               facecolor='white',
                               edgecolor='blue',
                               alpha=0.9),
                     rotation=angle, ha='center', va='center')
else:
    # 如果没有找到等高线，显示提示
    ax8.text(2, 2, f'在阈值={threshold}处\n未找到等高线',
             fontsize=14, ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow'))

ax8.set_xlim(-0.5, 4.5)
ax8.set_ylim(-0.5, 4.5)
ax8.set_aspect('equal')
ax8.set_xlabel('X坐标', fontsize=12)
ax8.set_ylabel('Y坐标', fontsize=12)

# 添加算法总结
summary_text = "Marching Squares算法总结:\n"
summary_text += "1. 二值化高程数据\n"
summary_text += "2. 划分网格单元\n"
summary_text += "3. 计算状态编码\n"
summary_text += "4. 查找表匹配\n"
summary_text += "5. 线性插值计算交点\n"
summary_text += "6. 连接交点形成等高线"

ax8.text(0.02, 0.98, summary_text, transform=ax8.transAxes,
         fontsize=10, va='top',
         bbox=dict(boxstyle='round,pad=0.3',
                   facecolor='lightblue',
                   edgecolor='blue',
                   alpha=0.8))

ax8.text(2, 4.8, f'最终生成的高程为{threshold}的等高线',
         ha='center', fontsize=12,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('step8_final_contour.png', dpi=300, bbox_inches='tight')
print("已保存: step8_final_contour.png")
plt.show()

# ============================= 版本2：单页综合展示 =============================
print("\n正在生成综合展示图...")
fig_all, axes_all = plt.subplots(2, 4, figsize=(20, 10))
axes_all = axes_all.flatten()

# 步骤1：原始数据
ax = axes_all[0]
ax.set_title('1. 原始高程数据', fontsize=14, fontweight='bold')
for i in range(5):
    for j in range(5):
        ax.plot(X[i, j], Y[i, j], 'ko', markersize=8)
        ax.text(X[i, j] + 0.1, Y[i, j] + 0.1, f'{Z[i, j]}',
                fontsize=9, ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.7))
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

# 步骤2：二值化
ax = axes_all[1]
ax.set_title(f'2. 二值化(阈值={threshold})', fontsize=14, fontweight='bold')
for i in range(5):
    for j in range(5):
        color = '#4CAF50' if Z[i, j] >= threshold else '#F44336'
        rect = Rectangle((X[i, j] - 0.4, Y[i, j] - 0.4), 0.8, 0.8,
                         facecolor=color, alpha=0.5, edgecolor='black')
        ax.add_patch(rect)
        ax.text(X[i, j], Y[i, j], f'{Z[i, j]}',
                fontsize=9, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white'))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

# 步骤3：网格单元
ax = axes_all[2]
ax.set_title('3. 网格单元', fontsize=14, fontweight='bold')
for i in range(5):
    for j in range(5):
        ax.plot(X[i, j], Y[i, j], 'ko', markersize=6)
i, j = 2, 2
x_vals = [X[i, j], X[i, j + 1], X[i + 1, j + 1], X[i + 1, j]]
y_vals = [Y[i, j], Y[i, j + 1], Y[i + 1, j + 1], Y[i + 1, j]]
ax.plot(x_vals + [x_vals[0]], y_vals + [y_vals[0]], 'b-', linewidth=2)
ax.fill(x_vals, y_vals, 'blue', alpha=0.1)
vertex_labels = ['v00', 'v10', 'v11', 'v01']
for k, (x, y) in enumerate(zip(x_vals, y_vals)):
    ax.text(x, y - 0.15, vertex_labels[k], fontsize=9,
            ha='center', va='top', fontweight='bold')
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

# 步骤4：状态编码
ax = axes_all[3]
ax.set_title('4. 状态编码', fontsize=14, fontweight='bold')
for i in range(4):
    for j in range(4):
        state, _ = calculate_state(i, j, threshold)
        center_x = (X[i, j] + X[i, j + 1]) / 2
        center_y = (Y[i, j] + Y[i + 1, j]) / 2
        binary = format(state, '04b')
        ax.text(center_x, center_y, f'{binary}\n({state})',
                fontsize=9, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow'))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

# 步骤5：查找表匹配
ax = axes_all[4]
ax.set_title('5. 查找表匹配', fontsize=14, fontweight='bold')
i, j = 2, 2
state, values = calculate_state(i, j, threshold)
x_vals = [X[i, j], X[i, j + 1], X[i + 1, j + 1], X[i + 1, j]]
y_vals = [Y[i, j], Y[i, j + 1], Y[i + 1, j + 1], Y[i + 1, j]]
ax.plot(x_vals + [x_vals[0]], y_vals + [y_vals[0]], 'b-', linewidth=2)
for k, (x, y, z) in enumerate(zip(x_vals, y_vals, values)):
    color = '#4CAF50' if z >= threshold else '#F44336'
    ax.plot(x, y, 'o', markersize=10, color=color, markeredgecolor='black')
binary = format(state, '04b')
ax.text(np.mean(x_vals), np.mean(y_vals), f'状态{binary}\n查表→连线',
        fontsize=10, ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

# 步骤6：插值计算
ax = axes_all[5]
ax.set_title('6. 线性插值', fontsize=14, fontweight='bold')
i, j = 2, 1
state, values = calculate_state(i, j, threshold)
vertices = [(X[i, j], Y[i, j]), (X[i, j + 1], Y[i, j + 1]),
            (X[i + 1, j + 1], Y[i + 1, j + 1]), (X[i + 1, j], Y[i + 1, j])]
x_vals = [v[0] for v in vertices] + [vertices[0][0]]
y_vals = [v[1] for v in vertices] + [vertices[0][1]]
ax.plot(x_vals, y_vals, 'b-', linewidth=2)
# 简化的交点示意
mid1 = ((vertices[0][0] + vertices[1][0]) / 2, (vertices[0][1] + vertices[1][1]) / 2)
mid2 = ((vertices[1][0] + vertices[2][0]) / 2, (vertices[1][1] + vertices[2][1]) / 2)
ax.plot([mid1[0], mid2[0]], [mid1[1], mid2[1]], 'r-', linewidth=3)
ax.plot(mid1[0], mid1[1], 'yo', markersize=12, markeredgecolor='black')
ax.plot(mid2[0], mid2[1], 'yo', markersize=12, markeredgecolor='black')
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

# 步骤7：等高线段
ax = axes_all[6]
ax.set_title('7. 等高线段', fontsize=14, fontweight='bold')
# 绘制一些示意线段
segments = [
    ((1.5, 1.5), (2.5, 1.5)),
    ((2.5, 1.5), (2.5, 2.5)),
    ((2.5, 2.5), (1.5, 2.5)),
    ((1.5, 2.5), (1.5, 1.5))
]
for p1, p2 in segments:
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', linewidth=3)
    ax.plot(p1[0], p1[1], 'ro', markersize=8)
    ax.plot(p2[0], p2[1], 'ro', markersize=8)
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

# 步骤8：完整等高线
ax = axes_all[7]
ax.set_title(f'8. 完整等高线({threshold})', fontsize=14, fontweight='bold')
# 绘制示意等高线
circle = plt.Circle((2, 2), 1.2, color='blue', fill=False, linewidth=3)
ax.add_patch(circle)
ax.text(2, 2, f'{threshold}', fontsize=12, fontweight='bold',
        ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white'))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 4.5)
ax.set_aspect('equal')

plt.suptitle('Marching Squares算法八步流程', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('marching_squares_all_steps.png', dpi=300, bbox_inches='tight')
print("已保存: marching_squares_all_steps.png")
plt.show()

print("\n所有图片已生成完毕！")
print("=" * 60)
print("生成的图片文件:")
print("1. step1_original_data.png      - 原始高程数据")
print("2. step2_binarization.png       - 二值化处理")
print("3. step3_grid_cells.png         - 划分网格单元")
print("4. step4_state_coding.png       - 计算状态编码")
print("5. step5_lookup_table.png       - 查找表匹配")
print("6. step6_interpolation.png      - 线性插值计算")
print("7. step7_contour_segments.png   - 生成等高线段")
print("8. step8_final_contour.png      - 完整等高线")
print("9. marching_squares_all_steps.png - 八步综合图")
print("=" * 60)