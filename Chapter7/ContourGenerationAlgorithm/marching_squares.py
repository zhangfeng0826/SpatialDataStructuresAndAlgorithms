"""
Marching Squares 等值线生成（完整可运行版）
对应教材 7.x 节：规则格网上的等值线追踪

说明：
1. 本文件是本章 Marching Squares 的权威实现：16 种状态查找表、鞍点（状态 5/10）判定、
   线性插值取交点、线段串接成连续等值线，并自带 demo_marching_squares 演示入口。
2. 仓库中并不存在 Chapter7/contour/marching_squares.py，不要去找同名文件；contour 目录下
   与它相关的是 SimpleMarchingSquaresDemo.py（5×5 手工数据、按 8 个步骤讲原理，最终等高线
   直接调用 skimage.measure），属于教学演示版，算法本身仍以本文件为准。
3. 同目录 optimized_marching_squares.py 是本文件状态计算部分的向量化改写片段，只定义
   OptimizedMarchingSquares 类、没有运行入口，需先看懂本文件再看它。
"""

import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import matplotlib.font_manager as fm

# 选择一个支持中文的字体
plt.rcParams['font.family'] = 'Microsoft YaHei'  # 或其他中文字体

# 边索引
EDGE_INDICES = [
    (0, 1),  # 底边 (v00-v10)
    (1, 2),  # 右边 (v10-v11)
    (2, 3),  # 顶边 (v11-v01)
    (3, 0)   # 左边 (v01-v00)
]

# 查找表：每种状态对应的边交叉情况
# lines[state] = [(edge1, edge2), ...] 表示等值线穿过的边
LOOKUP_TABLE = {
    0: [],   # 0000: 无交叉
    1: [(0, 3)],  # 0001
    2: [(0, 1)],  # 0010
    3: [(1, 3)],  # 0011
    4: [(1, 2)],  # 0100
    5: [(0, 3), (1, 2)],  # 0101 (歧义情况1)
    6: [(0, 2)],  # 0110
    7: [(2, 3)],  # 0111
    8: [(2, 3)],  # 1000
    9: [(0, 2)],  # 1001
    10: [(0, 3), (1, 2)],  # 1010 (歧义情况2)
    11: [(1, 2)],  # 1011
    12: [(1, 3)],  # 1100
    13: [(0, 1)],  # 1101
    14: [(0, 3)],  # 1110
    15: []   # 1111: 无交叉
}

# 歧义情况处理
AMBIGUITY_CASES = {
    5: 'saddle1',   # 0101
    10: 'saddle2'   # 1010
}



class GridCell:
    """定义网格单元"""
    def __init__(self, x, y, values):
        """
        x, y: 单元左下角坐标
        values: [v00, v01, v10, v11] 四个顶点的高程值
               v01 --- v11
                |       |
                |       |
               v00 --- v10
        """
        self.x = x
        self.y = y
        self.values = values  # 四个顶点值
        self.state = 0        # 二进制状态码

def calculate_cell_state(cell, threshold):
    """
    计算网格单元的状态码（4位二进制）

    顶点顺序：
    3 (v01) ---- 2 (v11)
    |             |
    |             |
    0 (v00) ---- 1 (v10)
    """
    state = 0

    # 按照正确的顶点顺序设置位
    if cell.values[0] >= threshold:  # v00
        state |= 1 << 0
    if cell.values[1] >= threshold:  # v10
        state |= 1 << 1
    if cell.values[2] >= threshold:  # v11
        state |= 1 << 2
    if cell.values[3] >= threshold:  # v01
        state |= 1 << 3

    return state


def interpolate_point(v1, v2, p1, p2, threshold):
    """
    线性插值计算等值线与边的交点

    参数:
    v1, v2: 边两端点的高程值
    p1, p2: 边两端点的坐标 (x, y)
    threshold: 等值线阈值
    """
    # 如果值相等，返回中点
    if abs(v2 - v1) < 1e-10:
        return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)

    # 线性插值参数 t
    t = (threshold - v1) / (v2 - v1)
    t = max(0, min(1, t))  # 限制在[0,1]范围内

    # 计算交点坐标
    x = p1[0] + t * (p2[0] - p1[0])
    y = p1[1] + t * (p2[1] - p1[1])

    return (x, y)


def get_edge_vertices(cell, edge_index):
    """获取边的顶点坐标"""
    # 顶点坐标按照标准顺序定义
    vertices = [
        (cell.x, cell.y),         # v00 (0) 左下
        (cell.x + 1, cell.y),     # v10 (1) 右下
        (cell.x + 1, cell.y + 1), # v11 (2) 右上
        (cell.x, cell.y + 1)      # v01 (3) 左上
    ]

    edge = EDGE_INDICES[edge_index]
    # 正确返回边的两个顶点坐标
    v1_idx, v2_idx = edge
    return vertices[v1_idx], vertices[v2_idx]


def resolve_ambiguity(cell, threshold, state):
    """
    处理歧义情况（鞍点情况）

    在状态5(0101)和10(1010)时，有两种可能的连接方式
    需要额外的信息来确定正确的连接
    """
    if state == 5:  # 0101
        # 计算单元中心值（使用四个顶点的平均值）
        center_value = sum(cell.values) / 4

        # 方法1：比较中心值与阈值
        if center_value >= threshold:
            # 连接成交叉的线
            return [(0, 1), (2, 3)]
        else:
            # 连接成两个分开的线
            return [(0, 3), (1, 2)]

    elif state == 10:  # 1010
        center_value = sum(cell.values) / 4

        if center_value >= threshold:
            return [(0, 3), (1, 2)]
        else:
            return [(0, 1), (2, 3)]

    return LOOKUP_TABLE[state]



class MarchingSquares:
    """完整的Marching Squares实现"""

    def __init__(self, data):
        """
        参数:
        data: 2D numpy数组，DEM高程数据
        """
        self.data = data
        self.height, self.width = data.shape

        # 预处理数据
        self.min_val = np.min(data)
        self.max_val = np.max(data)

    def process_cell(self, i, j, threshold):
        """处理单个网格单元"""
        try:
            # 获取四个顶点值
            values = [
                self.data[i, j],  # v00 (左下)
                self.data[i, j + 1],  # v10 (右下)
                self.data[i + 1, j + 1],  # v11 (右上)
                self.data[i + 1, j]  # v01 (左上)
            ]

            # 创建网格单元
            cell = GridCell(j, i, values)

            # 计算状态码
            state = calculate_cell_state(cell, threshold)

            # 处理歧义情况
            if state in AMBIGUITY_CASES:
                edges = resolve_ambiguity(cell, threshold, state)
            else:
                edges = LOOKUP_TABLE.get(state, [])

            # 计算交点
            points = []
            for edge_pair in edges:
                if len(edge_pair) == 2:
                    edge1, edge2 = edge_pair

                    # 获取第一条边的顶点坐标和值
                    p1_1, p1_2 = get_edge_vertices(cell, edge1)
                    v1_1 = cell.values[EDGE_INDICES[edge1][0]]
                    v1_2 = cell.values[EDGE_INDICES[edge1][1]]

                    # 获取第二条边的顶点坐标和值
                    p2_1, p2_2 = get_edge_vertices(cell, edge2)
                    v2_1 = cell.values[EDGE_INDICES[edge2][0]]
                    v2_2 = cell.values[EDGE_INDICES[edge2][1]]

                    # 计算交点
                    point1 = interpolate_point(v1_1, v1_2, p1_1, p1_2, threshold)
                    point2 = interpolate_point(v2_1, v2_2, p2_1, p2_2, threshold)

                    points.append((point1, point2))

            return points if points else []
        except Exception:
            return []  # 确保始终返回列表

    def find_contours(self, threshold=None, n_contours=10):
        """查找等值线"""
        if threshold is None:
            # 自动生成等值线层级
            thresholds = np.linspace(self.min_val, self.max_val, n_contours)
        elif isinstance(threshold, (int, float)):
            thresholds = [threshold]
        else:
            thresholds = threshold

        all_contours = {}

        for level in thresholds:
            segments = []

            # 遍历所有网格单元（除了最右边和最上边）
            for i in range(self.height - 1):
                for j in range(self.width - 1):
                    cell_segments = self.process_cell(i, j, level)

                    # 增加安全检查
                    if cell_segments is not None and hasattr(cell_segments, '__iter__'):
                        segments.extend(cell_segments)

            # 连接线段形成连续轮廓
            connected = self._connect_segments(segments)
            all_contours[level] = connected

        return all_contours

    def _connect_segments(self, segments):
        """将线段连接成连续轮廓"""
        if not segments:
            return []

        contours = []
        used = [False] * len(segments)

        for i, segment in enumerate(segments):
            if not used[i]:
                used[i] = True
                contour = []

                # 开始新轮廓
                p1, p2 = segment
                contour.append(p1)
                contour.append(p2)

                # 向前连接
                current = p2
                found = True
                while found:
                    found = False
                    for j, (s1, s2) in enumerate(segments):
                        if not used[j]:
                            # 检查是否连接
                            if self._points_equal(current, s1):
                                contour.append(s2)
                                current = s2
                                used[j] = True
                                found = True
                                break
                            elif self._points_equal(current, s2):
                                contour.append(s1)
                                current = s1
                                used[j] = True
                                found = True
                                break

                # 向后连接
                current = p1
                found = True
                while found:
                    found = False
                    for j, (s1, s2) in enumerate(segments):
                        if not used[j]:
                            if self._points_equal(current, s1):
                                contour.insert(0, s2)
                                current = s2
                                used[j] = True
                                found = True
                                break
                            elif self._points_equal(current, s2):
                                contour.insert(0, s1)
                                current = s1
                                used[j] = True
                                found = True
                                break

                if len(contour) > 1:
                    contours.append(contour)

        return contours

    def _points_equal(self, p1, p2, tolerance=1e-5):
        """比较两点是否相等（考虑浮点误差）"""
        return abs(p1[0] - p2[0]) < tolerance and abs(p1[1] - p2[1]) < tolerance

    def visualize(self, threshold, ax=None):
        """可视化等值线"""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))

        # 显示DEM数据
        im = ax.imshow(self.data, cmap='terrain', origin='lower', alpha=0.7)
        plt.colorbar(im, ax=ax, label='高程')

        # 获取并绘制等值线
        contours = self.find_contours(threshold)

        for level, contour_list in contours.items():
            for contour in contour_list:
                if len(contour) > 1:
                    x = [p[0] for p in contour]
                    y = [p[1] for p in contour]
                    ax.plot(x, y, 'b-', linewidth=1.5, alpha=0.8)

        # 绘制网格
        ax.set_xticks(np.arange(self.width))
        ax.set_yticks(np.arange(self.height))
        ax.grid(True, color='gray', linestyle='-', linewidth=0.5, alpha=0.3)

        ax.set_title(f'Marching Squares等值线 (阈值={threshold})')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')

        return ax


def demo_marching_squares():
    """演示Marching Squares算法"""
    # 生成测试数据
    x = np.linspace(-2, 2, 50)
    y = np.linspace(-2, 2, 50)
    X, Y = np.meshgrid(x, y)

    # 创建复杂地形
    Z = (np.exp(-X ** 2 - Y ** 2) +
         0.5 * np.exp(-(X - 1) ** 2 - (Y - 1) ** 2) -
         0.3 * np.exp(-(X + 1) ** 2 - (Y + 0.5) ** 2))

    # 创建Marching Squares处理器
    ms = MarchingSquares(Z)

    # 设置阈值
    threshold = 0.3

    # 查找等值线
    contours_result = ms.find_contours(threshold)

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. 原始数据
    ax1 = axes[0, 0]
    im1 = ax1.imshow(Z, cmap='terrain', origin='lower')
    ax1.set_title('原始DEM数据')
    plt.colorbar(im1, ax=ax1)

    # 2. 二值化
    ax2 = axes[0, 1]
    binary = Z >= threshold
    ax2.imshow(binary, cmap='gray', origin='lower')
    ax2.set_title(f'二值化 (阈值={threshold})')

    # 3. Marching Squares网格
    ax3 = axes[1, 0]
    im3 = ax3.imshow(Z, cmap='terrain', origin='lower', alpha=0.7)
    plt.colorbar(im3, ax=ax3, label='高程')

    # 绘制等值线
    for level, contour_list in contours_result.items():
        for contour in contour_list:
            if len(contour) > 1:
                x_coords = [p[0] for p in contour]
                y_coords = [p[1] for p in contour]
                ax3.plot(x_coords, y_coords, 'b-', linewidth=1.5, alpha=0.8)

    # 绘制网格
    ax3.set_xticks(np.arange(ms.width))
    ax3.set_yticks(np.arange(ms.height))
    ax3.grid(True, color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    ax3.set_title(f'Marching Squares等值线 (阈值={threshold})')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')

    # 4. 多等值线
    ax4 = axes[1, 1]
    im4 = ax4.imshow(Z, cmap='terrain', origin='lower', alpha=0.7)

    # 绘制多条等值线
    thresholds = np.linspace(Z.min(), Z.max(), 8)
    for t in thresholds[1:-1]:  # 排除最小和最大值
        contours_t = ms.find_contours([t])  # 传递列表
        for level, contour_list in contours_t.items():
            for contour in contour_list:
                if len(contour) > 1:
                    x_coords = [p[0] for p in contour]
                    y_coords = [p[1] for p in contour]
                    ax4.plot(x_coords, y_coords, 'k-', linewidth=0.5, alpha=0.6)

    ax4.set_title('多等值线')
    plt.colorbar(im4, ax=ax4)

    plt.tight_layout()
    plt.show()

    # 输出统计信息
    print(f"数据范围: {Z.min():.3f} - {Z.max():.3f}")
    print(f"阈值: {threshold}")
    total_segments = sum(len(contour_list) for contour_list in contours_result.values())
    print(f"生成的等值线段数量: {total_segments}")


if __name__ == "__main__":
    demo_marching_squares()