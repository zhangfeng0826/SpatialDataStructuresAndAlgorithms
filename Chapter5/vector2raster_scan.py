import numpy as np
import matplotlib.pyplot as plt
# plt.rcParams['font.family'] = 'Arial Unicode MS'  # If available
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Lucida Grande']
plt.rcParams['axes.unicode_minus'] = False


class LineToRaster:
    def __init__(self, width, height, bbox):
        """
        初始化栅格
        width: 栅格宽度（列数）
        height: 栅格高度（行数）
        bbox: 边界框 [xmin, ymin, xmax, ymax]
        """
        self.width = width
        self.height = height
        self.bbox = bbox
        self.xmin, self.ymin, self.xmax, self.ymax = bbox
        self.cell_width = (self.xmax - self.xmin) / width
        self.cell_height = (self.ymax - self.ymin) / height
        self.raster = np.zeros((height, width), dtype=np.int32)

    def world_to_raster(self, x, y):
        """世界坐标转栅格坐标"""
        col = int((x - self.xmin) / self.cell_width)
        row = int((self.ymax - y) / self.cell_height)  # Y轴翻转
        return col, row

    def raster_to_world(self, col, row):
        """栅格坐标转世界坐标"""
        x = self.xmin + col * self.cell_width + self.cell_width / 2
        y = self.ymax - row * self.cell_height - self.cell_height / 2
        return x, y

    def line_to_raster_scanline(self, start_point, end_point, value=1):
        """
        基于扫描线的矢量线转栅格算法
        根据行数差和列数差的关系选择不同的扫描策略
        """
        x1, y1 = start_point
        x2, y2 = end_point

        # 1. 求端点栅格单元的行列号
        col1, row1 = self.world_to_raster(x1, y1)
        col2, row2 = self.world_to_raster(x2, y2)

        print(f"端点1: 世界坐标({x1:.2f}, {y1:.2f}) -> 栅格坐标({col1}, {row1})")
        print(f"端点2: 世界坐标({x2:.2f}, {y2:.2f}) -> 栅格坐标({col2}, {row2})")

        # 2. 计算行列数差
        delta_row = abs(row2 - row1)
        delta_col = abs(col2 - col1)

        print(f"行数差 ΔI = {delta_row}, 列数差 ΔJ = {delta_col}")

        # 3. 根据行列数差关系选择扫描策略
        if delta_row >= delta_col:
            print("使用行扫描策略 (ΔI ≥ ΔJ)")
            self._scan_by_row(col1, row1, col2, row2, x1, y1, x2, y2, value)
        else:
            print("使用列扫描策略 (ΔI < ΔJ)")
            self._scan_by_col(col1, row1, col2, row2, x1, y1, x2, y2, value)

    def _scan_by_row(self, col1, row1, col2, row2, x1, y1, x2, y2, value):
        """
        行扫描策略：当行数差大于等于列数差时
        以最小行号所在端点的行号为基础，逐行计算
        """
        # 确定扫描方向（从上到下或从下到上）
        if row1 <= row2:
            start_row, end_row = row1, row2
            start_col, start_x, start_y = col1, x1, y1
        else:
            start_row, end_row = row2, row1
            start_col, start_x, start_y = col2, x2, y2

        print(f"行扫描: 从行{start_row}到行{end_row}")

        # 计算直线斜率
        if x2 - x1 != 0:
            slope = (y2 - y1) / (x2 - x1)
        else:
            slope = float('inf')  # 垂直线

        # 逐行扫描
        for current_row in range(start_row, end_row + 1):
            # 计算当前行中心线的y坐标
            y_center = self.ymax - (current_row + 0.5) * self.cell_height

            # 根据直线方程计算对应的x坐标
            if slope == 0:  # 水平线
                x_intersect = start_x
            elif slope == float('inf'):  # 垂直线
                x_intersect = start_x
            else:
                # 使用直线方程: (y - y1) = slope * (x - x1)
                x_intersect = start_x + (y_center - start_y) / slope

            # 将x坐标转换为栅格列号
            current_col = int((x_intersect - self.xmin) / self.cell_width)

            # 确保列号在有效范围内
            current_col = max(0, min(self.width - 1, current_col))

            # 设置栅格值
            if 0 <= current_row < self.height:
                self.raster[current_row, current_col] = value
                print(f"  行{current_row}: y={y_center:.2f} -> x={x_intersect:.2f} -> 列{current_col}")

    def _scan_by_col(self, col1, row1, col2, row2, x1, y1, x2, y2, value):
        """
        列扫描策略：当列数差大于行数差时
        以最小列号所在端点的列号为基础，逐列计算
        """
        # 确定扫描方向（从左到右或从右到左）
        if col1 <= col2:
            start_col, end_col = col1, col2
            start_row, start_x, start_y = row1, x1, y1
        else:
            start_col, end_col = col2, col1
            start_row, start_x, start_y = row2, x2, y2

        print(f"列扫描: 从列{start_col}到列{end_col}")

        # 计算直线斜率
        if y2 - y1 != 0:
            slope_inv = (x2 - x1) / (y2 - y1)  # 斜率的倒数
        else:
            slope_inv = float('inf')  # 水平线

        # 逐列扫描
        for current_col in range(start_col, end_col + 1):
            # 计算当前列中心线的x坐标
            x_center = self.xmin + (current_col + 0.5) * self.cell_width

            # 根据直线方程计算对应的y坐标
            if slope_inv == 0:  # 垂直线
                y_intersect = start_y
            elif slope_inv == float('inf'):  # 水平线
                y_intersect = start_y
            else:
                # 使用直线方程: (x - x1) = slope_inv * (y - y1)
                y_intersect = start_y + (x_center - start_x) / slope_inv

            # 将y坐标转换为栅格行号
            current_row = int((self.ymax - y_intersect) / self.cell_height)

            # 确保行号在有效范围内
            current_row = max(0, min(self.height - 1, current_row))

            # 设置栅格值
            if 0 <= current_col < self.width:
                self.raster[current_row, current_col] = value
                print(f"  列{current_col}: x={x_center:.2f} -> y={y_intersect:.2f} -> 行{current_row}")

    def visualize(self, lines=None, title="Line to Raster Conversion"):
        """可视化结果"""
        plt.figure(figsize=(12, 10))
        epsilon = 1e-10
        safe_bbox = [
            self.bbox[0],
            self.bbox[1] if self.bbox[1] > self.bbox[0] else self.bbox[0] + epsilon,
            self.bbox[2],
            self.bbox[3] if self.bbox[3] > self.bbox[2] else self.bbox[2] + epsilon
        ]
        plt.imshow(self.raster, cmap='viridis', extent=safe_bbox, origin='upper', alpha=0.7)
        # 显示栅格

        # 绘制原始矢量线
        if lines:
            for i, (start, end) in enumerate(lines):
                x_coords = [start[0], end[0]]
                y_coords = [start[1], end[1]]
                plt.plot(x_coords, y_coords, 'ro-', linewidth=2, markersize=8, label=f'Line {i + 1}')

        plt.colorbar(label='Value')
        plt.title(title)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.grid(True, alpha=0.3)
        if lines:
            plt.legend()
        plt.show()

    def get_raster_data(self):
        """获取栅格数据"""
        return self.raster.copy()


# 测试函数
def test_algorithm():
    """测试不同的线段情况"""

    # 创建栅格画布
    bbox = [0, 0, 10, 10]
    rasterizer = LineToRaster(20, 20, bbox)

    test_lines = [
        # (起点, 终点, 描述)
        [(1, 1), (8, 8), "对角线 (ΔI = ΔJ)"],
        [(2, 2), (2, 8), "垂直线 (ΔI > ΔJ)"],
        [(1, 5), (8, 5), "水平线 (ΔI < ΔJ)"],
        [(1, 8), (8, 2), "陡峭对角线 (ΔI > ΔJ)"],
        [(2, 1), (7, 3), "平缓线 (ΔI < ΔJ)"]
    ]

    for i, (start, end, description) in enumerate(test_lines):
        print(f"\n{'=' * 50}")
        print(f"测试案例 {i + 1}: {description}")
        print(f"线段: ({start}) -> ({end})")
        print(f"{'=' * 50}")

        # 创建新的栅格器用于当前测试
        current_rasterizer = LineToRaster(20, 20, bbox)
        current_rasterizer.line_to_raster_scanline(start, end, value=i + 1)

        # 可视化当前结果
        current_rasterizer.visualize(lines=[(start, end)],
                                     title=f"Line to Raster: {description}")

        # 显示部分栅格数据
        print("栅格数据预览:")
        raster_data = current_rasterizer.get_raster_data()
        # 显示非零元素
        rows, cols = np.where(raster_data > 0)
        for r, c in zip(rows, cols):
            print(f"  栅格({r}, {c}) = {raster_data[r, c]}")

    # 综合测试：多条线在同一栅格
    print(f"\n{'=' * 50}")
    print("综合测试: 多条线段在同一栅格")
    print(f"{'=' * 50}")

    combined_rasterizer = LineToRaster(20, 20, bbox)
    all_lines = []

    for i, (start, end, description) in enumerate(test_lines):
        combined_rasterizer.line_to_raster_scanline(start, end, value=i + 1)
        all_lines.append((start, end))

    combined_rasterizer.visualize(lines=all_lines,
                                  title="Multiple Lines to Raster")


# 算法原理验证
def explain_algorithm():
    """详细解释算法原理"""
    print("""
算法原理说明：
1. 端点坐标转换：将世界坐标系的线段端点转换为栅格行列号
2. 差值计算：计算行数差 ΔI 和列数差 ΔJ
3. 扫描策略选择：
   - 当 ΔI ≥ ΔJ 时：线段更接近垂直，使用行扫描
     * 逐行计算扫描线与线段的交点
     * 根据直线方程 y = kx + b 计算对应的x坐标

   - 当 ΔI < ΔJ 时：线段更接近水平，使用列扫描  
     * 逐列计算扫描线与线段的交点
     * 根据直线方程 x = (y - b)/k 计算对应的y坐标

数学基础：
使用直线的两点式方程：(x - x1)/(x2 - x1) = (y - y1)/(y2 - y1)
可以推导出：
- 行扫描时：x = x1 + (y - y1) * (x2 - x1)/(y2 - y1)
- 列扫描时：y = y1 + (x - x1) * (y2 - y1)/(x2 - x1)
    """)


if __name__ == "__main__":
    print("矢量线转栅格算法实现")
    print("基于扫描线方法，根据行列数差选择扫描策略")

    # 显示算法原理
    explain_algorithm()

    # 运行测试
    test_algorithm()