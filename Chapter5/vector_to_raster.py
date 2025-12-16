import numpy as np  # 导入numpy库用于数组操作
import matplotlib.pyplot as plt  # 导入matplotlib库用于可视化


class VectorToRaster:
    """
    矢量转栅格类，用于将矢量数据（点、线、面）转换为栅格数据
    实现行号从下往上递增的坐标系统（即栅格坐标系中行号越小表示位置越靠下）
    """

    def __init__(self, width, height, bbox):
        """
        初始化栅格
        作用：创建栅格画布，设置栅格的基本参数
        思路：根据给定的宽度、高度和边界框初始化栅格数组及相关参数
        参数：
        - width: 栅格宽度（列数）
        - height: 栅格高度（行数）
        - bbox: 边界框 [xmin, ymin, xmax, ymax]，定义世界坐标的范围
        """
        self.width = width  # 设置栅格宽度（列数）
        self.height = height  # 设置栅格高度（行数）
        self.bbox = bbox  # 存储边界框坐标[xmin, ymin, xmax, ymax]
        self.xmin, self.ymin, self.xmax, self.ymax = bbox  # 解包边界框坐标
        self.cell_width = (self.xmax - self.xmin) / width  # 计算每个栅格单元的宽度
        self.cell_height = (self.ymax - self.ymin) / height  # 计算每个栅格单元的高度
        self.raster = np.zeros((height, width), dtype=np.int32)  # 初始化栅格数组为零矩阵

    def world_to_raster(self, x, y):
        """
        世界坐标转栅格坐标
        作用：将世界坐标系中的点转换为栅格坐标系中的行列坐标
        思路：根据边界框和栅格尺寸，通过比例计算将世界坐标映射到栅格坐标
        参数：
        - x: 世界坐标系中的x坐标值
        - y: 世界坐标系中的y坐标值
        返回：
        - col: 栅格坐标系中的列号
        - row: 栅格坐标系中的行号（行号从下往上递增）
        """
        col = int((x - self.xmin) / self.cell_width)  # 计算列索引
        row = int((y - self.ymin) / self.cell_height)  # 计算行索引（行号从下往上递增）
        return col, row

    def raster_to_world(self, col, row):
        """
        栅格坐标转世界坐标
        作用：将栅格坐标系中的行列坐标转换为世界坐标系中的点坐标
        思路：根据边界框和栅格尺寸，通过反向计算将栅格坐标映射到世界坐标
        参数：
        - col: 栅格坐标系中的列号
        - row: 栅格坐标系中的行号（行号从下往上递增）
        返回：
        - x: 世界坐标系中的x坐标值
        - y: 世界坐标系中的y坐标值
        """
        x = self.xmin + col * self.cell_width + self.cell_width / 2  # 计算x坐标（单元格中心）
        y = self.ymin + row * self.cell_height + self.cell_height / 2  # 计算y坐标（单元格中心，行号从下往上递增）
        return x, y

    def point_to_raster(self, points, values=1):
        """
        点要素栅格化
        作用：将点要素转换为栅格数据，在对应位置设置指定值
        思路：遍历所有点，将其世界坐标转换为栅格坐标，然后在栅格数组对应位置赋值
        参数：
        - points: 点坐标列表，每个点为(x, y)元组
        - values: 点对应的数据值，可以是单个值或与点数量相同的列表
        """
        if isinstance(values, (int, float)):  # 如果values是单个数值
            values = [values] * len(points)  # 扩展为与点数相同的列表

        for point, value in zip(points, values):  # 遍历点和对应值
            x, y = point  # 获取点的坐标
            if self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax:  # 检查点是否在边界内
                col, row = self.world_to_raster(x, y)  # 转换为栅格坐标
                if 0 <= col < self.width and 0 <= row < self.height:  # 检查栅格坐标是否有效
                    self.raster[row, col] = value  # 在栅格中设置点的值

    def line_to_raster_bresenham(self, line, value=1):
        """
        线要素栅格化 - Bresenham算法
        作用：将线要素转换为栅格数据，使用Bresenham算法绘制线条
        思路：对线段中的每一对相邻点应用Bresenham画线算法进行栅格化
        参数：
        - line: 线段坐标列表，每个点为(x, y)元组
        - value: 线条的数据值
        """
        if len(line) < 2:  # 如果线段点数少于2个
            return

        # 对每条线段应用Bresenham算法
        for i in range(len(line) - 1):  # 遍历相邻点对
            start = line[i]  # 起始点
            end = line[i + 1]  # 结束点
            self._bresenham_line(start, end, value)  # 调用Bresenham算法绘制线段

    def _bresenham_line(self, start, end, value):
        """
        Bresenham画线算法实现
        作用：使用Bresenham算法在栅格中绘制一条线段
        思路：通过逐步决策选择最接近理想直线的像素点进行绘制
        参数：
        - start: 起始点坐标(x, y)
        - end: 结束点坐标(x, y)
        - value: 线条的数据值
        """
        x0, y0 = start  # 获取起始点坐标
        x1, y1 = end  # 获取结束点坐标

        # 转换到栅格坐标
        col0, row0 = self.world_to_raster(x0, y0)  # 起始点转为栅格坐标
        col1, row1 = self.world_to_raster(x1, y1)  # 结束点转为栅格坐标

        dx = abs(col1 - col0)  # 计算x方向差值的绝对值
        dy = abs(row1 - row0)  # 计算y方向差值的绝对值

        # 确定步进方向
        # 第一象限：sx = 1, sy = 1（因为行号从下往上递增）
        # 第二象限：sx = -1, sy = 1
        # 第三象限：sx = -1, sy = -1
        # 第四象限：sx = 1, sy = -1
        sx = 1 if col0 < col1 else -1  # 确定x方向步进（1或-1）
        sy = 1 if row0 < row1 else -1  # 确定y方向步进（1或-1）

        # 当2 * err > -dy时，优先在x方向步进
        # 当2 * err < dx时，优先在y方向步进
        # 通过比较误差值来选择最接近理想直线的像素点
        err = dx - dy  # 初始化误差项

        col, row = col0, row0  # 初始化当前位置

        while True:
            if 0 <= col < self.width and 0 <= row < self.height:  # 检查坐标是否在栅格范围内
                self.raster[row, col] = value  # 设置当前像素值

            if col == col1 and row == row1:  # 判断是否到达终点
                break

            e2 = 2 * err  # 计算误差的两倍值
            if e2 > -dy:  # 判断是否需要在x方向移动
                err -= dy  # 更新误差
                col += sx  # 在x方向移动一步
            if e2 < dx:  # 判断是否需要在y方向移动
                err += dx  # 更新误差
                row += sy  # 在y方向移动一步

    def polygon_to_raster_scanline(self, polygon, value=1):
        """
        面要素栅格化 - 扫描线算法，将一个多边形进行栅格化，如果需要栅格化多个多边形，则需要调用多次，传入不同的多边形polygon和value参数
        作用：将面要素（多边形）转换为栅格数据，使用扫描线算法进行填充
        思路：通过逐行扫描多边形区域并计算与边界的交点来确定需要填充的像素
        参数：
        - polygon: 多边形顶点坐标列表，每个点为(x, y)元组
        - value: 多边形的填充数据值
        """

        # 1. 多边形预处理：检查顶点数量，确保至少有3个顶点才能构成多边形
        if len(polygon) < 3:
            return

        # 确保多边形是闭合的，如果首尾顶点不重合则添加首顶点至末尾
        if polygon[0] != polygon[-1]:
            polygon = polygon + [polygon[0]]

        # 2. 构建边表：遍历相邻顶点对构建边
        edges = []
        for i in range(len(polygon) - 1):
            x1, y1 = polygon[i]  # 获取第一个顶点的世界坐标
            x2, y2 = polygon[i + 1]  # 获取第二个顶点的世界坐标

            # 将世界坐标转换为栅格坐标
            col1, row1 = self.world_to_raster(x1, y1)
            col2, row2 = self.world_to_raster(x2, y2)

            # 忽略水平线，因为水平线不会影响扫描线填充
            if row1 == row2:
                continue

            # 统一边的方向：确保边的起点在终点下方（行号更小，因为我们定义行号从下往上递增）
            if row1 > row2:  # 如果起点行号大于终点行号，交换两点
                col1, col2 = col2, col1
                row1, row2 = row2, row1

            # 添加边信息到边表
            edges.append({
                'y_min': row1,  # 边的起始行（较小的行号，对应下方）
                'y_max': row2,  # 边的结束行（较大的行号，对应上方）
                'x': col1,  # 在起始行处的x坐标
                'dx': (col2 - col1) / (row2 - row1) if row2 != row1 else 0  # x方向的变化率（斜率）
            })

        # 如果没有有效边，直接返回
        if not edges:
            return

        # 按y_min（起始行）对边进行排序，便于从下往上依次处理
        edges.sort(key=lambda e: e['y_min'])

        # 3. 扫描线填充过程
        active_edges = []  # 存储当前扫描线相交的活跃边
        current_y = max(0, min(e['y_min'] for e in edges))  # 设置起始扫描行（最下方的行）
        max_y = min(self.height - 1, max(e['y_max'] for e in edges))  # 设置最大扫描行（最上方的行）

        # 从下往上逐行扫描处理（行号递增方向）
        while current_y <= max_y and current_y < self.height:
            # 添加新的活跃边：将在当前行开始的边加入活跃边列表
            for edge in edges:
                if edge['y_min'] == current_y:
                    active_edges.append(edge.copy())

            # 移除不再活跃的边：已经超出结束行的边从活跃边列表中移除
            active_edges = [ae for ae in active_edges if ae['y_max'] > current_y]

            # 如果当前行没有活跃边，直接进入下一行
            if not active_edges:
                current_y += 1
                continue

            # 计算当前扫描线与所有活跃边的交点
            intersections = []
            for ae in active_edges:
                # 根据边的参数计算与当前扫描线的交点x坐标
                x_intersect = ae['x'] + ae['dx'] * (current_y - ae['y_min'])
                intersections.append(x_intersect)

            # 对交点按x坐标进行排序
            intersections.sort()

            # 成对处理交点进行填充
            for i in range(0, len(intersections), 2):
                if i + 1 < len(intersections):  # 确保有配对的交点
                    # 计算填充区间的起始和结束列，并确保在栅格范围内
                    x_start = int(round(max(0, intersections[i])))
                    x_end = int(round(min(self.width - 1, intersections[i + 1])))

                    # 填充从起始到结束的所有列
                    for col in range(x_start, x_end + 1):
                        if 0 <= col < self.width and 0 <= current_y < self.height:
                            self.raster[current_y, col] = value

            # 更新活跃边的x坐标，为下一行的计算做准备
            for ae in active_edges:
                ae['x'] += ae['dx']

            # 移动到下一行（行号递增，实际位置向上移动）
            current_y += 1

    def polygon_to_raster_flood_fill(self, polygon, value=1):
        """
        面要素栅格化 - 洪水填充法
        作用：将面要素（多边形）转换为栅格数据，使用洪水填充算法进行填充
        思路：先使用扫描线算法绘制多边形边界，然后使用洪水填充算法填充内部区域
        参数：
        - polygon: 多边形顶点坐标列表，每个点为(x, y)元组
        - value: 多边形的填充数据值
        """
        # 先使用扫描线算法找到边界
        temp_raster = self.raster.copy()  # 复制当前栅格作为临时栅格
        self.polygon_to_raster_scanline(polygon, value)  # 使用扫描线算法绘制多边形边界

        # 寻找内部点作为种子（使用多边形重心）
        xs = [p[0] for p in polygon[:-1]]  # 提取多边形x坐标（除去重复的第一个点）
        ys = [p[1] for p in polygon[:-1]]  # 提取多边形y坐标（除去重复的第一个点）
        centroid_x = sum(xs) / len(xs)  # 计算重心x坐标
        centroid_y = sum(ys) / len(ys)  # 计算重心y坐标

        seed_col, seed_row = self.world_to_raster(centroid_x, centroid_y)  # 将重心转为栅格坐标

        # 执行洪水填充
        if 0 <= seed_col < self.width and 0 <= seed_row < self.height:  # 检查种子点是否有效
            self._flood_fill(seed_col, seed_row, value, temp_raster)  # 执行洪水填充

    def _flood_fill(self, col, row, value, original_raster):
        """
        洪水填充算法实现
        作用：使用洪水填充算法填充指定区域
        思路：从种子点开始，使用栈结构向四周扩展填充相同值的区域
        参数：
        - col: 种子点的列坐标
        - row: 种子点的行坐标
        - value: 填充的目标值
        - original_raster: 原始栅格数据，用于判断填充区域
        """
        stack = [(col, row)]  # 初始化栈，放入种子点
        target_value = original_raster[row, col]  # 获取目标值（种子点的原始值）

        if target_value == value:  # 如果目标值等于要填充的值
            return

        while stack:  # 当栈不为空时继续填充
            c, r = stack.pop()  # 取出栈顶元素

            if (0 <= c < self.width and 0 <= r < self.height and  # 检查坐标范围
                    self.raster[r, c] != value and original_raster[r, c] == target_value):  # 检查是否需要填充
                self.raster[r, c] = value  # 填充当前点

                # 八方向扩展
                directions = [
                    (1, 0), (-1, 0), (0, 1), (0, -1),  # 四个基本方向
                    (1, 1), (1, -1), (-1, 1), (-1, -1)  # 四个对角线方向
                ]
                #或向周围四个方向扩展
                # directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # 右、左、下、上
                for dc, dr in directions:
                    new_c, new_r = c + dc, r + dr
                    if (0 <= new_c < self.width and 0 <= new_r < self.height and
                            self.raster[new_r, new_c] != value and
                            original_raster[new_r, new_c] == target_value):
                        stack.append((new_c, new_r))

                # 1、0 <= new_c < self.width 检查新列坐标new_c是否在栅格宽度范围内，防止数组越界
                # 2、0 <= new_r < self.height检查新行坐标new_r是否在栅格高度范围内，防止数组越界
                # 3、self.raster[new_r, new_c] != value检查当前位置是否尚未被填充为目标值，避免重复处理已填充的像素
                # 4、original_raster[new_r, new_c] == target_value检查当前位置在原始栅格中是否与种子点具有相同的值，确保只在相同区域内填

    def visualize(self, title="Rasterization Result"):
        """
        可视化结果
        作用：将栅格化结果可视化显示
        思路：使用matplotlib库显示栅格图像，并添加坐标轴、颜色条等辅助信息
        参数：
        - title: 图形标题
        """
        plt.figure(figsize=(10, 8))  # 创建图形窗口，设置大小

        # 直接使用边界框设置坐标轴范围
        plt.xlim(self.xmin, self.xmax)  # 设置x轴范围
        plt.ylim(self.ymin, self.ymax)  # 设置y轴范围

        # 显示栅格图像，移除extent参数，让matplotlib自动处理坐标映射
        plt.imshow(self.raster, cmap='tab10', origin='lower',
                   extent=(self.xmin, self.xmax, self.ymin, self.ymax))
        plt.colorbar(label='Value')  # 添加颜色条
        plt.title(title)  # 设置标题
        plt.xlabel('X')  # 设置x轴标签
        plt.ylabel('Y')  # 设置y轴标签
        plt.grid(True, alpha=0.3)  # 添加网格
        plt.show()  # 显示图形


# 测试示例
if __name__ == "__main__":
    # 创建栅格画布
    bbox = [0, 0, 10, 10]  # [xmin, ymin, xmax, ymax] 定义边界框
    rasterizer = VectorToRaster(50, 50, bbox)  # 创建50x50的栅格化器

    print("测试点要素栅格化...")
    # 测试点
    points = [(2, 2), (5, 5), (8, 8)]  # 定义测试点
    rasterizer.point_to_raster(points, values=[1, 2, 3])  # 栅格化点要素

    print("测试线要素栅格化...")
    # 测试线
    line = [(1, 1), (3, 7), (7, 3), (9, 9)]  # 定义测试线
    rasterizer.line_to_raster_bresenham(line, value=4)  # 栅格化线要素

    print("测试面要素栅格化...")
    # 测试多边形
    polygon = [(2, 2), (2, 8), (8, 8), (8, 2), (2, 2)]  # 矩形定义
    rasterizer.polygon_to_raster_scanline(polygon, value=5)  # 栅格化面要素

    # 复杂多边形（带洞效果）
    triangle = [(4, 4), (6, 6), (4, 8), (4, 4)]  # 三角形定义
    rasterizer.polygon_to_raster_scanline(triangle, value=6)  # 栅格化复杂面要素

    # print("栅格数据统计:", np.count_nonzero(rasterizer.raster))
    # print("栅格数据形状:", rasterizer.raster.shape)
    # print("非零元素位置:", np.where(rasterizer.raster != 0))
    rasterizer.visualize("Vector to Raster Conversion")  # 可视化结果

    # 显示栅格数据
    print("栅格数据预览 (20x20):")
    print(rasterizer.raster[20:40, 20:40])  # 显示部分栅格数据
