import numpy as np
import matplotlib.pyplot as plt


class RasterToVector:
    """
    栅格转矢量类，用于将栅格数据转换为矢量数据（点、线、面）
    实现行号从下往上递增的坐标系统（即栅格坐标系中行号越小表示位置越靠下）
    """

    def __init__(self, raster_data, bbox=None):
        """
        初始化
        作用：创建栅格转矢量转换器，设置基本参数
        思路：根据输入的栅格数据和边界框初始化相关参数
        参数：
        - raster_data: 二维numpy数组，表示待转换的栅格数据
        - bbox: [xmin, ymin, xmax, ymax]，可选，定义世界坐标的范围
        """
        self.raster = raster_data  # 存储输入的栅格数据
        self.height, self.width = raster_data.shape  # 获取栅格的高度和宽度
        # 如果未提供边界框，则使用默认值
        self.bbox = bbox if bbox else [0, 0, self.width, self.height]  # 存储边界框坐标[xmin, ymin, xmax, ymax]
        self.xmin, self.ymin, self.xmax, self.ymax = self.bbox  # 解包边界框坐标
        self.cell_width = (self.xmax - self.xmin) / self.width  # 计算每个栅格单元的宽度
        self.cell_height = (self.ymax - self.ymin) / self.height  # 计算每个栅格单元的高度

    def raster_to_world(self, col, row):
        """
        栅格坐标转世界坐标
        作用：将栅格坐标系中的行列坐标转换为世界坐标系中的点坐标
        思路：根据边界框和栅格尺寸，通过比例计算将栅格坐标映射到世界坐标
        参数：
        - col: 栅格坐标系中的列号
        - row: 栅格坐标系中的行号（行号从下往上递增）
        返回：
        - tuple: (x, y) 世界坐标系中的坐标值
        """
        x = self.xmin + col * self.cell_width + self.cell_width / 2  # 计算x坐标（单元格中心）
        y = self.ymin + row * self.cell_height + self.cell_height / 2  # 计算y坐标（单元格中心，行号从下往上递增）
        return (x, y)  # 返回世界坐标

    def binarize(self, threshold=0.5, target_value=1):
        """
        二值化栅格数据
        作用：将栅格数据转换为二值图像，便于后续的轮廓提取
        思路：将大于阈值的像元设置为目标值，其余设置为0
        参数：
        - threshold: 阈值，大于此值的像元被认为是目标区域
        - target_value: 目标值，用于标记目标区域
        返回：
        - 二值化的numpy数组
        """
        binary = np.zeros_like(self.raster, dtype=np.uint8)  # 创建与原栅格相同形状的零数组
        binary[self.raster > threshold] = target_value  # 将大于阈值的像元设置为目标值
        return binary  # 返回二值化结果

    def find_contours_square_tracing(self, binary_raster, value=1):
        """
        方形跟踪算法寻找轮廓
        作用：使用方形跟踪算法从二值化栅格中提取轮廓线
        思路：遍历栅格找到目标区域的边界点，使用方形跟踪算法追踪完整轮廓
        参数：
        - binary_raster: 二值化后的栅格数据
        - value: 目标区域的值
        返回：
        - 轮廓点列表，每个轮廓是一系列世界坐标点
        """
        contours = []  # 存储所有找到的轮廓
        visited = np.zeros_like(binary_raster, dtype=bool)  # 创建访问标记数组

        # 8邻域方向定义 (col, row)
        # 方向: 0-右, 1-右下, 2-下, 3-左下, 4-左, 5-左上, 6-上, 7-右上
        directions = [(1, 0), (1, 1), (0, 1), (-1, 1),
                      (-1, 0), (-1, -1), (0, -1), (1, -1)]  # 定义8个方向的偏移量

        # 遍历所有栅格像元
        for row in range(self.height):
            for col in range(self.width):
                # 如果当前像元是目标值且未被访问过
                if binary_raster[row, col] == value and not visited[row, col]:
                    # 使用方形跟踪算法追踪轮廓
                    contour = self._trace_contour_square(binary_raster, col, row, value, visited, directions)
                    # 如果轮廓有效（至少3个点），则添加到结果中
                    if len(contour) > 2:  # 有效轮廓至少需要3个点
                        contours.append(contour)

        return contours  # 返回所有找到的轮廓

    def _trace_contour_square(self, binary, start_col, start_row, value, visited, directions):
        """
        方形跟踪算法实现
        作用：实现具体的方形跟踪算法来追踪单个轮廓
        思路：从起始点开始，按照特定规则在边界上移动并记录路径
        参数：
        - binary: 二值化栅格数据
        - start_col: 起始点列坐标
        - start_row: 起始点行坐标
        - value: 目标区域的值
        - visited: 访问标记数组
        - directions: 8方向偏移量列表
        返回：
        - 单个轮廓的点列表
        """
        contour = []  # 存储当前轮廓的点
        current_col, current_row = start_col, start_row  # 初始化当前位置
        start_direction = 6  # 从上方开始搜索

        # 找到边界上的第一个点（最左上的点）
        while (current_row > 0 and
               binary[current_row - 1, current_col] == value and
               not visited[current_row - 1, current_col]):
            current_row -= 1

        start_point = (current_col, current_row)  # 记录起始点
        # 将当前点的世界坐标添加到轮廓中
        contour.append(self.raster_to_world(current_col, current_row))
        visited[current_row, current_col] = True  # 标记当前点已访问

        direction = start_direction  # 设置起始搜索方向
        first_iteration = True  # 标记是否为第一次迭代

        while True:
            # 尝试从当前方向开始，顺时针搜索下一个边界点
            found = False
            for i in range(8):
                test_dir = (direction + i) % 8  # 计算测试方向
                test_col = current_col + directions[test_dir][0]  # 计算测试点列坐标
                test_row = current_row + directions[test_dir][1]  # 计算测试点行坐标

                # 检查测试点是否在有效范围内且为目标值
                if (0 <= test_col < self.width and 0 <= test_row < self.height and
                        binary[test_row, test_col] == value):

                    # 检查是否是边界点（检查4邻域中是否有背景）
                    is_boundary = False
                    # 检查4个方向的邻居
                    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                        neighbor_col = test_col + dx  # 计算邻居列坐标
                        neighbor_row = test_row + dy  # 计算邻居行坐标
                        # 如果邻居不在有效范围内或者不是目标值，则当前点是边界点
                        if (not (0 <= neighbor_col < self.width and 0 <= neighbor_row < self.height) or
                                binary[neighbor_row, neighbor_col] != value):
                            is_boundary = True
                            break

                    # 如果是边界点且未被访问过
                    if is_boundary and not visited[test_row, test_col]:
                        current_col, current_row = test_col, test_row  # 更新当前位置
                        # 将当前点的世界坐标添加到轮廓中
                        contour.append(self.raster_to_world(current_col, current_row))
                        visited[current_row, current_col] = True  # 标记当前点已访问
                        direction = (test_dir + 5) % 8  # 逆时针转90度
                        found = True
                        break

            if not found:
                break

            # 检查是否回到起点
            if (current_col, current_row) == start_point and not first_iteration:
                break

            first_iteration = False

        # 闭合轮廓
        if len(contour) > 1 and contour[0] != contour[-1]:
            contour.append(contour[0])

        return contour  # 返回当前轮廓

    def find_contours_moore_neighborhood(self, binary_raster, value=1):
        """
        Moore邻域跟踪算法
        作用：使用Moore邻域跟踪算法从二值化栅格中提取轮廓线
        思路：遍历栅格找到目标区域的边界点，使用Moore邻域跟踪算法追踪完整轮廓
        参数：
        - binary_raster: 二值化后的栅格数据
        - value: 目标区域的值
        返回：
        - 轮廓点列表，每个轮廓是一系列世界坐标点
        """
        contours = []  # 存储所有找到的轮廓
        visited = np.zeros_like(binary_raster, dtype=bool)  # 创建访问标记数组

        # 8邻域方向
        directions = [(1, 0), (1, 1), (0, 1), (-1, 1),
                      (-1, 0), (-1, -1), (0, -1), (1, -1)]  # 定义8个方向的偏移量

        # 遍历所有栅格像元
        for row in range(self.height):
            for col in range(self.width):
                # 如果当前像元是目标值且未被访问过
                if binary_raster[row, col] == value and not visited[row, col]:
                    # 使用Moore邻域跟踪算法追踪轮廓
                    contour = self._trace_contour_moore(binary_raster, col, row, value, visited, directions)
                    # 如果轮廓有效（至少3个点），则添加到结果中
                    if len(contour) > 2:
                        contours.append(contour)

        return contours  # 返回所有找到的轮廓

    def _trace_contour_moore(self, binary, start_col, start_row, value, visited, directions):
        """
        Moore邻域跟踪算法实现
        作用：实现具体的Moore邻域跟踪算法来追踪单个轮廓
        思路：从起始点开始，按照Moore算法规则在边界上移动并记录路径
        参数：
        - binary: 二值化栅格数据
        - start_col: 起始点列坐标
        - start_row: 起始点行坐标
        - value: 目标区域的值
        - visited: 访问标记数组
        - directions: 8方向偏移量列表
        返回：
        - 单个轮廓的点列表
        """
        contour = []  # 存储当前轮廓的点

        # 找到轮廓的起始边界点
        current_col, current_row = start_col, start_row
        # 向上移动找到最上面的边界点
        while (current_row > 0 and binary[current_row - 1, current_col] == value):
            current_row -= 1

        start_point = (current_col, current_row)  # 记录起始点
        # 将当前点的世界坐标添加到轮廓中
        contour.append(self.raster_to_world(current_col, current_row))
        visited[current_row, current_col] = True  # 标记当前点已访问

        # 初始方向：向左搜索
        direction = 4  # 左方向

        while True:
            # 在当前点的8邻域中逆时针搜索下一个边界点
            found = False
            for i in range(8):
                test_dir = (direction - i) % 8  # 逆时针搜索
                test_col = current_col + directions[test_dir][0]  # 计算测试点列坐标
                test_row = current_row + directions[test_dir][1]  # 计算测试点行坐标

                # 检查测试点是否在有效范围内且为目标值
                if (0 <= test_col < self.width and 0 <= test_row < self.height and
                        binary[test_row, test_col] == value):

                    current_col, current_row = test_col, test_row  # 更新当前位置
                    # 如果当前点未被访问过
                    if not visited[current_row, current_col]:
                        # 将当前点的世界坐标添加到轮廓中
                        contour.append(self.raster_to_world(current_col, current_row))
                        visited[current_row, current_col] = True  # 标记当前点已访问

                    direction = (test_dir + 2) % 8  # 顺时针转90度
                    found = True
                    break

            if not found:
                break

            # 检查是否回到起点
            if (current_col, current_row) == start_point:
                break

        # 闭合轮廓
        if len(contour) > 1 and contour[0] != contour[-1]:
            contour.append(contour[0])

        return contour  # 返回当前轮廓

    def raster_to_points(self, value=1):
        """
        栅格转点要素 - 提取特定值的所有像元中心点
        作用：将具有特定值的栅格像元转换为点要素
        思路：查找所有具有指定值的像元，并将其转换为世界坐标点
        参数：
        - value: 要提取的像元值
        返回：
        - 点要素列表，每个点是世界坐标
        """
        points = []  # 存储找到的点
        # 查找所有具有指定值的像元位置
        rows, cols = np.where(self.raster == value)

        # 遍历所有找到的像元位置
        for row, col in zip(rows, cols):
            # 将栅格坐标转换为世界坐标
            world_coord = self.raster_to_world(col, row)
            points.append(world_coord)  # 添加到点列表中

        return points  # 返回所有点

    def simplify_contour_douglas_peucker(self, contour, epsilon=1.0):
        """
        Douglas-Peucker算法简化轮廓
        作用：使用Douglas-Peucker算法简化轮廓线，减少点的数量
        思路：递归地找到距离首尾连线最远的点，根据阈值决定是否保留
        参数：
        - contour: 待简化的轮廓点列表
        - epsilon: 简化阈值，距离小于该值的点会被移除
        返回：
        - 简化后的轮廓点列表
        """
        if len(contour) <= 2:  # 如果轮廓点数少于等于2，无需简化
            return contour

        # 找到离首尾连线最远的点
        dmax = 0
        index = 0
        start, end = contour[0], contour[-1]  # 获取首尾点

        # 遍历中间的点，找到距离最大的点
        for i in range(1, len(contour) - 1):
            d = self._point_to_line_distance(contour[i], start, end)  # 计算点到直线的距离
            if d > dmax:
                dmax = d
                index = i

        result = []
        # 如果最大距离大于阈值，则需要进一步简化
        if dmax > epsilon:
            # 递归简化
            rec_results1 = self.simplify_contour_douglas_peucker(contour[:index + 1], epsilon)
            rec_results2 = self.simplify_contour_douglas_peucker(contour[index:], epsilon)

            result = rec_results1[:-1] + rec_results2
        else:
            result = [start, end]

        return result  # 返回简化后的轮廓

    def _point_to_line_distance(self, point, line_start, line_end):
        """
        计算点到直线的距离
        作用：计算一个点到由两点确定的直线的距离
        思路：使用点到直线距离公式进行计算
        参数：
        - point: 待计算的点
        - line_start: 直线起点
        - line_end: 直线终点
        返回：
        - 点到直线的距离
        """
        x, y = point  # 获取点坐标
        x1, y1 = line_start  # 获取直线起点坐标
        x2, y2 = line_end  # 获取直线终点坐标

        # 直线方程: (y2-y1)x - (x2-x1)y + (x2y1 - x1y2) = 0
        numerator = abs((y2 - y1) * x - (x2 - x1) * y + (x2 * y1 - x1 * y2))  # 计算分子
        denominator = np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)  # 计算分母

        return numerator / denominator if denominator != 0 else 0  # 返回距离

    def visualize_results(self, original_raster, contours, points=None, title="Raster to Vector Conversion"):
        """
        可视化矢量化结果
        作用：将原始栅格和矢量化结果进行可视化展示
        思路：使用matplotlib创建两个子图，分别显示原始栅格和矢量化结果
        参数：
        - original_raster: 原始栅格数据
        - contours: 提取的轮廓线
        - points: 提取的点要素（可选）
        - title: 图形标题
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))  # 创建包含两个子图的图形

        # 原始栅格
        ax1.imshow(original_raster, cmap='viridis', extent=self.bbox, origin='lower')  # 显示原始栅格(origin='lower'表示行号从下往上递增)
        ax1.set_title('Original Raster')  # 设置子图标题
        ax1.set_xlabel('X')  # 设置x轴标签
        ax1.set_ylabel('Y')  # 设置y轴标签
        ax1.grid(True, alpha=0.3)  # 添加网格

        # 矢量化结果
        ax2.imshow(original_raster, cmap='viridis', extent=self.bbox, origin='lower', alpha=0.3)  # 显示原始栅格作为背景

        # 绘制轮廓
        colors = ['red', 'blue', 'green', 'orange', 'purple']  # 定义轮廓颜色
        for i, contour in enumerate(contours):
            color = colors[i % len(colors)]  # 选择颜色
            x_coords = [p[0] for p in contour]  # 提取x坐标
            y_coords = [p[1] for p in contour]  # 提取y坐标
            ax2.plot(x_coords, y_coords, color=color, linewidth=2, marker='o', markersize=3)  # 绘制轮廓

        # 绘制点要素
        if points:
            x_coords = [p[0] for p in points]  # 提取点的x坐标
            y_coords = [p[1] for p in points]  # 提取点的y坐标
            ax2.scatter(x_coords, y_coords, color='black', s=20, zorder=5)  # 绘制点要素

        ax2.set_title('Vectorized Results')  # 设置子图标题
        ax2.set_xlabel('X')  # 设置x轴标签
        ax2.set_ylabel('Y')  # 设置y轴标签
        ax2.grid(True, alpha=0.3)  # 添加网格

        plt.tight_layout()  # 调整布局
        plt.show()  # 显示图形
