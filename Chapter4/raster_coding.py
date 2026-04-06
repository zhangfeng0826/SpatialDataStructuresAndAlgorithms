import math

import numpy as np  # 导入numpy库，用于处理数组和矩阵运算
"""
栅格数据编码和解码算法，包括四叉树编码、游程编码、弗里曼编码、块式编码
栅格数据结构的查询算法、面积（像元数量）算法
@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

class QuadTreeNode:
    """
    四叉树节点类，参数分别为维度（宽度或高度）、四个子节点、本节点的值
    @author zhangfeng
    @date 2025-03-24
    @brief
    """
    def __init__(self, dimension, nw, ne, sw, se, value=None):
        self.dimension = dimension  # 节点所代表区域的维度（宽度或高度）
        self.nw = nw  # 西北子节点
        self.ne = ne  # 东北子节点
        self.sw = sw  # 西南子节点
        self.se = se  # 东南子节点
        self.value = value  # 节点的值，如果该节点是叶节点则有值，否则为None

def quad_tree_coding(data):
    """
    四叉树编码，由大到小编码法
    :param data: data是2的n次方矩阵
    :return: 编码后的顶级node节点
    """
    dimension = len(data)  # 获取数据的维度（假设是正方形矩阵）
    # 如果不是 2 的 n 次方会出错，dimension & (dimension - 1)使用位运算，效率更高
    if not (dimension > 0 and (dimension & (dimension - 1)) == 0):
        raise ValueError("矩阵维度必须是 2 的 n 次方")
    unique_values = np.unique(data)  # 获取数据中的唯一值
    if len(unique_values) == 1:  # 如果所有值都相同
        return QuadTreeNode(dimension, None, None, None, None, unique_values[0])  # 返回一个叶节点
    else:  # 如果值不完全相同
        half_dimension = dimension // 2  # 计算一半维度
        nw = quad_tree_coding(data[0:half_dimension, 0:half_dimension])  # 递归编码西北象限
        ne = quad_tree_coding(data[0:half_dimension, half_dimension:])  # 递归编码东北象限
        sw = quad_tree_coding(data[half_dimension:, 0:half_dimension])  # 递归编码西南象限
        se = quad_tree_coding(data[half_dimension:, half_dimension:])  # 递归编码东南象限
        return QuadTreeNode(dimension, nw, ne, sw, se)  # 返回包含四个子节点的内部节点

def quad_tree_decoding(treenode):
    """
    四叉树解码，返回原始二维数组
    :param treenode:
    :return:
    """
    image_data = np.zeros((treenode.dimension, treenode.dimension), dtype=np.uint8)  # 创建一个与节点维度相同的零矩阵
    node_value = treenode.value  # 获取节点值
    if node_value is not None:  # 如果是叶节点
        image_data[0:, 0:] = node_value  # 将整个区域填充为节点值
    else:  # 如果是内部节点
        half_dimension = image_data.shape[0] // 2  # 计算一半维度
        image_data[0:half_dimension, 0:half_dimension] = quad_tree_decoding(treenode.nw)  # 递归解码西北象限
        image_data[0:half_dimension, half_dimension:] = quad_tree_decoding(treenode.ne)  # 递归解码东北象限
        image_data[half_dimension:, 0:half_dimension] = quad_tree_decoding(treenode.sw)  # 递归解码西南象限
        image_data[half_dimension:, half_dimension:] = quad_tree_decoding(treenode.se)  # 递归解码东南象限
    return image_data  # 返回解码后的图像数据

def query_quad_tree(treenode, row, col):
    # 边界检查
    if row < 0 or row >= treenode.dimension:
        raise IndexError(f"行坐标 {row} 超出范围 [0, {treenode.dimension})")
    if col < 0 or col >= treenode.dimension:
        raise IndexError(f"列坐标 {col} 超出范围 [0, {treenode.dimension})")

    if treenode.value is not None:  # 如果是叶节点
        return treenode.value  # 直接返回节点值
    half_dimension = treenode.dimension // 2  # 计算一半维度
    quad_x = 0  # 初始化象限x坐标
    quad_y = 0  # 初始化象限y坐标
    if row >= half_dimension:  # 如果行坐标在下半部分
        quad_y = 1  # y象限设为1
        row = row - half_dimension  # 调整行坐标
    if col >= half_dimension:  # 如果列坐标在右半部分
        quad_x = 1  # x象限设为1
        col = col - half_dimension  # 调整列坐标
    quad_dimension = quad_x + quad_y * 2  # 计算象限索引
    nw = treenode.nw  # 获取西北子节点
    ne = treenode.ne  # 获取东北子节点
    sw = treenode.sw  # 获取西南子节点
    se = treenode.se  # 获取东南子节点
    return query_quad_tree([nw, ne, sw, se][quad_dimension], row, col)  # 递归查询对应象限

def area_quad_tree_code(treenode, area):
    if treenode is None:  # 如果节点为空
        return None  # 返回None
    if treenode.value is not None:  # 如果是叶节点
        area[treenode.value] = area.get(treenode.value,0)+treenode.dimension**2  # 累加该值的面积
    else:  # 如果是内部节点
        area_quad_tree_code(treenode.nw, area)  # 递归处理西北子节点
        area_quad_tree_code(treenode.ne, area)  # 递归处理东北子节点
        area_quad_tree_code(treenode.sw, area)  # 递归处理西南子节点
        area_quad_tree_code(treenode.se, area)  # 递归处理东南子节点
    return area

def run_length_coding(data):
    """
    游程编码算法
    :param data: 二维数组
    :return: result_list ,编码后的list，其每个元素是每行的编码row_list,
    在row_list里面，每个元素是一个二元组(像元值，个数)。
    """
    result_list = [] # 最终编码后的存储list
    for row in data:  # 遍历每一行
        row_list = []  # 存储当前行的编码结果
        current_cell = None  # 当前像元值
        cell_number = 0  # 当前像元计数
        for cell in row:  # 遍历行中的每个像元
            if cell != current_cell:  # 如果遇到不同的像元值
                if current_cell is not None:  # 如果之前有像元值
                    cell_tuple = (current_cell, cell_number)  # 创建元组
                    row_list.append(cell_tuple)  # 添加到行列表
                current_cell = cell  # 更新当前像元值
                cell_number = 1  # 重置计数
            else:  # 如果是相同像元值
                cell_number = cell_number + 1  # 增加计数
        cell_tuple = (current_cell, cell_number)  # 处理行末尾的像元
        row_list.append(cell_tuple)  # 添加到最后
        result_list.append(row_list)  # 将行编码结果添加到总列表
    return result_list  # 返回编码结果

def run_length_decoding(result_list):
    """
    游程编码解码算法，将编码后的数据解码为原始二维数组
    :param result_list:
    :return:
    """
    data = []  # 存储解码后的数据
    for row in result_list:  # 遍历每一行编码
        row_data = []  # 存储当前行解码结果
        for element in row:  # 遍历每个编码元素
            for i in range(element[1]):  # 根据计数重复添加像元值
                row_data.append(element[0])  # 添加像元值
        data.append(row_data)  # 将行解码结果添加到总列表
    return data  # 返回解码后的数据

def query_run_length_code(data_list, row, col):
    start_position = 0  # 初始化起始位置
    for element in data_list[row]:  # 遍历指定行的编码元素
        end_position = element[1]  # 获取当前元素的长度
        if start_position <= col < start_position + end_position:  # 如果列在当前元素范围内
            return element[0]  # 返回该元素的值
        start_position = start_position + end_position  # 更新起始位置

def area_run_length_code(data_list):
    area = {}  # 创建字典存储面积统计
    for row in data_list:  # 遍历每一行编码
        for element in row:  # 遍历每个编码元素
            area[element[0]] = area.get(element[0], 0) + element[1]  # 累加各值的面积
    return area  # 返回面积统计结果

def free_man_coding(data, row, col):
    """
    弗里曼编码算法，或链式编码算法
    :param data: 二值化和细化后的待编码的栅格数据
    :param row: 某条线段开始点的行号
    :param col: 线段开始点的列号
    :return: 编码后的list
    """
    directions = [[0, 1], [1, 1], [1, 0], [1, -1],[0, -1],[-1, -1],[-1, 0],[-1, 1]]  # 8个方向向量
    current_row = row  # 当前位置行号
    current_col = col  # 当前位置列号
    result_list = [row, col]  # 初始化结果列表，包含起始点坐标
    current_value = data[row, col]  # 获取起始点的值
    found = True  # 标志位，表示是否找到下一个点
    while found:  # 循环查找路径
        for i in range(8):  # 遍历8个方向
            next_row = current_row + directions[i][0] #下一个方向的行号
            next_col = current_col + directions[i][1] #下一个方向的列号
            if next_row < 0 or next_row >= len(data): # 判断是否超出数据行列号的范围
                continue  # 跳过无效方向
            if next_col < 0 or next_col >= len(data[0]):  # 判断是否超出列范围
                continue  # 跳过无效方向
            if data[next_row, next_col] == current_value: # 找到下一个具有相同值的像元
                result_list.append(i) #将其方向添加到结果list中
                data[current_row, current_col] = 0 #将当前像元值设置为0，避免重复搜索
                current_row = next_row #将当前像元移动到下一个像元
                current_col = next_col  # 更新当前位置
                break  # 找到后跳出循环
            if i == 7: # 找不到下一个像元
                found = False # 退出while循环
    return result_list  # 返回编码结果

def free_man_decoding(coded_list):
    data = np.zeros([8,10], dtype=np.uint8)  # 创建解码结果矩阵
    current_row = coded_list[0]  # 获取起始行号
    current_col = coded_list[1]  # 获取起始列号
    data[current_row, current_col] = 1  # 设置起始点
    decode_data = coded_list[2:]  # 获取方向编码
    directions = [[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]]  # 方向向量
    for i in range(len(decode_data)):  # 遍历每个方向编码
        current_row = current_row + directions[decode_data[i]][0]  # 计算新行号
        current_col = current_col + directions[decode_data[i]][1]  # 计算新列号
        data[current_row, current_col] = 1  # 设置对应位置为1
    return data  # 返回解码结果

def query_free_man_code(coded_list, row, col):
    current_row = coded_list[0]
    current_col = coded_list[1]
    directions = [[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]]  # 8个方向向量

    for i in range(2, len(coded_list)):  # 遍历编码列表
        current_row = current_row + directions[coded_list[i]][0]  # 计算当前行号
        current_col = current_col + directions[coded_list[i]][1]  # 计算当前列号
        if current_row == row and current_col == col:
            return 1
    return 0

def query_length_free_man_code(coded_list):
    """
    计算弗里曼编码后线的长度算法
    """
    slop_direction = [1,3,5,7]
    length = 0
    for i in range(2, len(coded_list)):  # 遍历编码列表
        direction = coded_list[i]  # 计算当前方向
        if direction in slop_direction:
            length = length + math.sqrt(2)
        else:
            length = length +1
    return length


def block_coding(data):
    rows, cols = data.shape  # 获取数据的行数和列数
    result_list = []  # 存储编码结果
    visited = np.zeros([rows, cols], dtype=np.bool)  # 创建访问标记矩阵
    for i in range(rows):  # 遍历每一行
        for j in range(cols):  # 遍历每一列
            if visited[i, j] == 1:  # 如果已经访问过
                continue  # 跳过
            cell_value = data[i, j]  # 获取当前像元值
            radius = 0  # 初始化块半径
            while (i+radius < rows and j+radius < cols and
                   np.all(data[i:i + radius + 1, j:j + radius + 1] == cell_value)):  # 找到最大的同值块
                radius += 1  # 增加半径
            result_list.append([i, j, cell_value, radius])  # 添加块信息到结果列表
            visited[i:i + radius, j:j + radius] = True  # 标记该块已访问
    return result_list  # 返回编码结果

def block_decoding(data, rows, cols):
    result_data = np.zeros([rows, cols], dtype=np.uint8)  # 创建解码结果矩阵
    for element in data:  # 遍历每个块编码
        result_data[element[0]: element[0] + element[3], element[1]: element[1] + element[3]] = element[2]  # 填充对应区域
    return result_data  # 返回解码结果

def query_block_coding(coded_list, row, col):
    """
    查询指定位置的像元值
    返回第一个包含该位置的块的值
    """
    for element in coded_list:
        c_row, c_col, r, value = element[0],element[1],element[2],element[3]
        if c_row <= row < c_row + r and c_col <= col < c_col + r:
            return value
    return None

def area_block_coding(data_list):
    area = {}  # 创建字典存储面积统计
    for element in data_list:  # 遍历每个块编码
        area[element[2]] = area.get(element[2], 0) + element[3]**2  # 累加各值的面积
    return area  # 返回面积统计结果

def area_quad_tree_code2(treenode, area):              #定义字典
    if treenode.value is not None:  # 如果节点有值，即节点为叶子节点，可以统计
        area[treenode.value] = area.get(treenode.value,0) + treenode.dimension ** 2  # 累加面积
    else:  # 否则不是叶节点，需要继续划分四个象限进行统计
        area_quad_tree_code(treenode.nw, area)  # 递归处理子节点
        area_quad_tree_code(treenode.ne, area)
        area_quad_tree_code(treenode.sw, area)
        area_quad_tree_code(treenode.se, area)
    return area  # 返回面积统计结果

# 游程编码和解码测试
# -------------------start-------------------
# data = [[1,1,1,1,2,2,2,3,3],
#         [2,2,2,3,2,2,2,4,4],
#         [2,2,2,2,2,2,2,3,3],
#         [2,2,2,2,2,2,2,2,4]]
# 编码
# result = run_length_coding(data)
# area = area_run_length_code(result)
# print(area)
# 解码
# result_data = run_length_decoding(result)
# print(result_data)
# --------------------end-----------------------

# 四叉树编码和解码测试
# -----------------------start---------------------------
# data = [[1,1,2,2],
#         [1,1,2,2],
#         [1,2,3,3],
#         [3,4,3,3]]
# data = np.array(data)
# # 编码
# result_treenode = quad_tree_coding(data)
# area = {}
# area_quad_tree_code(result_treenode, area)
# print(area)
# # 解码
# # image = quad_tree_decoding(result_treenode)
# # print(image)
# cell_value = query_quad_tree(result_treenode, 2,3)
# print(cell_value)
# -----------------------end-----------------------------

# 弗里曼编码算法测试
# -----------------------start---------------------------
# data = [[0,0,0,0,0,0,0,0,0,0],
#         [0,0,0,0,1,0,0,0,0,0],
#         [0,0,0,1,0,0,0,0,0,0],
#         [0,0,0,1,0,0,0,0,0,0],
#         [0,0,1,0,0,0,0,0,0,0],
#         [0,0,1,0,0,0,0,0,0,0],
#         [0,0,0,1,1,1,1,1,1,0],
#         [0,0,0,0,0,0,0,0,0,0]]
# data = [[0,1,2,3,4,5,6,7,8,9],
#         [10,11,12,13,14,15,16,17,18,19],
#         [20,21,22,23,24,25,26,27,28,29],
#         [30,31,32,33,34,35,36,37,38,39],
#         [40,41,42,43,44,45,46,47,48,49],
#         [50,51,52,53,54,55,56,57,58,59],
#         [60,61,62,63,64,65,66,67,68,69],
#         [70,71,72,73,74,75,76,77,78,79],
#         [80,81,82,83,84,85,86,87,88,89],
#         [90,91,92,93,94,95,96,97,98,99]]
# data = np.array(data)
# print(data[::2, ::2])
# result_list = free_man_coding(data, 1, 4)
# decode_data = free_man_decoding(result_list)
# print(decode_data)
# -----------------------end-----------------------------

data = [[1,1,2,2],
        [1,1,2,2],
        [1,2,3,3],
        [3,4,3,3]]
data = np.array(data)
result = block_coding(data)
area = area_block_coding(result)
print(area)
# result_data = block_decoding(result, data.shape[0], data.shape[1])
# print(result_data)
# [[0, 0, np.int64(1), 2],
#  [0, 2, np.int64(2), 2],
#  [2, 0, np.int64(1), 1],
#  [2, 1, np.int64(2), 1],
#  [2, 2, np.int64(3), 2],
#  [3, 0, np.int64(3), 1],
#  [3, 1, np.int64(4), 1]]
