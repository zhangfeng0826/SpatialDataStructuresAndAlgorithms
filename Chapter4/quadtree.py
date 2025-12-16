import numpy as np
"""
四叉树生成算法
"""
class QuadTreeNode:
    def __init__(self, x, y, width, height, value=None):
        self.x = x  # 左上角x坐标
        self.y = y  # 左上角y坐标
        self.width = width  # 宽度
        self.height = height  # 高度
        self.value = value  # 节点值
        self.children = []  # 四个子节点

    def is_leaf(self):
        return len(self.children) == 0

class QuadTree:
    def __init__(self, grid):
        self.grid = grid
        self.root = self.build_quadtree(0, 0, len(grid), len(grid[0]))

    def build_quadtree(self, x, y, width, height):
        # 获取当前区域的像素值
        region = self.grid[x:x+width, y:y+height]
        unique_values = np.unique(region)

        # 如果区域内所有像素值相同，则创建叶子节点
        if len(unique_values) == 1:
            return QuadTreeNode(x, y, width, height, unique_values[0])

        # 否则，递归划分四个象限
        node = QuadTreeNode(x, y, width, height)
        half_width = width // 2
        half_height = height // 2

        node.children.append(self.build_quadtree(x, y, half_width, half_height))  # 左上
        node.children.append(self.build_quadtree(x, y + half_height, half_width, half_height))  # 右上
        node.children.append(self.build_quadtree(x + half_width, y, half_width, half_height))  # 左下
        node.children.append(self.build_quadtree(x + half_width, y + half_height, half_width, half_height))  # 右下

        return node

    def print_tree(self, node, level=0):
        if node is None:
            return
        print("  " * level + f"Node: x={node.x}, y={node.y}, width={node.width}, height={node.height}, value={node.value}")
        for child in node.children:
            self.print_tree(child, level + 1)

# 示例栅格数据
grid = np.array([
    [1, 1, 2, 2],
    [1, 1, 2, 2],
    [3, 3, 4, 4],
    [3, 3, 4, 4]
])

# 创建四叉树
quadtree = QuadTree(grid)

# 打印四叉树结构
quadtree.print_tree(quadtree.root)