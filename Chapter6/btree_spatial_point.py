"""
空间点数据的二叉树结构和相关算法
@author:
@date:

"""

class SpatialPointNode:
    """
    空间点数据的二叉树节点
    """

    def __init__(self, point, left_node=None, right_node=None):
        """
        初始化空间点节点

        Args:
            point: 包含(x, y)坐标的点对象
            left_node: 左子节点
            right_node: 右子节点
        """
        self.point = point  # 存储点坐标
        self.left_node = left_node
        self.right_node = right_node


def build_spatial_btree(points, depth=0):
    """
    构建空间二叉查找树

    实现思路：
    1. 根据深度确定分割维度(x或y轴)
    2. 按当前维度坐标排序点集
    3. 选择中位数点作为根节点
    4. 递归构建左右子树

    Args:
        points: 点坐标列表 [(x, y), ...]
        depth: 当前递归深度，用于确定分割维度

    Returns:
        SpatialPointNode: 构建好的空间二叉树根节点
    """
    # 如果点集为空，返回空节点
    if not points:
        return None

    # 根据深度确定分割维度(偶数深度按x坐标分割，奇数深度按y坐标分割)
    dimension = depth % 2

    # 按当前维度坐标排序点集
    points.sort(key=lambda p: p[dimension])

    # 选择中位数点作为根节点
    median_index = len(points) // 2
    median_point = points[median_index]

    # 递归构建左右子树
    left_points = points[:median_index]
    right_points = points[median_index + 1:]

    left_subtree = build_spatial_btree(left_points, depth + 1)
    right_subtree = build_spatial_btree(right_points, depth + 1)

    # 创建并返回根节点
    return SpatialPointNode(median_point, left_subtree, right_subtree)


def search_nearest_point(root, target_point, depth=0):
    """
    在空间二叉树中查找最近点

    Args:
        root: 空间二叉树根节点
        target_point: 目标点坐标
        depth: 当前搜索深度

    Returns:
        tuple: 最近点坐标和距离
    """
    if not root:
        return None, float('inf')

    # 计算当前节点距离
    current_distance = euclidean_distance(root.point, target_point)

    # 确定分割维度
    dimension = depth % 2

    # 确定搜索方向
    if target_point[dimension] < root.point[dimension]:
        best_point, best_distance = search_nearest_point(root.left_node, target_point, depth + 1)
        # 检查另一侧子树
        if abs(target_point[dimension] - root.point[dimension]) < best_distance:
            other_point, other_distance = search_nearest_point(root.right_node, target_point, depth + 1)
            if other_distance < best_distance:
                best_point, best_distance = other_point, other_distance
    else:
        best_point, best_distance = search_nearest_point(root.right_node, target_point, depth + 1)
        # 检查另一侧子树
        if abs(target_point[dimension] - root.point[dimension]) < best_distance:
            other_point, other_distance = search_nearest_point(root.left_node, target_point, depth + 1)
            if other_distance < best_distance:
                best_point, best_distance = other_point, other_distance

    # 比较当前节点和最佳节点
    if current_distance < best_distance:
        return root.point, current_distance
    else:
        return best_point, best_distance


def euclidean_distance(point1, point2):
    """
    计算两点间欧几里得距离

    Args:
        point1: 第一个点坐标
        point2: 第二个点坐标

    Returns:
        float: 两点间距离
    """
    return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5
