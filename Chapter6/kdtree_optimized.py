"""
K-D树的数据结构和基本算法
"""


from point import Point

class KDTree:
    """
    实现思路：封装K-D树的相关操作，避免使用全局变量

    功能：提供K-D树的构建、搜索、插入等操作
    """

    def __init__(self):
        """
        实现思路：初始化K-D树的根节点

        参数：无

        返回值：无
        """
        self.root = None

# 定义k-d树的节点类
class KDTreeNode:
    """
    实现思路：定义K-D树节点类，包含点数据和左右子节点指针

    功能：表示K-D树的一个节点，用于存储空间点数据
    """

    def __init__(self, point, left_node=None, right_node=None):
        """
        实现思路：初始化节点的点数据和左右子节点引用

        参数：
        - point: 节点存储的空间点数据
        - left_node: 左子节点引用
        - right_node: 右子节点引用

        返回值：无
        """
        self.point = point
        self.left_node = left_node
        self.right_node = right_node

    def __repr__(self):
        """
        实现思路：定义节点的字符串表示形式，方便打印调试

        参数：无

        返回值：节点点数据的字符串形式
        """
        return str(self.point)

# 搜索某节点
def search_node(node, point, depth):
    """
    实现思路：在K-D树中递归搜索指定点应该插入的位置，
              如果找到相同点则返回None，否则返回应该插入位置的父节点

    时间复杂度：平均情况 O(log n)，最坏情况 O(n)
    空间复杂度：O(log n) 递归调用栈空间

    功能：在K-D树中搜索指定点的插入位置

    参数：
    - node: 当前搜索的节点
    - point: 要查找的点
    - depth: 当前搜索深度，用于确定分割维度

    返回值：
    - KDTreeNode: 找到的父节点，如果点已存在则返回None
    """
    # 如果当前节点为空，返回None
    if node is None:
        return None
    # 如果当前节点点数据等于要查找的点，说明点已存在
    if point == node.point:
        return None
    next_node = None
    # 根据深度确定当前分割维度(0为x轴，1为y轴)
    x_or_y = depth % 2

    # 如果要查找的点在当前维度上小于当前节点点数据，则向左子树查找
    if point[x_or_y] < node.point[x_or_y]:
        next_node = node.left_node
    # 如果要查找的点在当前维度上大于当前节点点数据，则向右子树查找
    if point[x_or_y] > node.point[x_or_y]:
        next_node = node.right_node
    # 如果下一个节点为空，说明找到了应该插入的位置，返回当前节点作为父节点
    if next_node is None:
        return node
    # 递归查找下一个节点
    return search_node(next_node, point, depth + 1)

# 将点插入到已有节点的左节点或者右节点上
def insert_kdtree(node, point, depth=0):
    """
    实现思路：在K-D树中插入新点，首先查找合适的插入位置，
              然后创建新节点并连接到树中
    功能：将空间点插入到K-D树中

    参数：
    - node: K-D树的根节点
    - point: 要插入的点
    - depth: 当前插入深度，用于确定分割维度，默认为0

    返回值：None
    """
    # 如果根节点为空，返回None
    if node is None:
        return None
    # 查找应该插入的位置的父节点
    parent_node = search_node(node, point, depth)
    # 如果父节点为None，说明点已存在，不进行插入
    if parent_node is None:
        return None
    # 根据深度确定当前分割维度
    x_or_y = depth % 2
    # 创建新的节点
    new_node = KDTreeNode(point, None, None)
    # 根据点在当前维度上的大小决定插入到左子树还是右子树
    if point[x_or_y] < parent_node.point[x_or_y]:
        parent_node.left_node = new_node
    if point[x_or_y] > parent_node.point[x_or_y]:
        parent_node.right_node = new_node
    return None

# 构建平衡k-d树
def build_avl_kdtree(points, depth=0):
    """
    实现思路：将点集转换为平衡K-D树，
              通过选取中间点作为根节点，递归构建左右子树
    功能：构建平衡的K-D树

    参数：
    - points: 点坐标列表
    - depth: 当前构建深度，用于确定分割维度，默认为0

    返回值：
    - KDTreeNode: 构建好的平衡K-D树的根节点
    """
    # 如果点集为空，则返回空节点
    if len(points) == 0:
        return None
    # 根据深度确定当前分割维度
    x_or_y = depth % 2
    # 按当前维度坐标排序点集
    points.sort(key=lambda p: p[x_or_y])
    # 计算中间索引
    middle_index = len(points) // 2
    # 递归构建左子树
    left_node = build_avl_kdtree(points[:middle_index], depth + 1)
    # 递归构建右子树
    right_node = build_avl_kdtree(points[middle_index + 1:], depth + 1)
    # 使用中间点创建根节点，并连接左右子树
    return KDTreeNode(points[middle_index], left_node, right_node)

#打印树
def print_node(node):
    """
    实现思路：采用中序遍历的方式打印K-D树的所有节点点数据

    时间复杂度：O(n) - 需要访问所有节点
    空间复杂度：O(log n) - 递归调用栈空间

    功能：中序遍历打印K-D树的所有节点

    参数：
    - node: 当前要打印的节点

    返回值：无
    """
    # 如果当前节点为空，则直接返回
    if node is None:  #没有判断node为None的情况
        return
    # 先递归打印左子树
    print_node(node.left_node)
    # 打印当前节点点数据
    print(node.point)
    # 再递归打印右子树
    print_node(node.right_node)

# 搜索在矩形框范围内的k-d树上的节点
def search_rectangle(tree, rect, depth=0, found_list=None):
    """
    实现思路：在K-D树中搜索矩形范围内的所有点，
              根据当前分割维度判断搜索方向，剪枝优化搜索效率
    功能：K-D树的矩形框查找

    参数：
    - tree: K-D树的当前节点
    - rect: 矩形范围[[min_x, min_y], [max_x, max_y]]
    - depth: 当前搜索深度，默认为0
    - found_list: 搜索到的结果存储列表，默认为None

    返回值：包含所有在矩形范围内的点的列表
    """
    # 如果结果列表为空，初始化为空列表
    if found_list is None:
        found_list = []

    # 如果当前节点为空，返回结果列表
    if tree is None:
        return found_list

    # 根据深度确定当前分割维度(0为x轴，1为y轴)
    x_or_y = depth % 2 #0->x, 1->y

    # 如果当前节点点在分割维度上小于矩形最小值，则只在右子树搜索
    if tree.point[x_or_y] < rect[0][x_or_y]:
        search_rectangle(tree.right_node, rect, depth + 1, found_list)
        return found_list

    # 如果当前节点点在分割维度上大于矩形最大值，则只在左子树搜索
    if tree.point[x_or_y] > rect[1][x_or_y]:
        search_rectangle(tree.left_node, rect, depth + 1, found_list)
        return found_list

    # 获取当前节点点坐标
    x, y = tree.point[0], tree.point[1]
    # 判断当前节点点是否在矩形范围内
    if rect[0][0] <= x <= rect[1][0] and rect[0][1] <= y <= rect[1][1]:
        # 如果在范围内，添加到结果列表
        found_list.append(tree.point)

    # 递归搜索左右子树
    search_rectangle(tree.left_node, rect, depth + 1, found_list)
    search_rectangle(tree.right_node, rect, depth + 1, found_list)

    return found_list

# 搜索在圆形范围内的k-d树上的节点
def search_circle(tree, center, r, depth=0, found_list=None):
    """
    实现思路：在K-D树中搜索圆形范围内的所有点，
              根据当前分割维度判断搜索方向，剪枝优化搜索效率
    功能：搜索在圆形范围内的K-D树上的节点

    参数：
    - tree: 已构建的K-D树
    - center: 圆心Point
    - r: 半径
    - depth: 搜索深度，默认为0
    - found_list: 搜索到的结果存储变量，默认为None

    返回值：包含所有在圆形范围内的点的列表
    """
    # 如果结果列表为空，初始化为空列表
    if found_list is None:
        found_list = []

    # 如果当前节点为空，返回结果列表
    if tree is None:
        return found_list

    # 根据深度确定当前分割维度
    x_or_y = depth % 2

    # 如果当前节点点在分割维度上小于圆心减半径，则只在右子树搜索
    if tree.point[x_or_y] < center[x_or_y]-r:
        search_circle(tree.right_node, center, r, depth + 1, found_list)
        return found_list

    # 如果当前节点点在分割维度上大于等于圆心加半径，则只在左子树搜索
    if tree.point[x_or_y] >= center[x_or_y]+r:
        search_circle(tree.left_node, center, r, depth + 1, found_list)
        return found_list

    # 计算当前节点点与圆心的距离
    distance = tree.point.euclidean_distance(center)
    # 如果距离小于等于半径，则点在圆内
    if distance <= r:
        # 添加到结果列表
        found_list.append(tree.point)

    # 递归搜索左右子树
    search_circle(tree.left_node, center, r, depth + 1, found_list)
    search_circle(tree.right_node, center, r, depth + 1, found_list)

    return found_list

# 搜索距离给定点最近的k-d树上的某节点
def search_nearest_neighbor(tree, point, depth=0):
    """
    实现思路：在K-D树中搜索距离给定点最近的点，
              采用递归搜索到叶子节点再回溯的方式，
              利用距离判断进行剪枝优化
    功能：K-D树最近邻查询

    参数：
    - tree: 已构建的K-D树
    - point: 给定的点
    - depth: 递归树的深度，默认为0

    返回值：元组(最近点, 最近距离)
    """
    # 初始化最近点和最小距离
    found_point = None
    min_distance = float('inf')

    # 内部递归函数，避免使用全局变量
    def _search_helper(current_tree, current_depth, current_found, current_min):
        # 如果当前节点为空，返回当前结果
        if current_tree is None:
            return current_found, current_min

        # 如果是叶子节点，那么计算该节点与给定点的距离
        if current_tree.left_node is None and current_tree.right_node is None:
            # 计算该节点与给定点的距离
            leaf_distance = current_tree.point.euclidean_distance(point)
            # 如果距离小于current_min
            if leaf_distance < current_min:
                # 更新最短距离和最近点
                current_min = leaf_distance
                current_found = current_tree.point
            return current_found, current_min

        # 如果不是叶子节点，那么继续寻找叶子节点
        # 根据深度确定当前分割维度
        x_or_y = current_depth % 2
        # 根据点在当前维度上的相对位置确定近侧和远侧子树
        if current_tree.point[x_or_y] < point[x_or_y]:
            nearest_neighbor = current_tree.right_node
            farthest_neighbor = current_tree.left_node
        else:
            nearest_neighbor = current_tree.left_node
            farthest_neighbor = current_tree.right_node

        # 如果近侧子树不为空，递归搜索近侧子树
        if nearest_neighbor is not None:
            current_found, current_min = _search_helper(nearest_neighbor, current_depth + 1, current_found, current_min)

        # 找到叶子节点后一层层往回退到根节点，
        # 计算叶子节点和根节点之间的路径上所有点与给定点的距离，
        # 并进行最邻近判断和处理
        distance = current_tree.point.euclidean_distance(point)  #例如ppt图中的点M
        # 如果当前节点距离小于已知最小距离，更新最近点和最小距离
        if distance < current_min:
            current_found = current_tree.point
            current_min = distance

        # 判断farthest_neighbor另一侧的点是否在考虑范围，例如ppt图中的点M
        # 如果给定点与nearest_neighbor的父节点current_tree的x或y距离小于已有的current_min
        # 那么该current_tree节点的另一侧的点也在考虑范围内，需要进行搜索
        if abs(current_tree.point[x_or_y] - point[x_or_y]) < current_min:
            farthest_found, farthest_min = _search_helper(farthest_neighbor, current_depth + 1, current_found, current_min)
            if farthest_min < current_min:
                current_found = farthest_found
                current_min = farthest_min

        return current_found, current_min

    # 调用内部递归函数
    return _search_helper(tree, depth, found_point, min_distance)

# 测试代码
if __name__ == "__main__":
    # 点列表
    points = [Point(2, 2), Point(0, 5), Point(8, 0), Point(9, 8), Point(7, 14), Point(13, 12), Point(14, 13)]
    # 构建k-d树测试
    root = KDTreeNode(points[0], None, None)
    for point in points:
        insert_kdtree(root, point, 0)
    # print(root)
    # 矩形范围查询测试
    rect = [[1, 1], [10, 10]]
    found_list = search_rectangle(root, rect)
    print("矩形范围查询结果:", found_list)

    # 圆形范围查询测试
    center = Point(5, 5)
    r = 5
    circle_found_list = search_circle(root, center, r)
    print("圆形范围查询结果:", circle_found_list)

    # 最近邻查询测试
    search_point = Point(5, 5)
    nearest_point, min_dist = search_nearest_neighbor(root, search_point)
    print("最近邻查询结果:", nearest_point, "距离:", min_dist)

    # 构建平衡k-d树测试
    # root = build_avl_kdtree(points, 0)
    # print(root)
