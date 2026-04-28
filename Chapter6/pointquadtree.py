from unittest import case

from kdtree import KDTreeNode
from point import Point


class PQTreeNode:
    """
    实现思路：定义四叉树节点类，包含点数据和四个象限子节点指针

    功能：表示四叉树的一个节点，用于存储空间点数据
    """

    def __init__(self, point, nw, ne, sw, se):
        """
        实现思路：初始化节点的点数据和四个象限子节点引用

        参数：
        - point: 节点存储的空间点数据
        - nw: 西北象限子节点引用
        - ne: 东北象限子节点引用
        - sw: 西南象限子节点引用
        - se: 东南象限子节点引用

        返回值：无
        """
        self.point = point
        self.nw = nw
        self.ne = ne
        self.sw = sw
        self.se = se


def search_pqree_node(node: PQTreeNode, point: Point):
    """
    实现思路：在四叉树中递归搜索指定点应该插入的位置，
              根据点相对于当前节点的象限位置确定搜索方向

    时间复杂度：平均情况 O(log n)，最坏情况 O(n)
    空间复杂度：O(log n) 递归调用栈空间

    功能：在四叉树中搜索指定点的插入位置

    参数：
    - node: 当前搜索的四叉树节点
    - point: 要查找的点

    返回值：元组(父节点, 象限编号) 或 None（如果节点为空）
    """
    # 如果当前节点为空，返回None
    if node is None:
        return None
    x, y = point.x, point.y  # 待插入点的坐标
    tx, ty = node.point.x, node.point.y  # 被查找节点的点坐标

    dx, dy = 0, 0
    # 根据x坐标确定左右位置关系
    if x >= tx:
        dx = 1
    # 根据y坐标确定上下位置关系
    if y <= ty:
        dy = 1
    # 计算待插入点point位于node的哪个象限
    # 0:西北(NW), 1:东北(NE), 2:西南(SW), 3:东南(SE)
    dnum = dx + 2 * dy
    # 获取对应象限的子节点
    child = [node.nw, node.ne, node.sw, node.se][dnum]
    # 如果子节点为空，说明找到了插入位置，返回父节点和象限编号
    if child is None:
        return node, dnum
    # 递归在对应象限的子节点中继续搜索
    return search_pqree_node(child, point)


def insert_pqtree_node(node, point: Point):
    """
    实现思路：在四叉树中插入新点，首先查找合适的插入位置，
              然后创建新节点并连接到树中对应象限

    时间复杂度：平均情况 O(log n)，最坏情况 O(n)
    空间复杂度：O(log n) 递归调用栈空间

    功能：将空间点插入到四叉树中

    参数：
    - node: 四叉树的根节点
    - point: 要插入的点

    返回值：None
    """
    # 如果根节点为空，返回None
    if node is None:
        return None
    # 查找应该插入的位置的父节点和象限编号
    parent_node, dnum = search_pqree_node(node, point)
    # 创建新的节点
    new_node = PQTreeNode(point, None, None, None, None)
    x, y = point.x, point.y
    tx, ty = parent_node.point.x, parent_node.point.y
    # 单独判断属于哪个象限并插入到对应位置
    if x <= tx and y >= ty:
        parent_node.nw = new_node
    if x <= tx and y < ty:
        parent_node.sw = new_node
    if x > tx and y >= ty:
        parent_node.ne = new_node
    if x > tx and y < ty:
        parent_node.se = new_node
    # 或使用返回的dnum参数
    # match dnum:
    #     case 0: new_node.nw = new_node
    #     case 1: new_node.ne = new_node
    #     case 2: new_node.sw = new_node
    #     case 3: new_node.se = new_node

    # 或使用setattr赋值
    # setattr(parent_node, ['nw', 'ne', 'sw', 'se'][dnum], new_node)
    return None


def search_rectangle(node: PQTreeNode, rect_min: Point, rect_max: Point, found: list = None):
    """
    实现思路：在四叉树中搜索矩形范围内的所有点，
              根据节点与查询矩形的空间关系决定是否需要搜索子节点
    功能：四叉树的矩形范围查找

    参数：
    - node: 四叉树的当前节点
    - rect_min: 矩形范围的最小点坐标
    - rect_max: 矩形范围的最大点坐标
    - found: 搜索到的结果存储列表，默认为None

    返回值：包含所有在矩形范围内的点的列表
    """
    # 如果结果列表为空，初始化为空列表
    if found is None:
        found = []

    # 如果当前节点为空，返回结果列表
    if node is None:
        return found

    # 获取当前节点点坐标
    x, y = node.point.x, node.point.y

    # 判断当前节点是否在矩形范围内
    if rect_min.x <= x <= rect_max.x and rect_min.y <= y <= rect_max.y:
        # 如果在范围内，添加到结果列表
        found.append(node.point)

    # 根据矩形与各象限的关系决定是否需要搜索对应的子节点
    # 西北象限(NW): x < tx 且 y > ty
    if rect_min.x < node.point.x and rect_max.y > node.point.y:
        search_rectangle(node.nw, rect_min, rect_max, found)

    # 东北象限(NE): x > tx 且 y > ty
    if rect_max.x > node.point.x and rect_max.y > node.point.y:
        search_rectangle(node.ne, rect_min, rect_max, found)

    # 西南象限(SW): x < tx 且 y < ty
    if rect_min.x < node.point.x and rect_min.y < node.point.y:
        search_rectangle(node.sw, rect_min, rect_max, found)

    # 东南象限(SE): x > tx 且 y < ty
    if rect_max.x > node.point.x and rect_min.y < node.point.y:
        search_rectangle(node.se, rect_min, rect_max, found)

    return found


def search_circle(node: PQTreeNode, center: Point, radius: float, found: list = None):
    """
    实现思路：在四叉树中搜索圆形范围内的所有点，
              根据节点与圆的空间关系决定是否需要搜索子节点
    功能：四叉树的圆形范围查找

    参数：
    - node: 四叉树的当前节点
    - center: 圆心坐标
    - radius: 圆的半径
    - found: 搜索到的结果存储列表，默认为None

    返回值：包含所有在圆形范围内的点的列表
    """
    # 如果结果列表为空，初始化为空列表
    if found is None:
        found = []

    # 如果当前节点为空，返回结果列表
    if node is None:
        return found

    # 计算当前节点点与圆心的距离
    distance = node.point.euclidean_distance(center)

    # 如果距离小于等于半径，则点在圆内
    if distance <= radius:
        # 添加到结果列表
        found.append(node.point)

    # 根据圆与各象限的关系决定是否需要搜索对应的子节点
    # 判断是否位于西北象限
    # 西北象限(NW): x < tx 且 y > ty
    # 检查该象限是否与圆相交
    nw_min_x = float('-inf')
    nw_max_x = node.point.x
    nw_min_y = node.point.y
    nw_max_y = float('inf')

    # 简化的相交判断：检查圆心到象限边界的最小距离
    nw_closest_x = max(nw_min_x, min(center.x, nw_max_x))#圆心在x轴方向上到西北象限区域的最近点坐标
    nw_closest_y = max(nw_min_y, min(center.y, nw_max_y))#圆心在y轴方向上到西北象限区域的最近点坐标
    nw_distance_sq = (nw_closest_x - center.x) ** 2 + (nw_closest_y - center.y) ** 2 #用于判断圆与西北象限区域是否相交（当距离小于等于半径时相交）

    if nw_distance_sq <= radius ** 2:
        search_circle(node.nw, center, radius, found)

    # 东北象限(NE): x > tx 且 y > ty
    ne_min_x = node.point.x
    ne_max_x = float('inf')
    ne_min_y = node.point.y
    ne_max_y = float('inf')

    ne_closest_x = max(ne_min_x, min(center.x, ne_max_x))
    ne_closest_y = max(ne_min_y, min(center.y, ne_max_y))
    ne_distance_sq = (ne_closest_x - center.x) ** 2 + (ne_closest_y - center.y) ** 2

    if ne_distance_sq <= radius ** 2:
        search_circle(node.ne, center, radius, found)

    # 西南象限(SW): x < tx 且 y < ty
    sw_min_x = float('-inf')
    sw_max_x = node.point.x
    sw_min_y = float('-inf')
    sw_max_y = node.point.y

    sw_closest_x = max(sw_min_x, min(center.x, sw_max_x))
    sw_closest_y = max(sw_min_y, min(center.y, sw_max_y))
    sw_distance_sq = (sw_closest_x - center.x) ** 2 + (sw_closest_y - center.y) ** 2

    if sw_distance_sq <= radius ** 2:
        search_circle(node.sw, center, radius, found)

    # 东南象限(SE): x > tx 且 y < ty
    se_min_x = node.point.x
    se_max_x = float('inf')
    se_min_y = float('-inf')
    se_max_y = node.point.y

    se_closest_x = max(se_min_x, min(center.x, se_max_x))
    se_closest_y = max(se_min_y, min(center.y, se_max_y))
    se_distance_sq = (se_closest_x - center.x) ** 2 + (se_closest_y - center.y) ** 2

    if se_distance_sq <= radius ** 2:
        search_circle(node.se, center, radius, found)

    return found


def search_nearest_neighbor(node: PQTreeNode, target_point: Point, best_point=None, best_distance=float('inf')):
    """
    实现思路：在四叉树中搜索距离给定点最近的点，
              根据点与各象限的空间关系决定搜索顺序，优先搜索更接近的象限
    功能：四叉树最近邻查询

    参数：
    - node: 四叉树的当前节点
    - target_point: 目标查询点
    - best_point: 当前找到的最近点，默认为None
    - best_distance: 当前最小距离，默认为无穷大

    返回值：元组(最近点, 最近距离)
    """
    # 如果当前节点为空，返回当前最佳结果
    if node is None:
        return best_point, best_distance

    # 计算当前节点与目标点的距离
    current_distance = node.point.euclidean_distance(target_point)

    # 如果当前距离更小，更新最佳点和距离
    if current_distance < best_distance:
        best_point = node.point
        best_distance = current_distance

    # 确定目标点target_point所在的象限，node的象限为0-3
    dx = 1 if target_point.x >= node.point.x else 0
    dy = 1 if target_point.y <= node.point.y else 0
    target_quadrant = dx + 2 * dy

    # 定义象限搜索顺序：优先搜索目标点所在象限，然后按距离排序其他象限
    # 构建搜索顺序列表，优先搜索目标点所在的象限，然后依次搜索其他象限
    # 每个元素是一个元组(象限编号, 对应的子节点)
    quadrants = [
        # 首先搜索目标点所在的象限
        (target_quadrant, [node.nw, node.ne, node.sw, node.se][target_quadrant]),
        # 然后按顺序搜索其余三个象限
        ((target_quadrant + 1) % 4, [node.nw, node.ne, node.sw, node.se][(target_quadrant + 1) % 4]),
        ((target_quadrant + 2) % 4, [node.nw, node.ne, node.sw, node.se][(target_quadrant + 2) % 4]),
        ((target_quadrant + 3) % 4, [node.nw, node.ne, node.sw, node.se][(target_quadrant + 3) % 4])
    ]

    # 按顺序搜索各个象限
    for quadrant_num, child_node in quadrants:
        if child_node is not None:
            # 计算到该象限的最小可能距离（用于剪枝），当计算目标点所在的象限时，此时最小可能距离为0
            min_possible_distance = 0
            if quadrant_num == 0:  # NW象限
                min_x = min(target_point.x, node.point.x)
                max_y = max(target_point.y, node.point.y)
                min_possible_distance = ((target_point.x - min_x) ** 2 + (target_point.y - max_y) ** 2) ** 0.5
            elif quadrant_num == 1:  # NE象限
                min_x = max(target_point.x, node.point.x)
                max_y = max(target_point.y, node.point.y)
                min_possible_distance = ((target_point.x - min_x) ** 2 + (target_point.y - max_y) ** 2) ** 0.5
            elif quadrant_num == 2:  # SW象限
                min_x = min(target_point.x, node.point.x)
                min_y = min(target_point.y, node.point.y)
                min_possible_distance = ((target_point.x - min_x) ** 2 + (target_point.y - min_y) ** 2) ** 0.5
            else:  # SE象限
                min_x = max(target_point.x, node.point.x)
                min_y = min(target_point.y, node.point.y)
                min_possible_distance = ((target_point.x - min_x) ** 2 + (target_point.y - min_y) ** 2) ** 0.5

            # 如果该象限的最小可能距离小于当前最佳距离，则需要搜索
            if min_possible_distance < best_distance:
                best_point, best_distance = search_nearest_neighbor(
                    child_node, target_point, best_point, best_distance)

    return best_point, best_distance


if __name__ == '__main__':
    # 点列表
    points = [Point(2, 2), Point(0, 5), Point(8, 0), Point(9, 8), Point(7, 14), Point(13, 12), Point(14, 13)]
    # 创建四叉树根节点
    root = PQTreeNode(points[0], None, None, None, None)
    # 逐个插入点到四叉树中
    for point in points[1:]:
        insert_pqtree_node(root, point)
    # 打印根节点信息
    print(root)
