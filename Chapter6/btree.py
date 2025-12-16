"""
二叉查找树数据结构和相关算法
@author:
@date:

"""

class BTreeNode:
    """
    实现思路：定义二叉树节点类，包含数据域和左右子节点指针

    功能：表示二叉树的一个节点
    """

    def __init__(self, data, left_node, right_node):
        """
        实现思路：初始化节点的数据和左右子节点

        输入参数：
        - data: 节点存储的数据
        - left_node: 左子节点引用
        - right_node: 右子节点引用

        返回值：无
        """
        self.data = data
        self.left_node = left_node
        self.right_node = right_node

    def __repr__(self):
        """
        实现思路：定义节点的字符串表示形式，方便打印调试

        输入参数：无

        返回值：节点数据的字符串形式
        """
        return str(self.data)

def search_node(node, data):
    """
    实现思路：在二叉查找树中递归搜索指定数据应该插入的位置，
              如果找到相同数据则返回None，否则返回应该插入位置的父节点
    满足可做其父节点的条件是：当前节点的子节点为空；数据不重复；递归终止条件
    输入参数：
    - node: 当前搜索的节点
    - data: 要查找的数据

    返回值：
    - BTreeNode: 找到的父节点，如果数据已存在则返回None
    """
    # 如果当前节点数据等于要查找的数据，说明数据已存在
    if data == node.data:
        return None

    next_node = None
    # 如果要查找的数据小于当前节点数据，则向左子树查找
    if data < node.data:
        next_node = node.left_node
    # 如果要查找的数据大于当前节点数据，则向右子树查找
    if data > node.data:
        next_node = node.right_node

    # 如果下一个节点为空，说明找到了应该插入的位置，返回当前节点作为父节点
    if next_node is None:
        return node

    # 递归查找下一个节点
    return search_node(next_node, data)

def insert_node(node, data):
    """
    实现思路：在二叉查找树中插入新节点，首先查找合适的插入位置，
              然后创建新节点并连接到树中

    输入参数：
    - node: 二叉树的根节点
    - data: 要插入的数据

    返回值：None
    """
    # 查找应该插入的位置的父节点
    parent_node = search_node(node, data)

    # 如果父节点为None，说明数据已存在，不进行插入
    if parent_node is None:
        return None

    # 创建新的节点
    new_node = BTreeNode(data, None, None)

    # 根据数据大小决定插入到左子树还是右子树
    if data < parent_node.data:
        parent_node.left_node = new_node
    if data > parent_node.data:
        parent_node.right_node = new_node

    return None

def build_avl_btree(datas):
    """
    实现思路：将有序数组转换为平衡二叉查找树，
              通过选取中间元素作为根节点，递归构建左右子树

    输入参数：
    - datas: 已排序的数据列表

    返回值：
    - BTreeNode: 构建好的平衡二叉查找树的根节点
    """
    # 如果数据列表为空，则返回空节点
    if len(datas) == 0:
        return None

    # 计算中间索引
    middle_index = len(datas) // 2

    # 递归构建左子树
    left_node = build_avl_btree(datas[:middle_index])

    # 递归构建右子树
    right_node = build_avl_btree(datas[middle_index+1:])

    # 使用中间元素创建根节点，并连接左右子树
    return BTreeNode(datas[middle_index], left_node, right_node)


def print_node(node):
    """
    实现思路：采用中序遍历的方式打印二叉树的所有节点数据，
              这样可以按照从小到大的顺序输出数据

    输入参数：
    - node: 当前要打印的节点

    返回值：无
    """
    # 如果当前节点为空，则直接返回
    if node is None:
        return

    # 先递归打印左子树
    print_node(node.left_node)

    # 打印当前节点数据
    print(node.data)

    # 再递归打印右子树
    print_node(node.right_node)


# 主程序入口
if __name__ == '__main__':
    # 初始化测试数据
    datas = [4,3,6,8,2,9,0,7,1,5]

    # 方法一：逐个插入节点（被注释掉）
    root = BTreeNode(datas[0], None, None)
    for data in datas[1:]:
        insert_node(root, data)

    # 方法二：先排序再构建平衡二叉树
    # datas.sort()  # 对数据进行排序
    # root = build_avl_btree(datas)  # 构建平衡二叉查找树
    print_node(root)  # 中序遍历打印所有节点
