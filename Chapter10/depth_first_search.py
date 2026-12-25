graph = {
        'A': ['B', 'C'],
        'B': ['A', 'D', 'E'],
        'C': ['A', 'F'],
        'D': ['B'],
        'E': ['B', 'F'],
        'F': ['C', 'E']
    }
def dfs_recursive(graph, start, visited=None):
    """
    递归实现深度优先搜索
    :param graph: 图的邻接表表示(dict)
    :param start: 起始节点
    :param visited: 已访问节点集合(set)
    :return: None (直接打印访问顺序)
    """
    if visited is None:
        visited = set()
    visited.add(start)
    print(start, end=' ')  # 访问节点

    for neighbor in graph[start]:
        if neighbor not in visited:
            dfs_recursive(graph, neighbor, visited)


def dfs_iterative(graph, start):
    """
    非递归实现深度优先搜索(使用栈)
    :param graph: 图的邻接表表示(dict)
    :param start: 起始节点
    :return: None (直接打印访问顺序)
    """
    visited = set()
    stack = [start]  #使用 list 列表模拟栈功能的实现方法是，使用 append() 方法存入数据；使用 pop() 方法读取数据。

    while stack:
        vertex = stack.pop()
        if vertex not in visited:
            print(vertex, end=' ')  # 访问节点
            visited.add(vertex)
            # 将邻接节点按逆序压入栈，以保持与递归相同的访问顺序
            # 例如 后面例子第一个 'A': ['B', 'C'],在递归访问中，按照B->C的顺序访问，
            # 所以在把B和C压入栈的时候，按照先入后出的原则，如果再按照B->C的顺序访问，
            # 则需要把C先压入，B后压入，才能B先出，C后出。所以需要用reversed将['B', 'C']的顺序反转
            stack.extend(reversed(graph[vertex]))


def dfs_paths(graph, start, goal):
    """
    带路径的DFS实现，如果需要记录路径
    查找从start到goal的所有路径(DFS)
    :param graph: 图的邻接表表示(dict)
    :param start: 起始节点
    :param goal: 目标节点
    :return: 生成器，产生所有路径
    """
    stack = [(start, [start])]
    visited = set()

    while stack:
        (vertex, path) = stack.pop()
        if vertex not in visited:
            if vertex == goal:
                yield path
            visited.add(vertex)
            for neighbor in graph[vertex]:
                if neighbor not in path:  # 避免环路
                    stack.append((neighbor, path + [neighbor]))


# 使用示例
# print("\n从A到F的所有路径:")
# for path in dfs_paths(graph, 'A', 'F'):
#     print(path)

if __name__ == '__main__':
    # 定义图的邻接表
    graph = {
        'A': ['B', 'C'],
        'B': ['A', 'D', 'E'],
        'C': ['A', 'F'],
        'D': ['B'],
        'E': ['B', 'F'],
        'F': ['C', 'E']
    }

    print("递归DFS遍历结果:")
    dfs_recursive(graph, 'A')
    print("\n\n栈实现的DFS遍历结果:")
    dfs_iterative(graph, 'A')

# 输出
# 递归DFS遍历结果:
# A B D E F C
#
# 栈实现的DFS遍历结果:
# A B D E F C