from collections import deque


def bfs(graph, start):
    """
    基本广度优先搜索实现
    :param graph: 图的邻接表表示(dict)
    :param start: 起始节点
    :return: None (直接打印访问顺序)
    """

    # deque是collections模块中的一个类，它提供了一个双端队列。它支持从两端快速地添加（append）和删除（pop）元素。
    # deque是“double - ended queue”的缩写，它在某些方面类似于列表，但是在两端进行插入和删除操作时更加高效。
    visited = set()
    queue = deque([start])
    visited.add(start)

    while queue:
        vertex = queue.popleft()
        print(vertex, end=' ')  # 访问节点

        for neighbor in graph[vertex]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)


def bfs_level_order(graph, start):
    """
    带层级信息的广度优先搜索，显式展示层级结构，便于分析图的层次关系
    :param graph: 图的邻接表表示(dict)
    :param start: 起始节点
    :return: None (打印每层的节点)
    """
    visited = set()
    queue = deque([(start, 0)])  # (节点, 层级)
    visited.add(start)
    current_level = 0
    level_nodes = []

    while queue:
        vertex, level = queue.popleft()

        if level > current_level:
            print(f"Level {current_level}: {level_nodes}")
            current_level = level
            level_nodes = []

        level_nodes.append(vertex)

        for neighbor in graph[vertex]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, level + 1))

    # 打印最后一层
    if level_nodes:
        print(f"Level {current_level}: {level_nodes}")


def bfs_shortest_path(graph, start, goal):
    """
    使用BFS查找最短路径
    :param graph: 图的邻接表表示(dict)
    :param start: 起始节点
    :param goal: 目标节点
    :return: 最短路径列表
    """
    # 记录节点的前驱节点，用于重建路径
    predecessor = {start: None}
    queue = deque([start])

    while queue:
        vertex = queue.popleft()

        if vertex == goal:
            # 重建路径
            path = []
            while vertex is not None:
                path.append(vertex)
                vertex = predecessor[vertex]
            return path[::-1]  # 反转路径

        for neighbor in graph[vertex]:
            if neighbor not in predecessor:
                predecessor[neighbor] = vertex
                queue.append(neighbor)

    return None  # 没有找到路径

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

    print("基本BFS遍历结果:")
    bfs(graph, 'A')

    print("\n\n带层级的BFS遍历:")
    bfs_level_order(graph, 'A')

    print("\n从A到F的最短路径:")
    print(bfs_shortest_path(graph, 'A', 'F'))

# 输出
# 基本BFS遍历结果:
# A B C D E F
#
# 带层级的BFS遍历:
# Level 0: ['A']
# Level 1: ['B', 'C']
# Level 2: ['D', 'E', 'F']
#
# 从A到F的最短路径:
# ['A', 'C', 'F']