import heapq

from scipy.sparse.csgraph import dijkstra
graph = []
for vertex in graph:
    dijkstra(graph, vertex)


def dijkstra(graph, start):
    """
    Dijkstra算法实现单源点最短路径（适用于无负权边的图）
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :param start: 起始顶点
    :return: (最短距离字典, 前驱节点字典)
    """
    # 初始化距离字典，所有节点距离设为无穷大
    distances = {vertex: float('infinity') for vertex in graph}
    distances[start] = 0
    # 前驱节点字典，用于记录最短路径中每个顶点的直接前驱节点（即“从哪个顶点到达当前顶点”），
    # 例如：{'A': None, 'B': 'A', 'C': 'B'}
    # 'B': 'A' 表示从 A 直接到 B。
    # 'C': 'B' 表示从 B 到 C。
    # 'A': None 表示 A 是起点，没有前驱。
    predecessors = {vertex: None for vertex in graph}

    # 使用优先队列（最小堆）
    priority_queue = [(0, start)]

    while priority_queue:
        current_distance, current_vertex = heapq.heappop(priority_queue)

        # 如果当前距离大于已知最短距离，跳过
        if current_distance > distances[current_vertex]:
            continue

        for neighbor, weight in graph[current_vertex]:
            distance = current_distance + weight

            # 找到更短路径
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                predecessors[neighbor] = current_vertex
                heapq.heappush(priority_queue, (distance, neighbor))

    return distances, predecessors


def get_shortest_path(predecessors, start, end):
    """
    根据前驱节点字典重建最短路径
    :param predecessors: 前驱节点字典
    :param start: 起始顶点
    :param end: 目标顶点
    :return: 最短路径列表
    """
    path = []
    current_vertex = end

    while current_vertex != start:
        path.append(current_vertex)
        current_vertex = predecessors[current_vertex]
        if current_vertex is None:  # 没有路径可达
            return None

    path.append(start)
    return path[::-1]  # 反转路径


def bellman_ford(graph, start):
    """
    Bellman-Ford算法实现单源点最短路径（可处理负权边，检测负权环）
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :param start: 起始顶点
    :return: (最短距离字典, 前驱节点字典, 是否存在负权环)
    """
    # 初始化距离字典
    distances = {vertex: float('infinity') for vertex in graph}
    distances[start] = 0
    # 前驱节点字典
    predecessors = {vertex: None for vertex in graph}

    # 松弛操作 |V|-1 次
    for _ in range(len(graph) - 1):
        updated = False
        for u in graph:
            for v, weight in graph[u]:
                if distances[u] + weight < distances[v]:
                    distances[v] = distances[u] + weight
                    predecessors[v] = u
                    updated = True
        if not updated:  # 提前终止
            break

    # 检查负权环
    has_negative_cycle = False
    for u in graph:
        for v, weight in graph[u]:
            if distances[u] + weight < distances[v]:
                has_negative_cycle = True
                break
        if has_negative_cycle:
            break

    return distances, predecessors, has_negative_cycle


from collections import deque


def spfa(graph, start):
    """
    SPFA算法（Bellman-Ford的队列优化）实现单源点最短路径
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :param start: 起始顶点
    :return: (最短距离字典, 前驱节点字典, 是否存在负权环)
    """
    # 初始化距离字典
    distances = {vertex: float('infinity') for vertex in graph}
    distances[start] = 0
    # 前驱节点字典
    predecessors = {vertex: None for vertex in graph}
    # 记录节点入队次数
    count = {vertex: 0 for vertex in graph}
    # 队列
    queue = deque([start])
    in_queue = {vertex: False for vertex in graph}
    in_queue[start] = True
    count[start] += 1

    has_negative_cycle = False

    while queue and not has_negative_cycle:
        u = queue.popleft()
        in_queue[u] = False

        for v, weight in graph[u]:
            if distances[u] + weight < distances[v]:
                distances[v] = distances[u] + weight
                predecessors[v] = u
                if not in_queue[v]:
                    queue.append(v)
                    in_queue[v] = True
                    count[v] += 1
                    # 如果入队次数超过|V|次，说明存在负权环
                    if count[v] > len(graph):
                        has_negative_cycle = True
                        break

    return distances, predecessors, has_negative_cycle


if __name__ == '__main__':
    # 定义图的邻接表表示（带权有向图）
    graph = {
        'A': [('B', 4), ('C', 2)],
        'B': [('C', 3), ('D', 2), ('E', 3)],
        'C': [('B', 1), ('D', 4), ('E', 5)],
        'D': [],
        'E': [('D', 1)]
    }

    start_node = 'A'

    print("Dijkstra算法结果:")
    d_distances, d_predecessors = dijkstra(graph, start_node)
    for vertex in graph:
        path = get_shortest_path(d_predecessors, start_node, vertex)
        print(f"{start_node} -> {vertex}: 距离={d_distances[vertex]}, 路径={path}")

    print("\nBellman-Ford算法结果:")
    bf_distances, bf_predecessors, has_neg_cycle = bellman_ford(graph, start_node)
    if has_neg_cycle:
        print("图中存在负权环！")
    else:
        for vertex in graph:
            path = get_shortest_path(bf_predecessors, start_node, vertex)
            print(f"{start_node} -> {vertex}: 距离={bf_distances[vertex]}, 路径={path}")

    print("\nSPFA算法结果:")
    spfa_distances, spfa_predecessors, has_neg_cycle = spfa(graph, start_node)
    if has_neg_cycle:
        print("图中存在负权环！")
    else:
        for vertex in graph:
            path = get_shortest_path(spfa_predecessors, start_node, vertex)
            print(f"{start_node} -> {vertex}: 距离={spfa_distances[vertex]}, 路径={path}")


# 输出结果
# Dijkstra算法结果:
# A -> A: 距离=0, 路径=['A']
# A -> B: 距离=3, 路径=['A', 'C', 'B']
# A -> C: 距离=2, 路径=['A', 'C']
# A -> D: 距离=5, 路径=['A', 'C', 'B', 'D']
# A -> E: 距离=6, 路径=['A', 'C', 'B', 'E']
#
# Bellman-Ford算法结果:
# A -> A: 距离=0, 路径=['A']
# A -> B: 距离=3, 路径=['A', 'C', 'B']
# A -> C: 距离=2, 路径=['A', 'C']
# A -> D: 距离=5, 路径=['A', 'C', 'B', 'D']
# A -> E: 距离=6, 路径=['A', 'C', 'B', 'E']
#
# SPFA算法结果:
# A -> A: 距离=0, 路径=['A']
# A -> B: 距离=3, 路径=['A', 'C', 'B']
# A -> C: 距离=2, 路径=['A', 'C']
# A -> D: 距离=5, 路径=['A', 'C', 'B', 'D']
# A -> E: 距离=6, 路径=['A', 'C', 'B', 'E']