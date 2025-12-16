


def floyd_warshall(graph):
    """
    Floyd-Warshall算法实现所有结点对最短路径
    :param graph: 邻接矩阵表示的图，graph[i][j]表示i到j的边权，无边为inf，自身为0
    :return: (距离矩阵, 前驱矩阵)
    """
    n = len(graph)
    dist = [row[:] for row in graph]  # 距离矩阵副本
    next_node = [[None] * n for _ in range(n)]  # 前驱矩阵

    # 初始化前驱矩阵
    for i in range(n):
        for j in range(n):
            if graph[i][j] != float('inf') and i != j:
                next_node[i][j] = j

    # 动态规划核心
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
                    next_node[i][j] = next_node[i][k]

    # 检测负权环
    for i in range(n):
        if dist[i][i] < 0:
            raise ValueError("图中存在负权环")

    return dist, next_node


def reconstruct_path(start, end, next_node):
    """根据前驱矩阵重建路径"""
    if next_node[start][end] is None:
        return []
    path = [start]
    while start != end:
        start = next_node[start][end]
        path.append(start)
    return path


import heapq


def johnson(graph):
    """
    Johnson算法实现所有结点对最短路径
    :param graph: 邻接表表示的图，{u: [(v, w), ...]}
    :return: 距离字典 {u: {v: distance}}
    """
    # 添加新节点q到所有节点
    new_graph = graph.copy()
    new_graph['q'] = [(v, 0) for v in graph]

    # 使用Bellman-Ford计算h(v)
    h = {v: 0 for v in new_graph}
    for _ in range(len(new_graph) - 1):
        updated = False
        for u in new_graph:
            for v, w in new_graph[u]:
                if h[u] + w < h[v]:
                    h[v] = h[u] + w
                    updated = True
        if not updated:
            break

    # 检查负权环
    for u in new_graph:
        for v, w in new_graph[u]:
            if h[u] + w < h[v]:
                raise ValueError("图中存在负权环")

    # 重新赋权
    reweighted_graph = {u: [] for u in graph}
    for u in graph:
        for v, w in graph[u]:
            reweighted_graph[u].append((v, w + h[u] - h[v]))

    # 对每个节点运行Dijkstra
    distances = {}
    for u in graph:
        dist = {v: float('inf') for v in graph}
        dist[u] = 0
        heap = [(0, u)]

        while heap:
            current_dist, current = heapq.heappop(heap)
            if current_dist > dist[current]:
                continue
            for neighbor, weight in reweighted_graph[current]:
                if dist[current] + weight < dist[neighbor]:
                    dist[neighbor] = dist[current] + weight
                    heapq.heappush(heap, (dist[neighbor], neighbor))

        # 恢复原始距离
        distances[u] = {v: dist[v] + h[v] - h[u] for v in dist}

    return distances


import heapq


def repeated_dijkstra(graph):
    """
    重复Dijkstra算法实现所有结点对最短路径（无负权边）
    :param graph: 邻接表表示的图，{u: [(v, w), ...]}
    :return: 距离字典 {u: {v: distance}}
    """
    distances = {}
    for u in graph:
        dist = {v: float('inf') for v in graph}
        dist[u] = 0
        heap = [(0, u)]

        while heap:
            current_dist, current = heapq.heappop(heap)
            if current_dist > dist[current]:
                continue
            for neighbor, weight in graph[current]:
                if dist[current] + weight < dist[neighbor]:
                    dist[neighbor] = dist[current] + weight
                    heapq.heappush(heap, (dist[neighbor], neighbor))

        distances[u] = dist
    return distances


if __name__ == '__main__':
    # 邻接矩阵表示的图（Floyd-Warshall用）
    INF = float('inf')
    graph_matrix = [
        [0, 3, 8, INF, -4],
        [INF, 0, INF, 1, 7],
        [INF, 4, 0, INF, INF],
        [2, INF, -5, 0, INF],
        [INF, INF, INF, 6, 0]
    ]

    # 邻接表表示的图（Johnson和Dijkstra用）
    graph_dict = {
        'A': [('B', 3), ('C', 8), ('E', -4)],
        'B': [('D', 1), ('E', 7)],
        'C': [('B', 4)],
        'D': [('A', 2), ('C', -5)],
        'E': [('D', 6)]
    }

    print("Floyd-Warshall算法结果:")
    try:
        dist, next_node = floyd_warshall(graph_matrix)
        for i in range(len(dist)):
            for j in range(len(dist)):
                if i != j and dist[i][j] != INF:
                    print(f"{i}->{j}: 距离={dist[i][j]}, 路径={reconstruct_path(i, j, next_node)}")
    except ValueError as e:
        print(e)

    print("\nJohnson算法结果:")
    try:
        johnson_dist = johnson(graph_dict)
        for u in johnson_dist:
            for v in johnson_dist[u]:
                print(f"{u}->{v}: 距离={johnson_dist[u][v]}")
    except ValueError as e:
        print(e)

    print("\n重复Dijkstra算法结果:")
    dijkstra_dist = repeated_dijkstra(graph_dict)
    for u in dijkstra_dist:
        for v in dijkstra_dist[u]:
            print(f"{u}->{v}: 距离={dijkstra_dist[u][v]}")