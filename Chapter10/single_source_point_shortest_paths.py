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

    # 前驱节点字典，用于记录最短路径中每个顶点的直接前驱节点（即"从哪个顶点到达当前顶点"），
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


def bellman_ford_with_steps(graph, start):
    """
    Bellman-Ford算法实现单源点最短路径，记录每一步的过程
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :param start: 起始顶点
    :return: (最短距离字典, 前驱节点字典, 是否存在负权环, 步骤列表)
    """
    # 初始化距离字典
    distances = {vertex: float('infinity') for vertex in graph}
    distances[start] = 0
    # 前驱节点字典
    predecessors = {vertex: None for vertex in graph}

    # 记录算法执行过程
    steps = []

    # 记录初始状态
    steps.append({
        'distances': distances.copy(),
        'predecessors': predecessors.copy(),
        'relaxed_edge': None,
        'iteration': 0
    })

    # 松弛操作 |V|-1 次，松弛操作是指逐步优化最短路径估计的过程。
    # 经过足够次数的松弛后，所有节点的最短距离估计值会收敛到真实最短距离
    for iteration in range(len(graph) - 1):
        updated = False
        for u in graph:
            for v, weight in graph[u]:
                if distances[u] + weight < distances[v]:
                    old_distance = distances[v]
                    distances[v] = distances[u] + weight
                    predecessors[v] = u
                    updated = True

                    # 记录更新步骤
                    steps.append({
                        'distances': distances.copy(),
                        'predecessors': predecessors.copy(),
                        'relaxed_edge': (u, v),
                        'old_distance': old_distance,
                        'new_distance': distances[v],
                        'iteration': iteration + 1
                    })

        # 如果一轮没有更新，也要记录状态并提前终止
        if not updated:
            steps.append({
                'distances': distances.copy(),
                'predecessors': predecessors.copy(),
                'relaxed_edge': None,
                'iteration': iteration + 1
            })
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

    return distances, predecessors, has_negative_cycle, steps


def bellman_ford(graph, start):
    """
    Bellman-Ford算法实现单源点最短路径（可处理负权边，检测负权环）
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :param start: 起始顶点
    :return: (最短距离字典, 前驱节点字典, 是否存在负权环)
    """
    distances, predecessors, has_negative_cycle, _ = bellman_ford_with_steps(graph, start)
    return distances, predecessors, has_negative_cycle


import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.animation import FuncAnimation

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def visualize_bellman_ford_static(graph, start):
    """
    静态显示Bellman-Ford算法执行过程，每一步绘制一张图片，并打印文字说明
    """
    # 执行Bellman-Ford算法并获取所有步骤
    distances, predecessors, has_negative_cycle, steps = bellman_ford_with_steps(graph, start)

    if has_negative_cycle:
        print("图中存在负权环！")
        return

    # 创建图可视化
    G = nx.DiGraph()
    for u in graph:
        for v, weight in graph[u]:
            G.add_edge(u, v, weight=weight)

    # 使用固定布局以保持图的一致性
    pos = {
        'A': (0, 1),
        'B': (1, 1.5),
        'C': (1, 0.5),
        'D': (2, 1),
        'E': (3, 1)
    }

    # 为每个步骤创建单独的图表
    for i, step in enumerate(steps):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # 绘制图结构
        node_colors = ['red' if node == start else 'lightblue' for node in G.nodes()]
        nx.draw(G, pos, ax=ax1, with_labels=True, node_color=node_colors,
                node_size=2000, font_size=20, font_weight='bold', arrowsize=20)

        # 高亮当前松弛的边
        if step['relaxed_edge']:
            u, v = step['relaxed_edge']
            nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                                   edge_color='red', width=5, ax=ax1, arrows=True)

        # 添加边权重
        edge_labels = nx.get_edge_attributes(G, 'weight')
        nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=ax1, font_size=16)

        # 绘制距离表
        ax2.axis('tight')
        ax2.axis('off')

        # 创建距离表
        table_data = []
        for node in sorted(graph.keys()):
            distance = step['distances'][node]
            dist_str = "∞" if distance == float('infinity') else str(distance)
            table_data.append([node, dist_str])

        table = ax2.table(cellText=table_data,
                          colLabels=['节点', '距离'],
                          cellLoc='center',
                          loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(20)  # 增大字体
        table.scale(0.6, 2)  # 缩小表格宽度

        # 高亮当前更新的节点
        if step['relaxed_edge']:
            v = step['relaxed_edge'][1]
            for j, node in enumerate(sorted(graph.keys())):
                if node == v:
                    table[(j + 1, 1)].set_facecolor('yellow')

        ax1.set_title(f'步骤 {i + 1}/{len(steps)} - 迭代 {step["iteration"]}', fontsize=18)
        ax2.set_title('节点距离表', fontsize=18)

        plt.tight_layout()
        plt.show()

        # 打印每一步的文字说明
        print(f"\n步骤 {i + 1}/{len(steps)} - 迭代 {step['iteration']}:")
        if step['relaxed_edge']:
            u, v = step['relaxed_edge']
            print(f"  松弛边 ({u}, {v})，权重为 {graph[u][[x[0] for x in graph[u]].index(v)][1]}")
            print(f"  更新节点 {v} 的距离: {step['old_distance']} -> {step['new_distance']}")
            print(f"  节点 {v} 的前驱更新为 {u}")
        else:
            print(f"  完成第 {step['iteration']} 次迭代，没有进一步更新")

        print(f"  当前距离: {step['distances']}")
        print(f"  当前前驱: {step['predecessors']}")


from collections import deque


def spfa2(graph, start):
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


def spfa_with_steps(graph, start):
    """
    SPFA算法（Bellman-Ford的队列优化）实现单源点最短路径，记录每一步的过程
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :param start: 起始顶点
    :return: (最短距离字典, 前驱节点字典, 是否存在负权环, 步骤列表)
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

    # 记录算法执行过程
    steps = []

    # 记录初始状态
    steps.append({
        'distances': distances.copy(),
        'predecessors': predecessors.copy(),
        'queue': list(queue),
        'relaxed_edge': None,
        'iteration': 0
    })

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

                # 记录松弛操作
                steps.append({
                    'distances': distances.copy(),
                    'predecessors': predecessors.copy(),
                    'queue': list(queue),
                    'relaxed_edge': (u, v),
                    'iteration': len(steps)
                })

        if has_negative_cycle:
            break

        # 记录队列中元素处理后的状态
        steps.append({
            'distances': distances.copy(),
            'predecessors': predecessors.copy(),
            'queue': list(queue),
            'relaxed_edge': None,
            'iteration': len(steps)
        })

    return distances, predecessors, has_negative_cycle, steps


def spfa(graph, start):
    """
    SPFA算法（Bellman-Ford的队列优化）实现单源点最短路径
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :param start: 起始顶点
    :return: (最短距离字典, 前驱节点字典, 是否存在负权环)
    """
    distances, predecessors, has_negative_cycle, _ = spfa_with_steps(graph, start)
    return distances, predecessors, has_negative_cycle


def visualize_spfa_static(graph, start):
    """
    静态显示SPFA算法执行过程，每一步绘制一张图片，并打印文字说明
    """
    # 执行SPFA算法并获取所有步骤
    distances, predecessors, has_negative_cycle, steps = spfa_with_steps(graph, start)

    if has_negative_cycle:
        print("图中存在负权环！")
        return

    # 创建图可视化
    G = nx.DiGraph()
    for u in graph:
        for v, weight in graph[u]:
            G.add_edge(u, v, weight=weight)

    # 使用固定布局以保持图的一致性
    pos = {
        'A': (0, 1),
        'B': (1, 1.5),
        'C': (1, 0.5),
        'D': (2, 1),
        'E': (3, 1)
    }

    # 为每个步骤创建单独的图表
    for i, step in enumerate(steps):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # 绘制图结构
        node_colors = []
        for node in G.nodes():
            if node == start:
                node_colors.append('red')  # 起点
            elif node in step['queue']:
                node_colors.append('yellow')  # 队列中的节点
            else:
                node_colors.append('lightblue')  # 其他节点
        nx.draw(G, pos, ax=ax1, with_labels=True, node_color=node_colors,
                node_size=2000, font_size=20, font_weight='bold', arrowsize=20)

        # 高亮当前松弛的边
        if step['relaxed_edge']:
            u, v = step['relaxed_edge']
            nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                                   edge_color='red', width=5, ax=ax1, arrows=True)

        # 添加边权重
        edge_labels = nx.get_edge_attributes(G, 'weight')
        nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=ax1, font_size=16)

        # 绘制距离表和队列信息
        ax2.axis('tight')
        ax2.axis('off')

        # 创建距离表
        table_data = []
        for node in sorted(graph.keys()):
            distance = step['distances'][node]
            dist_str = "∞" if distance == float('infinity') else str(distance)
            table_data.append([node, dist_str])

        # 添加队列信息
        table_data.append(['队列', str(step['queue'])])

        table = ax2.table(cellText=table_data,
                          colLabels=['节点/队列', '值'],
                          cellLoc='center',
                          loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(18)  # 增大字体
        table.scale(0.6, 2)  # 缩小表格宽度

        # 高亮当前更新的节点
        if step['relaxed_edge']:
            v = step['relaxed_edge'][1]
            for j, node in enumerate(sorted(graph.keys())):
                if node == v:
                    table[(j, 1)].set_facecolor('yellow')

        ax1.set_title(f'SPFA步骤 {i + 1}/{len(steps)} - 迭代 {step["iteration"]}', fontsize=18)
        ax2.set_title('节点距离表 & 队列状态', fontsize=18)

        plt.tight_layout()
        plt.show()

        # 打印每一步的文字说明
        print(f"\n步骤 {i + 1}/{len(steps)} - 迭代 {step['iteration']}:")
        if step['relaxed_edge']:
            u, v = step['relaxed_edge']
            old_distance = step['distances'][v] if i > 0 and 'old_distance' in steps[i - 1] else float('infinity')
            print(f"  松弛边 ({u}, {v})，权重为 {graph[u][[x[0] for x in graph[u]].index(v)][1]}")
            print(f"  更新节点 {v} 的距离: {old_distance} -> {step['distances'][v]}")
            print(f"  节点 {v} 的前驱更新为 {u}")
        else:
            print(f"  处理节点，当前队列: {step['queue']}")

        print(f"  当前距离: {step['distances']}")
        print(f"  当前前驱: {step['predecessors']}")
        print(f"  当前队列: {step['queue']}")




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

    # SPFA算法可视化
    print("SPFA算法执行过程:")
    visualize_spfa_static(graph, 'A')

    # Bellman-Ford算法可视化
    # print("Bellman-Ford算法执行过程:")
    # visualize_bellman_ford_static(graph, 'A')

    # 使用修改后的静态可视化函数
    # visualize_bellman_ford_static(graph, 'A')
    # print("Dijkstra算法结果:")
    # d_distances, d_predecessors = dijkstra(graph, start_node)
    # for vertex in graph:
    #     path = get_shortest_path(d_predecessors, start_node, vertex)
    #     print(f"{start_node} -> {vertex}: 距离={d_distances[vertex]}, 路径={path}")

    # print("\nBellman-Ford算法结果:")
    # bf_distances, bf_predecessors, has_neg_cycle = bellman_ford(graph, start_node)
    # if has_neg_cycle:
    #     print("图中存在负权环！")
    # else:
    #     for vertex in graph:
    #         path = get_shortest_path(bf_predecessors, start_node, vertex)
    #         print(f"{start_node} -> {vertex}: 距离={bf_distances[vertex]}, 路径={path}")

    # print("\nSPFA算法结果:")
    # spfa_distances, spfa_predecessors, has_neg_cycle = spfa(graph, start_node)
    # if has_neg_cycle:
    #     print("图中存在负权环！")
    # else:
    #     for vertex in graph:
    #         path = get_shortest_path(spfa_predecessors, start_node, vertex)
    #         print(f"{start_node} -> {vertex}: 距离={spfa_distances[vertex]}, 路径={path}")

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
