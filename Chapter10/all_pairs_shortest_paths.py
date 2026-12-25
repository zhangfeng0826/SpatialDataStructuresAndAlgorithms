


def floyd_warshall(graph):
    """
    Floyd-Warshall算法实现所有结点对最短路径
    :param graph: 邻接矩阵表示的图，graph[i][j]表示i到j的边权，无边为inf，自身为0
    :return: (距离矩阵, 前驱矩阵)
    :思路：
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


def floyd_warshall_with_steps(graph):
    """
    Floyd-Warshall算法实现所有结点对最短路径，记录每一步的过程
    :param graph: 邻接矩阵表示的图，graph[i][j]表示i到j的边权，无边为inf，自身为0
    :return: (距离矩阵, 前驱矩阵, 步骤列表)
    """
    n = len(graph)
    dist = [row[:] for row in graph]  # 距离矩阵副本
    next_node = [[None] * n for _ in range(n)]  # 前驱矩阵

    # 初始化前驱矩阵
    for i in range(n):
        for j in range(n):
            if graph[i][j] != float('inf') and i != j:
                next_node[i][j] = j

    # 记录算法执行过程
    steps = []

    # 记录初始状态
    steps.append({
        'dist': [row[:] for row in dist],
        'next_node': [row[:] for row in next_node],
        'k': -1,
        'i': -1,
        'j': -1,
        'updated': False
    })

    # 动态规划核心
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    old_dist = dist[i][j]
                    dist[i][j] = dist[i][k] + dist[k][j]
                    next_node[i][j] = next_node[i][k]

                    # 只记录更新步骤
                    steps.append({
                        'dist': [row[:] for row in dist],
                        'next_node': [row[:] for row in next_node],
                        'k': k,
                        'i': i,
                        'j': j,
                        'old_dist': old_dist,
                        'new_dist': dist[i][j],
                        'updated': True
                    })

    # 检测负权环
    for i in range(n):
        if dist[i][i] < 0:
            raise ValueError("图中存在负权环")

    return dist, next_node, steps



import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False



def visualize_floyd_warshall_static(graph):
    """
    静态显示Floyd-Warshall算法执行过程，每一步绘制一张图片，并打印文字说明
    """
    # 执行Floyd-Warshall算法并获取所有步骤
    dist, next_node, steps = floyd_warshall_with_steps(graph)

    n = len(graph)

    # 为每个步骤创建单独的图表
    for idx, step in enumerate(steps):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # 绘制距离矩阵热力图
        im = ax1.imshow(step['dist'], cmap='viridis', aspect='auto', vmin=0)
        if step['k'] == -1:
            ax1.set_title(
                f'Floyd-Warshall步骤 {idx + 1}/{len(steps)}\n初始状态',
                fontsize=20)
        else:
            ax1.set_title(
                f'Floyd-Warshall步骤 {idx + 1}/{len(steps)}\n中间节点k={step["k"]}, 更新路径({step["i"]},{step["j"]})',
                fontsize=20)

        # 在矩阵单元格中添加数值 - 增大字体
        for i in range(n):
            for j in range(n):
                text = ax1.text(j, i,
                                f'∞' if step['dist'][i][j] == float('inf') else int(step['dist'][i][j]),
                                ha="center", va="center", color="white", fontsize=18)

        ax1.set_xlabel('目标节点', fontsize=18)
        ax1.set_ylabel('起始节点', fontsize=18)

        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax1)
        cbar.set_label('距离', fontsize=18)

        # 绘制前驱矩阵
        ax2.set_title('前驱矩阵', fontsize=20)

        # 创建前驱矩阵的表格 - 增大字体
        for i in range(n):
            for j in range(n):
                if step['next_node'][i][j] is not None:
                    cell_text = str(step['next_node'][i][j])
                else:
                    cell_text = 'N'

                # 高亮当前更新的单元格
                color = 'lightblue' if (step['updated'] and
                                        step['i'] == i and step['j'] == j) else 'white'

                ax2.text(j + 0.5, n - i - 0.5, cell_text,
                         ha='center', va='center',
                         bbox=dict(boxstyle='round', facecolor=color, alpha=0.8),
                         fontsize=18)

        # 绘制网格
        for i in range(n + 1):
            ax2.axhline(i, color='black', linewidth=0.5)
            ax2.axvline(i, color='black', linewidth=0.5)

        ax2.set_xlim(0, n)
        ax2.set_ylim(0, n)
        ax2.set_xticks(np.arange(0.5, n, 1))
        ax2.set_yticks(np.arange(0.5, n, 1))
        ax2.set_xticklabels([str(i) for i in range(n)], fontsize=18)
        ax2.set_yticklabels([str(n - 1 - i) for i in range(n)], fontsize=18)
        ax2.set_xlabel('目标节点', fontsize=18)
        ax2.set_ylabel('起始节点', fontsize=18)

        plt.tight_layout()
        plt.show()

        # 打印每一步的文字说明 - 增大字体显示
        print(f"\n步骤 {idx + 1}/{len(steps)}:")
        if step['updated']:
            print(f"  更新路径 ({step['i']}, {step['j']}) 通过中间节点 {step['k']}")
            print(f"  距离从 {step['old_dist']} 更新为 {step['new_dist']}")
            print(
                f"  前驱节点从 {step['next_node'][step['i']][step['j']]} 更新为 {step['next_node'][step['i']][step['k']]}")
        else:
            print(f"  初始状态")

        print(f"  当前距离矩阵:")
        for row in step['dist']:
            print(f"    {[f'∞' if x == float('inf') else x for x in row]}")

        print(f"  当前前驱矩阵:")
        for row in step['next_node']:
            print(f"    {[x if x is not None else 'N' for x in row]}")
        print()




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


def johnson_with_steps(graph):
    """
    Johnson算法实现所有结点对最短路径，记录每一步的过程
    :param graph: 邻接表表示的图，{u: [(v, w), ...]}
    :return: 距离字典 {u: {v: distance}}, 步骤列表
    """
    steps = []

    # 添加新节点q到所有节点
    new_graph = {u: graph[u][:] for u in graph}  # 复制原图
    new_graph['q'] = [(v, 0) for v in graph]

    # 记录初始状态
    steps.append({
        'step_type': 'init',
        'new_graph': new_graph,
        'description': '添加新节点q到所有节点，权重为0'
    })

    # 使用Bellman-Ford计算h(v)
    h = {v: 0 for v in new_graph}

    # Bellman-Ford算法执行过程
    for iteration in range(len(new_graph) - 1):
        updated = False
        for u in new_graph:
            for v, w in new_graph[u]:
                if h[u] + w < h[v]:
                    old_h = h[v]
                    h[v] = h[u] + w
                    updated = True
                    steps.append({
                        'step_type': 'bellman_ford_update',
                        'u': u,
                        'v': v,
                        'old_h': old_h,
                        'new_h': h[v],
                        'iteration': iteration,
                        'description': f'更新节点 {v} 的势函数: h({v}) 从 {old_h} 更新为 {h[v]}'
                    })
        if not updated:
            steps.append({
                'step_type': 'bellman_ford_converged',
                'iteration': iteration,
                'description': f'第 {iteration} 次迭代后算法收敛'
            })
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
            new_weight = w + h[u] - h[v]
            reweighted_graph[u].append((v, new_weight))

    steps.append({
        'step_type': 'reweighting',
        'reweighted_graph': reweighted_graph,
        'h': h,
        'description': '完成图的重新赋权，所有边权重更新为 w + h(u) - h(v)'
    })

    # 对每个节点运行Dijkstra
    distances = {}
    for u in graph:
        dist = {v: float('inf') for v in graph}
        dist[u] = 0
        visited = set()
        heap = [(0, u)]

        while heap:
            current_dist, current = heapq.heappop(heap)
            if current in visited:
                continue
            visited.add(current)

            for neighbor, weight in reweighted_graph[current]:
                if neighbor not in visited:
                    new_dist = dist[current] + weight
                    if new_dist < dist[neighbor]:
                        old_dist = dist[neighbor]
                        dist[neighbor] = new_dist
                        heapq.heappush(heap, (dist[neighbor], neighbor))
                        steps.append({
                            'step_type': 'dijkstra_update',
                            'source': u,
                            'current': current,
                            'neighbor': neighbor,
                            'old_dist': old_dist,
                            'new_dist': dist[neighbor],
                            'description': f'从 {u} 到 {neighbor} 的距离更新: {old_dist} -> {dist[neighbor]}'
                        })

        # 恢复原始距离
        original_dist = {v: dist[v] + h[v] - h[u] for v in dist}
        distances[u] = original_dist
        steps.append({
            'step_type': 'dijkstra_complete',
            'source': u,
            'distances': original_dist,
            'description': f'完成从 {u} 出发的最短路径计算'
        })

    return distances, steps


def visualize_johnson_static(graph):
    """
    静态显示Johnson算法执行过程，每一步绘制一张图片，并打印文字说明
    """
    distances, steps = johnson_with_steps(graph)

    # 创建图可视化
    import matplotlib.pyplot as plt
    import networkx as nx

    G = nx.DiGraph()
    for u in graph:
        for v, w in graph[u]:
            G.add_edge(u, v, weight=w)

    pos = nx.spring_layout(G)

    # 为每个步骤创建单独的图表
    for idx, step in enumerate(steps):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # 绘制图结构
        node_colors = ['lightblue' for node in G.nodes()]
        nx.draw(G, pos, ax=ax1, with_labels=True, node_color=node_colors,
                node_size=2000, font_size=20, font_weight='bold', arrowsize=20)

        # 添加边权重
        edge_labels = nx.get_edge_attributes(G, 'weight')
        nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=ax1, font_size=18)

        # 绘制距离矩阵或相关信息
        ax2.axis('tight')
        ax2.axis('off')

        # 根据步骤类型显示不同信息
        if step['step_type'] == 'init':
            ax2.text(0.5, 0.8, 'Johnson算法初始化', fontsize=20, ha='center', transform=ax2.transAxes)
            ax2.text(0.5, 0.6, '添加新节点q到所有节点', fontsize=18, ha='center', transform=ax2.transAxes)
        elif step['step_type'] == 'bellman_ford_update':
            ax2.text(0.5, 0.8, f'Bellman-Ford更新', fontsize=20, ha='center', transform=ax2.transAxes)
            ax2.text(0.5, 0.6, f'更新节点 {step["v"]}: h({step["v"]}) = {step["old_h"]} -> {step["new_h"]}',
                     fontsize=18, ha='center', transform=ax2.transAxes)
        elif step['step_type'] == 'bellman_ford_converged':
            ax2.text(0.5, 0.8, 'Bellman-Ford算法收敛', fontsize=20, ha='center', transform=ax2.transAxes)
            ax2.text(0.5, 0.6, f'第 {step["iteration"]} 次迭代后完成', fontsize=18, ha='center',
                     transform=ax2.transAxes)
        elif step['step_type'] == 'reweighting':
            ax2.text(0.5, 0.9, '图重新赋权', fontsize=20, ha='center', transform=ax2.transAxes)
            ax2.text(0.5, 0.7, '权重更新为: w + h(u) - h(v)', fontsize=18, ha='center', transform=ax2.transAxes)
        elif step['step_type'] == 'dijkstra_update':
            ax2.text(0.5, 0.8, f'Dijkstra更新', fontsize=20, ha='center', transform=ax2.transAxes)
            ax2.text(0.5, 0.6, f'从 {step["source"]} 到 {step["neighbor"]}: {step["old_dist"]} -> {step["new_dist"]}',
                     fontsize=18, ha='center', transform=ax2.transAxes)
        elif step['step_type'] == 'dijkstra_complete':
            ax2.text(0.5, 0.8, f'Dijkstra完成: 从 {step["source"]}', fontsize=20, ha='center', transform=ax2.transAxes)
            ax2.text(0.5, 0.6, '最短路径计算完成', fontsize=18, ha='center', transform=ax2.transAxes)

        ax1.set_title(f'Johnson算法步骤 {idx + 1}/{len(steps)}', fontsize=20)
        ax2.set_title('算法状态', fontsize=20)

        plt.tight_layout()
        plt.show()

        # 打印每一步的文字说明
        print(f"\n步骤 {idx + 1}/{len(steps)}:")
        print(f"  {step['description']}")
        if 'distances' in step:
            print(f"  当前距离: {step['distances']}")
        print()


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
    # print("Floyd-Warshall算法执行过程:")
    # visualize_floyd_warshall_static(graph_matrix)
    #
    print("Johnson算法执行过程:")
    visualize_johnson_static(graph_dict)
    # print("Floyd-Warshall算法结果:")
    # try:
    #     dist, next_node = floyd_warshall(graph_matrix)
    #     for i in range(len(dist)):
    #         for j in range(len(dist)):
    #             if i != j and dist[i][j] != INF:
    #                 print(f"{i}->{j}: 距离={dist[i][j]}, 路径={reconstruct_path(i, j, next_node)}")
    # except ValueError as e:
    #     print(e)
    #
    # print("\nJohnson算法结果:")
    # try:
    #     johnson_dist = johnson(graph_dict)
    #     for u in johnson_dist:
    #         for v in johnson_dist[u]:
    #             print(f"{u}->{v}: 距离={johnson_dist[u][v]}")
    # except ValueError as e:
    #     print(e)
    #
    # print("\n重复Dijkstra算法结果:")
    # dijkstra_dist = repeated_dijkstra(graph_dict)
    # for u in dijkstra_dist:
    #     for v in dijkstra_dist[u]:
    #         print(f"{u}->{v}: 距离={dijkstra_dist[u][v]}")