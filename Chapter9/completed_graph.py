from collections import defaultdict


def build_complete_graph(n):
    """生成无向完全图的邻接矩阵"""
    matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):  # 避免重复和自环
            matrix[i][j] = 1
            matrix[j][i] = 1  # 无向图对称
    return matrix

# 示例：K₃的邻接矩阵
# print(build_complete_graph(3))
# 输出
# [
#   [0, 1, 1],
#   [1, 0, 1],
#   [1, 1, 0]
# ]


def build_directed_complete_graph(n):
    """生成有向完全图的邻接表"""
    graph = defaultdict(list)
    for u in range(n):
        for v in range(n):
            if u != v:  # 排除自环
                graph[u].append(v)
    return graph

# 示例：3个顶点的有向完全图
# print(build_directed_complete_graph(3))
# 输出
# {
#   0: [1, 2],
#   1: [0, 2],
#   2: [0, 1]
# }