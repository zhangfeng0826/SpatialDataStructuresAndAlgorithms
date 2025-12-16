"""
在 Python 中实现图的邻接表数据结构时，
通常会使用字典（dict）或列表（list）来存储每个顶点的邻居及其权重（如果是带权图）。
邻接表适合表示稀疏图，因为它只存储实际存在的边，空间复杂度为
O(V+E)，比邻接矩阵的 O(V2)更高效。
"""

from collections import defaultdict


class Graph:
    """
    使用字典存储邻接表
    """
    def __init__(self, directed=False, weighted=False):
        """

        初始化邻接表
        :param directed: 是否为有向图（默认False）
        :param weighted: 是否为带权图（默认False）
        """
        self.graph = defaultdict(dict)  # 格式：{u: {v: weight}}
        self.directed = directed
        self.weighted = weighted

    def add_edge(self, u, v, weight=1):
        """添加边（默认权重为1，无权图可忽略weight）"""
        self.graph[u][v] = weight
        if not self.directed:  # 如果是无向图，双向添加
            self.graph[v][u] = weight

    def remove_edge(self, u, v):
        """删除边"""
        if v in self.graph[u]:
            del self.graph[u][v]
        if not self.directed and u in self.graph[v]:
            del self.graph[v][u]

    def is_adjacent(self, u, v):
        """判断边是否存在"""
        return v in self.graph[u]

    def get_neighbors(self, u):
        """获取顶点u的所有邻居"""
        return self.graph[u].keys()

    def get_weight(self, u, v):
        """获取边的权重（仅带权图可用）"""
        if not self.weighted:
            raise ValueError("无权图不支持权重查询")
        return self.graph[u].get(v, None)

    def print_adj_list(self):
        """打印邻接表"""
        for u in self.graph:
            print(f"{u}: ", end="")
            for v, weight in self.graph[u].items():
                if self.weighted:
                    print(f"({v}, {weight})", end=" ")
                else:
                    print(v, end=" ")
            print()

class ListGraph:
    """
    使用列表存储邻接表（更紧凑）
    """
    def __init__(self, vertices, directed=False, weighted=False):
        self.V = vertices
        self.directed = directed
        self.weighted = weighted
        self.graph = [[] for _ in range(vertices)]  # 格式：[[(v, weight), ...], ...]

    def add_edge(self, u, v, weight=1):
        self.graph[u].append((v, weight))
        if not self.directed:
            self.graph[v].append((u, weight))

    def print_adj_list(self):
        for u in range(self.V):
            print(f"{u}: ", end="")
            for (v, weight) in self.graph[u]:
                if self.weighted:
                    print(f"({v}, {weight})", end=" ")
                else:
                    print(v, end=" ")
            print()


class SparseGraph:
    """
    稀疏图结构
    """
    def __init__(self, directed=False):
        self.graph = defaultdict(list)  # 邻接表格式：{u: [v1, v2, ...]}
        self.directed = directed

    def add_edge(self, u, v):
        """添加边（无权图）"""
        self.graph[u].append(v)
        if not self.directed:  # 无向图需双向添加
            self.graph[v].append(u)

    def print_graph(self):
        for u in self.graph:
            print(f"{u} -> {self.graph[u]}")

# 示例：构建一个稀疏图（5个顶点，4条边）
# g = SparseGraph(directed=False)
# g.add_edge(0, 1)
# g.add_edge(1, 2)
# g.add_edge(2, 3)
# g.add_edge(3, 4)
# g.print_graph()
# 输出
# 0 -> [1]
# 1 -> [0, 2]
# 2 -> [1, 3]
# 3 -> [2, 4]
# 4 -> [3]

if __name__ == "__main__":
    # 无向无权图
    g = Graph(directed=False, weighted=False)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 0)
    g.print_adj_list()

    # 有向带权图
    g = Graph(directed=True, weighted=True)
    g.add_edge(0, 1, 5)
    g.add_edge(1, 2, 3)
    g.add_edge(2, 0, 7)
    g.print_adj_list()