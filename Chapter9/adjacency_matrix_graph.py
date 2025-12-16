"""
图的邻接矩阵数据结构
"""

class Graph:
    """
    带权有向图
    """
    def __init__(self, vertices, directed=True, weighted=True):
        """
        初始化邻接矩阵
        :param vertices: 顶点数量
        :param directed: 是否为有向图（默认True）
        :param weighted: 是否为带权图（默认True），本例中默认为带权图
        """
        self.V = vertices
        self.directed = directed
        self.weighted = weighted
        # 初始化矩阵：无权图用0/1，带权图用0/INF
        self.INF = float('inf')
        self.matrix = [[self.INF] * self.V for _ in range(self.V)]
        for i in range(self.V):
            self.matrix[i][i] = 0  # 对角线设为0（自环边需特殊处理）

    def add_edge(self, u, v, weight=1):
        """添加边（默认权重为1，无权图可忽略weight）"""
        self.matrix[u][v] = weight
        if not self.directed:  # 无向图需对称设置
            self.matrix[v][u] = weight

    def remove_edge(self, u, v):
        """删除边"""
        self.matrix[u][v] = self.INF
        if not self.directed:
            self.matrix[v][u] = self.INF

    def is_adjacent(self, u, v):
        """判断边是否存在"""
        return self.matrix[u][v] != self.INF

    def print_matrix(self):
        """打印邻接矩阵"""
        for row in self.matrix:
            print(" ".join(str(x) if x != self.INF else "INF" for x in row))



class SymmetricGraph:
    """
    对于无向图，邻接矩阵是对称的，可以只存储一半以节省空间：
    """
    def __init__(self, vertices):
        self.V = vertices
        self.INF = float('inf')
        # 只存储上三角部分（包括对角线）,入下面的矩阵存储为一维数组[0, 1, 2, 3, 4, 5]
        # 0 1 2
        # 1 3 4
        # 2 4 5
        self.matrix = [self.INF] * (self.V * (self.V + 1) // 2)

    def _index(self, u, v):
        """将(u,v)映射到一维数组的索引（u <= v）"""
        if u > v:
            u, v = v, u  # 确保u <= v
        return u * self.V + v - (u * (u + 1)) // 2

    def add_edge(self, u, v, weight=1):
        idx = self._index(u, v)
        self.matrix[idx] = weight

    def get_edge(self, u, v):
        return self.matrix[self._index(u, v)]

if __name__ == '__main__':
    g = Graph(4, directed=True, weighted=True)
    g.add_edge(0, 1, 5)
    g.add_edge(1, 2, 3)
    g.add_edge(2, 3, 7)
    g.print_matrix()