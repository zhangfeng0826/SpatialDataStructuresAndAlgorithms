import heapq


def prim_mst(graph):
    """
    Prim算法实现最小生成树
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :return: 最小生成树的边列表 [(顶点1, 顶点2, 权值), ...]
    """
    if not graph:
        return []

    # 选择一个起始顶点，next() 返回迭代器的下一个项目。
    # next() 函数要和生成迭代器的 iter() 函数一起使用。
    start_vertex = next(iter(graph))

    # 初始化
    mst_edges = []
    visited = {start_vertex}
    edges = [
        (weight, start_vertex, neighbor)
        for neighbor, weight in graph[start_vertex]
    ]
    # heapq.heapfy()是以线性时间将一个列表转化为小根堆
    # 堆就是用数组表示的二叉树，分为大根堆和小根堆，大根堆为堆顶元素最大的堆，小根堆为堆顶元素最小的堆
    # edges的每个元素是一个三元组，元组从第一个元素开始，逐个元素进行比较，直到找到不相等的元素或所有元素都相等。比较的结果取决于操作符，如大于、小于或等于
    # 因此，在edges中，应该就是按照weight进行比较
    heapq.heapify(edges)

    while edges:
        weight, u, v = heapq.heappop(edges) #heapq.heappop()是从堆中弹出并返回最小的值
        if v not in visited:
            visited.add(v)
            mst_edges.append((u, v, weight))

            # 将新顶点的边加入堆
            for neighbor, weight in graph[v]:
                if neighbor not in visited:
                    heapq.heappush(edges, (weight, v, neighbor))

    return mst_edges


class UnionFind:
    """并查集数据结构，用于Kruskal算法"""

    def __init__(self, size):
        self.parent = list(range(size))
        # rank 数组记录每个根节点的 “秩”（可近似理解为树的深度或高度），在合并两棵树时，通过比较它们的 rank 来决定如何合并
        # 总是将 rank 较小的树合并到 rank 较大的树下。
        # 如果两棵树的 rank 相同，则合并后新的树的 rank 加 1。
        # 这样做的目的是避免树退化成链状结构，从而保证后续查找操作（Find）的时间复杂度接近常数级（即路径压缩后的近乎 O(1)）。
        self.rank = [0] * size # 初始化每个节点的秩为 0

    # 递归或迭代找到根节点（代表集合标识符），同时进行路径压缩优化。
    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    # 将两个集合合并，按秩（或随机）优化以避免树过高。
    def union(self, x, y):
        x_root = self.find(x)
        y_root = self.find(y)

        # 如果 False，说明 u 和 v 不在同一集合
        if x_root == y_root:  # 已经在同一集合，无需合并
            return False

        # 按秩合并
        if self.rank[x_root] < self.rank[y_root]:
            self.parent[x_root] = y_root # 将 x_root 合并到 y_root 下
        else:
            self.parent[y_root] = x_root  # 将 y_root 合并到 x_root 下
            if self.rank[x_root] == self.rank[y_root]:
                self.rank[x_root] += 1 # 两树秩相同时，合并后秩 +1
        return True


def kruskal_mst(graph):
    """
    Kruskal算法实现最小生成树
    :param graph: 图的邻接表表示，格式为 {顶点: [(相邻顶点, 权值), ...]}
    :return: 最小生成树的边列表 [(顶点1, 顶点2, 权值), ...]
    """
    if not graph:
        return []

    # 收集所有边并按照权重排序
    edges = []
    vertex_index = {v: i for i, v in enumerate(graph.keys())}

    for u in graph:
        for v, weight in graph[u]:
            edges.append((weight, u, v))

    edges.sort()

    # 初始化并查集
    uf = UnionFind(len(graph))
    mst_edges = []

    for weight, u, v in edges:
        if uf.union(vertex_index[u], vertex_index[v]): # 如果不形成环
            mst_edges.append((u, v, weight))
            if len(mst_edges) == len(graph) - 1: #如果到了V-1条边，就跳出
                break

    return mst_edges


if __name__ == '__main__':
    # 定义图的邻接表表示 (无向带权图)
    graph = {
        'E': [('B', 45), ('D', 42)],
        'A': [('B', 60), ('C', 50)],
        'B': [('A', 60), ('D', 52), ('E', 45)],
        'C': [('A', 50), ('D', 65), ('F', 40)],
        'D': [('B', 52), ('C', 65), ('E', 42), ('G', 30), ('F', 50)],
        'F': [('C', 40), ('D', 50), ('G', 70)],
        'G': [('D', 30), ('F', 70)]
    }

    print("Prim算法得到的最小生成树边:")
    prim_edges = prim_mst(graph)
    for edge in prim_edges:
        print(f"{edge[0]} - {edge[1]} : {edge[2]}")

    print("\nKruskal算法得到的最小生成树边:")
    kruskal_edges = kruskal_mst(graph)
    for edge in kruskal_edges:
        print(f"{edge[0]} - {edge[1]} : {edge[2]}")

# 输出
# Prim算法得到的最小生成树边:
# A - B : 2
# B - C : 3
# B - E : 5
# A - D : 6
#
# Kruskal算法得到的最小生成树边:
# A - B : 2
# B - C : 3
# B - E : 5
# A - D : 6