"""
CSR 压缩稀疏行的构建、邻居查询、反向 CSC 与弧状态最短路
对应教材 9.3.4 节（程序 9-4）与 9.4.3 节（程序 9-7）

说明：
1. CSR 用三个连续数组表达图：row_ptr（长度 V+1 的行指针）、col_idx（弧的列号）、
   values（弧权）。构建分两步：先把路段按 oneway 标志展开为有向弧并转成整数下标，
   再按 (行号, 列号) 排序使行内列号非降，最后对每行弧数做前缀和得 row_ptr，并用
   row_ptr[:-1] 的副本作为写指针单遍压实。行内有序的意义在于两点：邻接结点由切片
   [row_ptr[i], row_ptr[i+1]) 直接读出 O(deg)；判边可在切片上二分 O(log deg)，不必
   扫全行。若省去排序，二分判边会把实实在在的边判成"无边"。
2. 反向 CSC 只需按正向 CSR 的行扫描一次：弧 i→j 在反向图中成为 j→i，故把它追加到
   j 号桶即可，再排序、前缀和、压实，复杂度 O(V+m)。用途是"反向最短路"（求各点到
   某出口的距离），它必须满足 d_正向(u,v)=d_反向(v,u)，本文件用全部点对做对拍。
3. 封路（删弧）只需在松弛时跳过指定路段；禁转是"结点×入弧"的约束，不能只以当前
   结点为状态：单流向结点会为"已走过的入路段"丢失信息，于是要么误放行禁转、要么
   误禁行合法绕行。把状态升为 (当前结点, 入路段) 后按式 (9-9) 递推，状态数最多
   V+m，代价仍是对数级的。本文件自检：CSR 与邻接表逐点一致、反向最短路与正向
   对拍一致、封路后路径绕行且距离不减、禁转后路径不再经过该转向。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import heapq
import os
import time
from bisect import bisect_left

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 教材程序 9-7 的六路口示例路网：(路段号, 起点, 终点, 长度 m, 限速 km/h, 是否单行)
NODES = ['J01', 'J02', 'J03', 'J04', 'J05', 'J06']
ROADS = [
    ('R1', 'J01', 'J02', 300, 30, False),
    ('R2', 'J01', 'J03', 600, 45, False),
    ('R3', 'J02', 'J03', 200, 20, True),
    ('R4', 'J03', 'J04', 400, 36, False),
    ('R5', 'J02', 'J05', 600, 40, False),
    ('R6', 'J05', 'J04', 250, 25, True),
    ('R7', 'J04', 'J06', 420, 35, False),
    ('R8', 'J03', 'J05', 400, 32, False),
]

# 出图用的示意坐标（单位 km），仅影响画法，不参与计算
POS = {'J01': (0.5, 6.4), 'J02': (2.6, 7.0), 'J03': (3.4, 4.2),
       'J04': (6.6, 4.6), 'J05': (4.2, 1.6), 'J06': (9.2, 5.2)}


class CSRGraph:
    """
    正向/反向 CSR 图（三数组只读结构）

    实现思路：外部稳定 ID 通过 index 字典映射为连续整数下标，图的全部信息落在
             row_ptr / col_idx / values 三个数组里；弧的附加属性（路段号）另存
             一条并列数组，保住"可计算图"与业务要素的对应关系。
    """

    def __init__(self, labels, row_ptr, col_idx, values, arc_road):
        self.labels = list(labels)                     # 下标 -> 外部 ID
        self.index = {v: i for i, v in enumerate(self.labels)}  # 外部 ID -> 下标
        self.row_ptr = row_ptr                          # 行指针，长度 V+1
        self.col_idx = col_idx                          # 弧的列号（行内非降）
        self.values = values                            # 弧权（通行时间 s）
        self.arc_road = arc_road                        # 弧所属路段号

    def n_arcs(self):
        """
        弧数 m
        :return: len(col_idx)
        """
        return len(self.col_idx)

    def degree(self, u):
        """
        按式 (9-6) 读出出度
        :param u: 结点 ID
        :return: 出度
        """
        i = self.index[u]
        return self.row_ptr[i + 1] - self.row_ptr[i]

    def neighbors(self, u):
        """
        遍历出边：一次切片即得全部邻居，无需扫描整行
        :param u: 结点 ID
        :return: [(邻居 ID, 权值), ...]，按列号升序
        """
        i = self.index[u]
        return [(self.labels[j], self.values[k])
                for k, j in enumerate(self.col_idx[self.row_ptr[i]:self.row_ptr[i + 1]],
                                      start=self.row_ptr[i])]

    def has_edge(self, u, v):
        """
        判边：在行切片上二分，O(log deg)
        :param u: 起点 ID
        :param v: 终点 ID
        :return: True 表示存在弧 u->v
        """
        i, j = self.index[u], self.index[v]
        a, b = self.row_ptr[i], self.row_ptr[i + 1]
        k = bisect_left(self.col_idx, j, a, b)
        return k < b and self.col_idx[k] == j

    def validate(self):
        """
        校验 CSR 的五项结构不变量

        实现思路：依次检查 row_ptr 长度、首项为 0、单调非降、末项等于弧数、每行
                 列号非降（二分判边的前提），任一项不满足即记入问题列表。
        功能：构建期强校验，返回问题列表（空表示结构正确）
        :return: 问题描述列表
        """
        problems = []
        if len(self.row_ptr) != len(self.labels) + 1:
            problems.append('row_ptr 长度应为 V+1')
        if self.row_ptr[0] != 0:
            problems.append('row_ptr[0] 应为 0')
        if any(self.row_ptr[i] > self.row_ptr[i + 1] for i in range(len(self.labels))):
            problems.append('row_ptr 非单调非降')
        if self.row_ptr[-1] != len(self.col_idx):
            problems.append('row_ptr[V] 应等于弧数 m')
        for i in range(len(self.labels)):
            seg = self.col_idx[self.row_ptr[i]:self.row_ptr[i + 1]]
            if any(seg[k] > seg[k + 1] for k in range(len(seg) - 1)):
                problems.append(f'第 {i} 行（{self.labels[i]}）列号未排序')
        return problems


def build_csr(labels, roads):
    """
    由路段表构建正向 CSR（教材程序 9-4 的建图过程，附加单行线与路段属性）

    实现思路：(1) 建立 ID→下标映射；(2) 按 oneway 标志把每条路段展开为一条或两条
             有向弧，通行时间 t = 长度 / (限速/3.6)；(3) 每行按列号排序，保证行内
             有序；(4) 对行弧数做前缀和得 row_ptr，再以 row_ptr[:-1] 为写指针单遍
             压实 col_idx / values / arc_road。
    功能：把路网要素表打包为 CSR 三数组
    :param labels: 结点 ID 列表，下标即 CSR 行号
    :param roads: [(路段号, 起点, 终点, 长度 m, 限速 km/h, 是否单行), ...]
    :return: CSRGraph 实例
    """
    n = len(labels)
    index = {v: i for i, v in enumerate(labels)}
    buckets = [[] for _ in range(n)]
    for e_no, (rid, u, v, length_m, speed_kmh, oneway) in enumerate(roads):
        t = length_m / (speed_kmh / 3.6)  # 通行时间（秒）
        buckets[index[u]].append((index[v], t, rid))
        if not oneway:
            buckets[index[v]].append((index[u], t, rid))  # 双行线路段生成反向弧
    row_ptr = [0] * (n + 1)
    col_idx, values, arc_road = [], [], []
    for i in range(n):
        buckets[i].sort(key=lambda r: r[0])  # 行内按列号排序，供二分判边
        for j, t, rid in buckets[i]:
            col_idx.append(j)
            values.append(t)
            arc_road.append(rid)
        row_ptr[i + 1] = len(col_idx)
    return CSRGraph(labels, row_ptr, col_idx, values, arc_road)


def build_csc(csr):
    """
    由正向 CSR 构造反向 CSC（教材程序 9-7 的 build_csc）

    实现思路：正向弧 i→j 在反向图中是 j→i，故把 (i, 权, 路段号) 追加到 j 号桶；
             再逐桶排序、前缀和、压实，即得反向图的三数组，复杂度 O(V+m)。
    功能：构造反向右向图（用于"各点到某出口"的最短路）
    :param csr: 正向 CSRGraph
    :return: 反向 CSRGraph（其行即原图的入边集）
    """
    n = len(csr.labels)
    buckets = [[] for _ in range(n)]
    for i in range(n):
        for k in range(csr.row_ptr[i], csr.row_ptr[i + 1]):
            buckets[csr.col_idx[k]].append((i, csr.values[k], csr.arc_road[k]))
    row_ptr = [0] * (n + 1)
    col_idx, values, arc_road = [], [], []
    for j in range(n):
        buckets[j].sort(key=lambda r: r[0])
        for i, t, rid in buckets[j]:
            col_idx.append(i)
            values.append(t)
            arc_road.append(rid)
        row_ptr[j + 1] = len(col_idx)
    return CSRGraph(csr.labels, row_ptr, col_idx, values, arc_road)


def build_adjacency(roads):
    """
    由路段表构建字典式邻接表，作为 CSR 查询的对照实现

    实现思路：与建 CSR 相同的弧展开规则，但直接以 dict of list 存储，不做排序与
             压实，便于逐点对拍。
    功能：给出邻接表表示
    :param roads: 路段表
    :return: {结点: [(邻居, 通行时间, 路段号), ...]}
    """
    adj = {v: [] for v in NODES}
    for rid, u, v, length_m, speed_kmh, oneway in roads:
        t = length_m / (speed_kmh / 3.6)
        adj[u].append((v, t, rid))
        if not oneway:
            adj[v].append((u, t, rid))
    return adj


def dijkstra_node_state(csr, src, dst, blocked=()):
    """
    结点状态 Dijkstra（不能表达禁转，用作对照与 CSC 对拍）

    实现思路：距离表以"结点"为键，堆中存 (距离, 结点下标)；弹出时若已过时则跳过，
             否则松弛全部出弧。该实现能把封路（删弧）处理正确，但对禁转无能为力，
             因为同一结点只会保留一条最优记录，入路段信息在合并时被丢掉。
    功能：求 src 到 dst 的最短路（仅支持封路）
    :param csr: CSRGraph
    :param src: 起点 ID
    :param dst: 终点 ID
    :param blocked: 禁行路段号集合
    :return: (距离, 路段序列, 结点序列)，不可达时 (None, [], [])
    """
    blocked = set(blocked)
    s, t = csr.index[src], csr.index[dst]
    dist = {s: 0.0}
    prev = {}
    heap = [(0.0, s)]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist.get(i, float('inf')):
            continue
        if i == t:
            roads, nodes = [], [csr.labels[t]]
            while i in prev:
                p, rid = prev[i]
                roads.append(rid)
                nodes.append(csr.labels[p])
                i = p
            return d, list(reversed(roads)), list(reversed(nodes))
        for k in range(csr.row_ptr[i], csr.row_ptr[i + 1]):
            if csr.arc_road[k] in blocked:
                continue
            j = csr.col_idx[k]
            nd = d + csr.values[k]
            if nd < dist.get(j, float('inf')):
                dist[j] = nd
                prev[j] = (i, csr.arc_road[k])
                heapq.heappush(heap, (nd, j))
    return None, [], []


def dijkstra_arc_state(csr, src, dst, blocked=(), forbidden=()):
    """
    弧状态 Dijkstra：状态为 (当前结点, 入路段)，可正确处理禁转（教材程序 9-7）

    实现思路：把每个"结点×入弧"作为状态，初值为 (src, None)。松弛时先按封路跳过
             禁行弧，再按 (入路段, 路口, 出路段) ∈ 禁转集 过滤；式 (9-9) 的递推
             在状态图上仍是 Dijkstra，因为通行时间非负。状态数 ≤ V+m，故复杂度
             O((V+m)log(V+m))。回溯时按 prev 记录的 (前驱结点, 前驱入弧, 用过的弧)
             还原路径，其中入弧信息正是判转所需。
    功能：在封路 + 禁转约束下求最短路
    :param csr: CSRGraph
    :param src: 起点 ID
    :param dst: 终点 ID
    :param blocked: 禁行路段号集合
    :param forbidden: 禁转三元组 {(入路段, 路口, 出路段), ...}
    :return: (距离, 路段序列, 结点序列)，不可达时 (None, [], [])
    """
    blocked = set(blocked)
    forbidden = set(forbidden)
    s, t = csr.index[src], csr.index[dst]
    dist = {(s, None): 0.0}
    prev = {}
    heap = [(0.0, s, None)]
    while heap:
        d, i, in_road = heapq.heappop(heap)
        if d > dist.get((i, in_road), float('inf')):
            continue
        if i == t:
            roads, nodes = [], [csr.labels[t]]
            cur = (i, in_road)
            while cur in prev:
                p_i, p_in, rid = prev[cur]
                roads.append(rid)
                nodes.append(csr.labels[p_i])
                cur = (p_i, p_in)
            return d, list(reversed(roads)), list(reversed(nodes))
        for k in range(csr.row_ptr[i], csr.row_ptr[i + 1]):
            rid = csr.arc_road[k]
            if rid in blocked:
                continue  # 封路：删弧
            if in_road is not None and (in_road, csr.labels[i], rid) in forbidden:
                continue  # 禁转：结点×入弧→出弧 的状态过滤
            j = csr.col_idx[k]
            state = (j, rid)
            nd = d + csr.values[k]
            if nd < dist.get(state, float('inf')):
                dist[state] = nd
                prev[state] = (i, in_road, rid)
                heapq.heappush(heap, (nd, j, rid))
    return None, [], []


def all_pairs(csr):
    """
    全点对最短距离矩阵（结点状态 Dijkstra，禁止封路与禁转）

    实现思路：对每个起点跑一次结点状态 Dijkstra，不可达记 inf；只用于小算例对拍。
    功能：给出 dist[i][j] 形式的距离矩阵
    :param csr: CSRGraph
    :return: (V×V 的 numpy 数组, 下标->ID 的 labels)
    """
    n = len(csr.labels)
    D = np.full((n, n), np.inf)
    for i, u in enumerate(csr.labels):
        for j, v in enumerate(csr.labels):
            if i == j:
                D[i, j] = 0.0
                continue
            d, _, _ = dijkstra_node_state(csr, u, v)
            if d is not None:
                D[i, j] = d
    return D


def path_has_turn(path_roads, path_nodes, turn):
    """
    判断路径是否经过指定转向

    实现思路：转向由 (入路段, 路口, 出路段) 唯一确定，故沿路段序列滑动，取两相邻
             路段之间的中间结点作为路口，与给定三元组比较即可。
    功能：禁转约束的自检工具
    :param path_roads: 路段号序列
    :param path_nodes: 结点序列（比路段多一个）
    :param turn: (入路段, 路口, 出路段)
    :return: True 表示路径经过该转向
    """
    for a, b, mid in zip(path_roads, path_roads[1:], path_nodes[1:-1]):
        if (a, mid, b) == turn:
            return True
    return False


def draw_csr_strips(ax, csr):
    """
    绘制 CSR 三数组的条带示意（indptr 边界 + indices + values）

    实现思路：横轴为弧下标 0..m-1，用四条横带分别表示"行归属"（由 row_ptr 划分）、
             col_idx、values 与路段号；行归属带按结点着色，并在每个 row_ptr 边界
             画竖虚线、标注 row_ptr 的值，从而把"三数组如何拼成行"讲清楚。
    功能：左图内容
    :param ax: 坐标轴
    :param csr: CSRGraph
    :return: 无
    """
    n, m = len(csr.labels), csr.n_arcs()
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, max(n, 2)))
    ax.set_xlim(-0.7, m + 0.7)
    ax.set_ylim(-0.75, 4.5)
    ax.axis('off')

    for i in range(n):
        a, b = csr.row_ptr[i], csr.row_ptr[i + 1]
        ax.add_patch(Rectangle((a - 0.5, 2.95), b - a, 0.9, fc=colors[i], alpha=0.55,
                               ec='k', lw=0.6))
        ax.text((a + b - 1) / 2, 3.4, csr.labels[i], ha='center', va='center', fontsize=8)
        # row_ptr 边界与取值（indptr 数组即这些边界值）
        ax.plot([a - 0.5, a - 0.5], [-0.5, 4.05], color='#636363', lw=0.7, ls='--')
        ax.text(a - 0.5, 4.16, f'{a}', ha='center', va='bottom', fontsize=7.5, color='#252525')
    ax.plot([m - 0.5, m - 0.5], [-0.5, 4.05], color='#636363', lw=0.7, ls='--')
    ax.text(m - 0.5, 4.16, f'{csr.row_ptr[-1]}', ha='center', va='bottom', fontsize=7.5)
    ax.text(m / 2 - 0.5, -0.68, '竖虚线处的数字为 row_ptr[0..V]：第 i 行的弧区间是 '
            '[row_ptr[i], row_ptr[i+1])', ha='center', va='center', fontsize=8)

    for k in range(m):
        for y0, txt, fc in ((1.95, str(csr.col_idx[k]), '#f0f0f0'),
                            (0.95, f'{csr.values[k]:.1f}', '#e5f5e0'),
                            (-0.05, csr.arc_road[k], '#deebf7')):
            ax.add_patch(Rectangle((k - 0.45, y0), 0.9, 0.9, fc=fc, ec='#bdbdbd', lw=0.6))
            ax.text(k, y0 + 0.45, txt, ha='center', va='center',
                    fontsize=7 if y0 > 1.5 else 6.5)

    ax.text(-0.85, 2.4, 'col_idx\n(indices)', ha='right', va='center', fontsize=8)
    ax.text(-0.85, 1.4, 'values\n(时间/s)', ha='right', va='center', fontsize=8)
    ax.text(-0.85, 0.4, 'arc_road', ha='right', va='center', fontsize=8)
    ax.text(-0.85, 3.4, '行i', ha='right', va='center', fontsize=8)
    ax.set_title(f'CSR 三数组：V={n}，m={m}；row_ptr={csr.row_ptr}', fontsize=10)


def draw_network(ax, paths):
    """
    绘制示例路网与"正常 / 封路绕行"两条最短路

    实现思路：路段画为灰线（单行线在中点加箭头），路径按结点坐标连成折线并加粗；
             图例给出两条路径的距离，便于直观看出"封路后必须绕行且距离增大"。
    功能：右图内容
    :param ax: 坐标轴
    :param paths: [(标题, 路段序列, 结点序列, 距离, 样式), ...]
    :return: 无
    """
    roads = {}
    for rid, u, v, length_m, speed_kmh, oneway in ROADS:
        roads[rid] = (u, v, oneway)
    for rid, (u, v, oneway) in roads.items():
        (x1, y1), (x2, y2) = POS[u], POS[v]
        ax.plot([x1, x2], [y1, y2], color='#bdbdbd', lw=1.4, zorder=1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.12, my + 0.16, rid, fontsize=7, color='#636363', zorder=2)
        if oneway:
            ax.add_patch(FancyArrowPatch((x1 + 0.28 * (x2 - x1), y1 + 0.28 * (y2 - y1)),
                                         (x1 + 0.42 * (x2 - x1), y1 + 0.42 * (y2 - y1)),
                                         arrowstyle='-|>', mutation_scale=11,
                                         color='#525252', lw=1.0, zorder=2))

    for title, rids, nodes, dist, style in paths:
        xs = [POS[v][0] for v in nodes]
        ys = [POS[v][1] for v in nodes]
        ax.plot(xs, ys, lw=2.8, zorder=3, **style)
        ax.plot([], [], lw=2.8, label=f'{title}：{dist:.1f} s（{"→".join(rids)}）', **style)

    for v, (x, y) in POS.items():
        ax.plot(x, y, 'o', ms=11, mfc='white', mec='k', mew=1.2, zorder=4)
        ax.text(x, y, v, ha='center', va='center', fontsize=7.5, zorder=5)
    ax.set_xlim(-0.4, 10.0)
    ax.set_ylim(-0.6, 8.0)
    ax.set_xlabel('x / km')
    ax.set_ylabel('y / km')
    ax.set_aspect('equal')
    ax.set_title('示例路网：封路前后的最短路径对比', fontsize=10)
    ax.legend(loc='lower left', fontsize=7.5, framealpha=0.92)


def draw_figure(csr, paths, path):
    """
    输出"CSR 结构 + 路网最短路"两联图

    实现思路：左图画三数组条带，右图画路网与两条最短路，两幅合为一张图便于对照
             "存储结构"与"查询结果"。
    功能：保存 png
    :param csr: CSRGraph
    :param paths: 传给 draw_network 的路径列表
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6),
                            gridspec_kw={'width_ratios': [1.35, 1]})
    draw_csr_strips(axes[0], csr)
    draw_network(axes[1], paths)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 70)
    print('9.3.4 CSR 的构建与查询 / 9.4.3 弧状态 Dijkstra、CSC 与封路禁转')
    print('=' * 70)

    # ---------- 1. 构建 CSR ----------
    csr = build_csr(NODES, ROADS)
    print('\n[1] 由路段表构建 CSR（8 条路段 → 有向弧）')
    print(f'  row_ptr : {csr.row_ptr}')
    print(f'  col_idx : {csr.col_idx}')
    print(f'  values  : {[round(v, 1) for v in csr.values]}')
    print(f'  arc_road: {csr.arc_road}')
    print(f'  弧数 m = {csr.n_arcs()}，出度 {[csr.degree(v) for v in NODES]}，'
          f'入度之和 = {sum(csr.degree(v) for v in NODES)} = m')
    problems = csr.validate()
    print(f'  结构不变量自检: {"通过（row_ptr 单调、末项=m、行内列号非降）" if not problems else problems}')
    print(f'  存储单元 (V+1)+4E = {(len(NODES) + 1) + 4 * (csr.n_arcs() // 2)}，'
          f'邻接表 V+6E = {len(NODES) + 6 * (csr.n_arcs() // 2)}')

    # ---------- 2. CSR 查询与邻接表逐点对拍 ----------
    print('\n[2] 邻居查询与判边：CSR vs 邻接表')
    adj = build_adjacency(ROADS)
    nb_same, edge_same = True, True
    for u in NODES:
        a = sorted((v, round(w, 6)) for v, w in csr.neighbors(u))
        b = sorted((v, round(w, 6)) for v, w, _ in adj[u])
        nb_same = nb_same and a == b
        for v in NODES:
            edge_same = edge_same and csr.has_edge(u, v) == any(t[0] == v for t in adj[u])
    print(f'  J03 的邻居: {[(v, round(w, 1)) for v, w in csr.neighbors("J03")]}（度 {csr.degree("J03")}）')
    print(f'  判边抽样 J01-J02 / J01-J04（无弧）/ J05-J04（单行正向）/ J04-J05（单行逆向）: '
          f'{csr.has_edge("J01", "J02")} / {csr.has_edge("J01", "J04")} / '
          f'{csr.has_edge("J05", "J04")} / {csr.has_edge("J04", "J05")}')
    print(f'  全部 {len(NODES)} 个结点的邻居表逐一一致: {nb_same}；'
          f'全部 {len(NODES) ** 2} 个点对的判边一致: {edge_same}')

    # ---------- 3. 反向 CSC 与正反向最短路对拍 ----------
    print('\n[3] 反向 CSC：构造与"反向最短路 = 正向最短路"对拍')
    t0 = time.perf_counter()
    csc = build_csc(csr)
    t_csc = (time.perf_counter() - t0) * 1000
    print(f'  CSC 构建耗时 {t_csc:.2f} ms；row_ptr={csc.row_ptr}，col_idx={csc.col_idx}')
    print(f'  正向出度 {[csr.degree(v) for v in NODES]}，反向入度 {[csc.degree(v) for v in NODES]}'
          f'（应为原图的入度）')
    D_fwd = all_pairs(csr)
    D_rev = all_pairs(csc)
    finite = np.isfinite(D_fwd)
    dev = np.abs(D_fwd.T[finite] - D_rev[finite])
    print(f'  全部 {len(NODES) ** 2} 个点对：d_正向(u,v) 与 d_反向(v,u) 最大偏差 '
          f'{dev.max():.2e} s，逐点一致: {bool(np.allclose(D_fwd.T, D_rev, equal_nan=True))}')
    print(f'  抽样：反向图上 J04→J05 = {D_rev[3, 4]:.1f} s，等于正向 J05→J04 = '
          f'{D_fwd[4, 3]:.1f} s（单行线 R6 只允许此向）；而正向 J04→J05 = '
          f'{D_fwd[3, 4]:.1f} s（须绕 R4+R8）。反向索引只翻转方向、不改权值')

    # ---------- 4. 封路：删弧后绕行且距离不减 ----------
    print('\n[4] 封路 R4：删弧后必须绕行，距离不减')
    d0, r0, n0 = dijkstra_arc_state(csr, 'J01', 'J06')
    d1, r1, n1 = dijkstra_arc_state(csr, 'J01', 'J06', blocked=('R4',))
    print(f'  正常最短路: {d0:.1f} s，{"→".join(n0)}，路段 {"→".join(r0)}')
    print(f'  封闭 R4 后: {d1:.1f} s，{"→".join(n1)}，路段 {"→".join(r1)}')
    print(f'  自检：路径不含 R4 = {"R4" not in r1}；距离不减 = {d1 >= d0}'
          f'（{d0:.1f} → {d1:.1f} s，绕行多 {d1 - d0:.1f} s）')

    # ---------- 5. 禁转：弧状态扩展 ----------
    print('\n[5] 禁转 R2→R4 @J03：结点状态为何不够')
    turn = ('R2', 'J03', 'R4')
    d2, r2, n2 = dijkstra_arc_state(csr, 'J01', 'J06', forbidden=(turn,))
    dn, rn, nn_ = dijkstra_node_state(csr, 'J01', 'J06')
    print(f'  弧状态（禁转生效）: {d2:.1f} s，{"→".join(n2)}，路段 {"→".join(r2)}')
    print(f'  结点状态（只记结点，丢掉入弧）: {dn:.1f} s，路段 {"→".join(rn)}')
    print(f'  自检：弧状态结果不再经过转向 {turn} = {not path_has_turn(r2, n2, turn)}；'
          f'结点状态结果恰好经过该转向 = {path_has_turn(rn, nn_, turn)}')
    print(f'  结论：结点状态报 {dn:.1f} s 却违反了禁转，弧状态按式 (9-9) 正确绕行到 '
          f'{d2:.1f} s（多 {d2 - dn:.1f} s）')

    # ---------- 6. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csr_graph.png')
    paths = [('正常最短路', r0, n0, d0, {'color': '#1a9850', 'ls': '-'}),
             ('封闭 R4 后绕行', r1, n1, d1, {'color': '#d7301f', 'ls': '--'})]
    draw_figure(csr, paths, fig_path)
    print(f'\n[6] 图已保存: {fig_path}')

    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
