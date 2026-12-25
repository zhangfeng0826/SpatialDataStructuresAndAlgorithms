"""
A* 图搜索（f = g + h，带关闭集）与 Dijkstra 的交叉验证
对应教材 10.3.2 节：程序 10-7（A* 算法，图搜索版本，带关闭集）

说明：
1. open 表用二叉堆按 f = g + h 排序，出堆即"扩展"：先查关闭集，跳过堆中残留的
   同一结点旧条目（惰性删除）；结点进入关闭集后不再重新打开。每个邻居按 g 值
   松弛，成功后把 (ng + h, v) 重新入堆；终点出堆时沿 prev 回溯得到路径。
   邻接表 + 二叉堆的总时间仍是 O((V+E)log V)，与 Dijkstra 相同，差别只在
   优先级里多了 h：h 越大越"贪心"，扩展越少，但只有可采纳时才算得对。
2. 启发函数按拓扑选：8 邻域栅格取欧氏距离（正交步 1、对角步 √2），此时
   h(u) ≤ w(u,v) + h(v) 恒成立，既一致又可采纳；4 邻域栅格取曼哈顿距离，
   同样恰好是下界。反过来，8 邻域用曼哈顿就高估了——对角一步只花 √2 < 2，
   直接破坏可采纳性，这是教材 10.3.2 所述条件的直接体现，本文件不采用这种组合。
3. 交叉验证分四步：(a) 与参考 Dijkstra 对拍，路径代价逐位一致，且 A* 的扩展
   结点数不超过 Dijkstra；(b) h≡0 时 A* 与 Dijkstra 的代价与扩展顺序完全相同，
   说明"h=0 即退化为 Dijkstra"；(c) 用"从终点出发的 Dijkstra"给出的真实剩余
   距离 d*(v,t)，数值核验可采纳性 h(v) ≤ d*(v,t) 与一致性 h(u) ≤ w(u,v)+h(v)；
   (d) 把 h 乘 1.5 使其高估，在随机栅格上搜出"代价比最优解更差"的反例，
   说明可采纳性是程序 10-7 图搜索版本最优性的前提。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import heapq
import math
import os
import time

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 教材图 10-9 风格的小型路网：结点坐标为 km，路段权值取两端点欧氏距离
ROAD_NODES = {
    0: (0.0, 0.0), 1: (2.0, 0.2), 2: (4.2, 0.0), 3: (6.4, 1.0),
    4: (1.0, 3.0), 5: (3.0, 2.6), 6: (5.0, 3.2), 7: (7.2, 4.0),
    8: (2.0, 5.0), 9: (4.0, 5.2), 10: (6.2, 6.0), 11: (8.2, 5.0),
}
ROAD_PAIRS = [(0, 1), (1, 2), (2, 3), (0, 4), (1, 5), (2, 5), (3, 6), (4, 5),
              (5, 6), (4, 8), (5, 8), (5, 9), (6, 9), (6, 7), (7, 10), (8, 9),
              (9, 10), (10, 11), (7, 11)]


def make_obstacles(rows, cols, seed, n_blocks=14, max_size=7):
    """
    构造栅格障碍（墙体 + 散点），用于制造必须绕行的走廊

    实现思路：固定随机种子撒若干矩形墙块（随机决定横向或纵向），再随机补少量
             散点障碍；最后强制清空左上角与右下角，保证起点与终点邻域可用。
             种子固定使算例可重复，换种子即可得到同分布的新算例。
    功能：生成障碍掩膜
    :param rows: 行数
    :param cols: 列数
    :param seed: 随机种子
    :param n_blocks: 矩形墙块个数
    :param max_size: 墙块长边上限
    :return: bool 数组，True 表示障碍（不可通行）
    """
    rng = np.random.default_rng(seed)
    blocked = np.zeros((rows, cols), dtype=bool)
    for _ in range(n_blocks):
        r0 = int(rng.integers(1, max(2, rows - max_size - 1)))
        c0 = int(rng.integers(1, max(2, cols - max_size - 1)))
        h = int(rng.integers(2, max_size // 2 + 1))
        w = int(rng.integers(3, max_size + 1))
        if rng.random() < 0.5:
            h, w = w, h  # 一半墙块转成纵向
        blocked[r0:r0 + h, c0:c0 + w] = True
    blocked[rng.random((rows, cols)) < 0.05] = True  # 少量散点，避免大面积空地
    blocked[0:3, 0:3] = False
    blocked[rows - 3:, cols - 3:] = False
    return blocked


def grid_graph(rows, cols, blocked, conn=8):
    """
    把可通行像元连成栅格加权无向图

    实现思路：像元 (r, c) 编号为 r*cols+c，逐像元向 conn 邻域内可通行的邻居
             连一条双向边，权值取像元中心的欧氏步长（正交 1、对角 √2）。
             该权值恰是端点间欧氏距离，故欧氏启发在 8 邻域上是一致的。
    功能：生成栅格图的邻接表与结点坐标
    :param rows: 行数
    :param cols: 列数
    :param blocked: 障碍掩膜，True 表示不可通行
    :param conn: 邻接规则，取 4 或 8
    :return: (邻接表 {编号: [(邻居, 权值), ...]}，坐标 {编号: (x, y)})
    """
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conn == 8:
        offs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    graph, coords = {}, {}
    for r in range(rows):
        for c in range(cols):
            if blocked[r, c]:
                continue
            u = r * cols + c
            graph[u] = []
            coords[u] = (float(c), float(r))
            for dr, dc in offs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not blocked[nr, nc]:
                    graph[u].append((nr * cols + nc, math.hypot(dr, dc)))
    return graph, coords


def road_graph(nodes, pairs):
    """
    由结点坐标与结点对构造无向路网

    实现思路：每条路段权值取两端点欧氏距离，正反各存一条邻接项。此时
             h(v) = |p_v - p_t| 满足三角不等式 h(u) ≤ |p_u-p_v| + h(v)，即
             一致性成立（教材式 10-2 在 v_max = 1 时的特例），必然可采纳。
    功能：生成路网邻接表
    :param nodes: {结点: (x, y)} 坐标
    :param pairs: [(u, v), ...] 路段
    :return: 邻接表 {结点: [(邻居, 权值), ...]}
    """
    graph = {v: [] for v in nodes}
    for u, v in pairs:
        w = math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
        graph[u].append((v, w))
        graph[v].append((u, w))
    return graph


def make_heuristic(kind, coords, scale=1.0):
    """
    生成启发函数 h(v, t)

    实现思路：返回闭包，按 kind 在结点坐标上取欧氏或曼哈顿距离再乘 scale：
             'euclid' 适合 8 邻域栅格与路网，'manhattan' 适合 4 邻域栅格，
             'zero' 给出 h≡0（此时 A* 退化为 Dijkstra）；scale > 1 时 h 高估
             剩余代价，不再可采纳，仅用于反例演示。
    功能：构造符合 a_star 接口的启发函数
    :param kind: 'euclid' / 'manhattan' / 'zero'
    :param coords: 结点坐标 {编号: (x, y)}
    :param scale: 放大系数，1.0 表示原样
    :return: 函数 h(v, t) -> 估计代价
    """
    def h(v, t):
        if kind == 'zero':
            return 0.0
        x1, y1 = coords[v]
        x2, y2 = coords[t]
        if kind == 'manhattan':
            return scale * (abs(x1 - x2) + abs(y1 - y2))
        return scale * math.hypot(x1 - x2, y1 - y2)

    return h


def trace_path(prev, start, goal):
    """
    沿前驱指针回溯路径

    实现思路：从终点反复取 prev 直到起点；若中途遇到 None 说明终点不可达，
             返回 None。前驱表在松弛时写定，回溯即得到一条实际存在的路径。
    功能：由前驱表还原 s→t 的结点序列
    :param prev: 前驱表 {结点: 前驱}
    :param start: 起点
    :param goal: 终点
    :return: 结点列表（起点在前）；不可达返回 None
    """
    if goal != start and prev.get(goal) is None:
        return None
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        if cur == start:
            break
        cur = prev[cur]
    return path[::-1]


def a_star(graph, start, goal, heuristic):
    """
    A* 图搜索（教材程序 10-7，带关闭集）

    实现思路：g 表存起点到各结点的已知最优代价，前驱表 prev 记松弛来源；open
             表用二叉堆按 f = g + h 排序。每次出堆先查关闭集（堆里可能残留同
             一结点的旧条目，直接丢弃），未关闭才计入扩展序列；终点出堆即为
             最优（h 可采纳且一致时），否则按 g 松弛邻居并把 (ng+h, v) 入堆。
    功能：在加权图上求 start→goal 的最短路径
    :param graph: 邻接表 {结点: [(邻居, 权值), ...]}
    :param start: 起点
    :param goal: 终点
    :param heuristic: 启发函数 h(v, t) -> 估计代价
    :return: dict，含 cost（路径代价）、path（结点序列）、expanded（扩展顺序）、
             g（起点到各点的代价）
    """
    g = {v: math.inf for v in graph}
    prev = {v: None for v in graph}
    g[start] = 0.0
    open_heap = [(heuristic(start, goal), start)]  # f 优先，其次按结点编号
    closed = set()
    expanded = []
    while open_heap:
        _, u = heapq.heappop(open_heap)
        if u in closed:
            continue  # 惰性删除：同一结点的过期条目
        closed.add(u)
        expanded.append(u)
        if u == goal:
            break
        for v, w in graph[u]:
            ng = g[u] + w
            if ng < g[v]:
                g[v] = ng
                prev[v] = u
                heapq.heappush(open_heap, (ng + heuristic(v, goal), v))
    return {'cost': g[goal], 'path': trace_path(prev, start, goal),
            'expanded': expanded, 'g': g}


def dijkstra(graph, start, goal=None):
    """
    Dijkstra 参考实现（教材程序 10-6），作为 A* 的对拍基准

    实现思路：与 a_star 的结构刻意保持一致，只是优先级只取 g（等价于 h≡0 的
             A*）；单独写一份而不是直接调用 a_star，避免同一个 bug 在两边同时
             出现而让对拍失效。goal 为 None 时不提前退出，跑完全图，用于求
             "到所有结点的最短距离"。
    功能：单源（单汇）最短路径
    :param graph: 邻接表 {结点: [(邻居, 权值), ...]}
    :param start: 起点（也是距离场的源点）
    :param goal: 终点，None 表示只求距离场不终止
    :return: dict，含 cost、path（goal 为 None 时为 None）、expanded、g
    """
    dist = {v: math.inf for v in graph}
    prev = {v: None for v in graph}
    dist[start] = 0.0
    heap = [(0.0, start)]
    closed = set()
    expanded = []
    while heap:
        d, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        expanded.append(u)
        if goal is not None and u == goal:
            break
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return {'cost': dist[goal] if goal is not None else math.inf,
            'path': trace_path(prev, start, goal) if goal is not None else None,
            'expanded': expanded, 'g': dist}


def path_cost(graph, path):
    """
    沿路径累加边权，独立核验返回的代价是否与路径相符

    实现思路：逐对检查 (u, v) 是否为邻接表中的真实边并累加权值；出现非法
             相邻对即返回 None。这条检查能抓住"代价与路径对不上"的实现错误。
    功能：路径合法性校验与代价复算
    :param graph: 邻接表 {结点: [(邻居, 权值), ...]}
    :param path: 结点序列
    :return: 路径代价；路径非法或为空时返回 None
    """
    if not path:
        return None
    total = 0.0
    for u, v in zip(path, path[1:]):
        w = next((wt for nb, wt in graph[u] if nb == v), None)
        if w is None:
            return None
        total += w
    return total


def heuristic_quality(graph, goal, heuristic):
    """
    数值核验启发函数的可采纳性与一致性

    实现思路：从终点出发跑一次不提前退出的 Dijkstra，得到每个结点到终点的
             真实最短距离 d*(v,t)（本文件的图都是无向图，故 d*(t,v)=d*(v,t)）。
             可采纳性检查 max(h(v) - d*(v,t))，一致性检查每条边上的
             max(h(u) - w(u,v) - h(v))；两个量都 ≤ 0 即条件成立，正值即违反量。
    功能：给出启发函数是否可采纳、是否一致的量化判据
    :param graph: 邻接表
    :param goal: 终点
    :param heuristic: 启发函数 h(v, t)
    :return: (可采纳性最大违反量, 一致性最大违反量)
    """
    dstar = dijkstra(graph, goal, None)['g']
    viol_adm = max(heuristic(v, goal) - dstar[v]
                   for v in graph if dstar[v] < math.inf)
    viol_cons = max(heuristic(u, goal) - w - heuristic(v, goal)
                    for u in graph for v, w in graph[u])
    return viol_adm, viol_cons


def build_connected_grid(rows, cols, conn, seed_from=2024, tries=80):
    """
    生成一对连通的起终点栅格算例

    实现思路：按种子递增试造障碍，直到起点 (1,1) 与终点 (rows-2, cols-2) 在
             指定邻域下连通为止，避免随机障碍把算例切成孤岛而使对拍失去意义。
    功能：返回可直接使用的栅格算例
    :param rows: 行数
    :param cols: 列数
    :param conn: 邻接规则，取 4 或 8
    :param seed_from: 起始随机种子
    :param tries: 最多试多少个种子
    :return: (障碍掩膜, 邻接表, 坐标, 起点, 终点, 实际使用的种子)
    """
    start, goal = 1 * cols + 1, (rows - 2) * cols + (cols - 2)
    for seed in range(seed_from, seed_from + tries):
        blocked = make_obstacles(rows, cols, seed)
        graph, coords = grid_graph(rows, cols, blocked, conn)
        if start in graph and goal in graph and dijkstra(graph, start, None)['g'][goal] < math.inf:
            return blocked, graph, coords, start, goal, seed
    raise RuntimeError('未能生成连通的栅格算例')


def draw_figure(rows, cols, blocked, start, goal, res_astar, res_dij, path):
    """
    绘制 A* 的扩展顺序热力图与两条最短路径的对比

    实现思路：左图把扩展次序逐个像元铺在栅格上（障碍置深灰、未扩展处置浅灰），
             颜色越亮表示越晚扩展，可直接看出 A* 的扩展区域沿"起点—终点"连线
             收窄成漏斗；右图叠加 A* 与 Dijkstra 的路径，直观比较绕行路线。
    功能：输出一张两联图并保存为 png
    :param rows: 栅格行数
    :param cols: 栅格列数
    :param blocked: 障碍掩膜
    :param start: 起点编号
    :param goal: 终点编号
    :param res_astar: a_star 的返回值
    :param res_dij: 参考 Dijkstra 的返回值
    :param path: 图片保存路径
    :return: 无
    """
    order = np.full((rows, cols), np.nan)
    for k, u in enumerate(res_astar['expanded']):
        order[u // cols, u % cols] = k  # 扩展次序直接作为像元值
    obstacle = np.ma.masked_where(~blocked, np.ones((rows, cols)))
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#ededed')  # 未扩展的空地与障碍底色

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))

    # 左图：扩展顺序热力图
    ax = axes[0]
    im = ax.imshow(np.ma.masked_invalid(order), cmap=cmap, interpolation='nearest')
    ax.imshow(obstacle, cmap=ListedColormap(['#4d4d4d']), interpolation='nearest')
    ax.plot(start % cols, start // cols, marker='o', ms=8, mfc='#f16913',
            mec='k', ls='none', label='起点', zorder=5)
    ax.plot(goal % cols, goal // cols, marker='*', ms=14, mfc='#f16913',
            mec='k', ls='none', label='终点', zorder=5)
    ax.set_title(f'A* 扩展顺序（h 为欧氏距离，扩展 {len(res_astar["expanded"])} 个结点）',
                 fontsize=10)
    ax.set_xlabel('列号 c')
    ax.set_ylabel('行号 r')
    ax.legend(loc='upper left', fontsize=8, framealpha=0.9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='扩展次序（0 为起点）')

    # 右图：两条路径对比
    ax = axes[1]
    ax.imshow(obstacle, cmap=ListedColormap(['#4d4d4d']), interpolation='nearest')
    ax.set_facecolor('#ededed')
    for res, style, color, lw, alpha, label in (
            (res_dij, '--', '#2c7fb8', 3.6, 0.55,
             f'Dijkstra：代价 {res_dij["cost"]:.3f}，扩展 {len(res_dij["expanded"])}'),
            (res_astar, '-', '#d7301f', 1.8, 1.0,
             f'A*：代价 {res_astar["cost"]:.3f}，扩展 {len(res_astar["expanded"])}')):
        xs = [u % cols for u in res['path']]
        ys = [u // cols for u in res['path']]
        ax.plot(xs, ys, style, color=color, lw=lw, alpha=alpha, label=label, zorder=4)
    ax.plot(start % cols, start // cols, marker='o', ms=8, mfc='#f16913',
            mec='k', ls='none', zorder=5)
    ax.plot(goal % cols, goal // cols, marker='*', ms=14, mfc='#f16913',
            mec='k', ls='none', zorder=5)
    ax.set_title('A* 与 Dijkstra 的路径对比（代价相同）', fontsize=10)
    ax.set_xlabel('列号 c')
    ax.set_ylabel('行号 r')
    ax.legend(loc='upper left', fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 70)
    print('10.3.2 A* 图搜索（程序 10-7）与 Dijkstra 的交叉验证')
    print('=' * 70)

    rows, cols = 40, 52
    # ---------- 1. 8 邻域栅格 + 欧氏启发 ----------
    print('\n[1] 8 邻域栅格（40×52，障碍约 25%），启发函数为欧氏距离')
    blocked, graph, coords, start, goal, seed8 = build_connected_grid(rows, cols, conn=8)
    print(f'  可通行结点 {len(graph)} 个（栅格种子 {seed8}）；起点 {start} (1,1) → '
          f'终点 {goal} ({rows - 2},{cols - 2})')
    h_euclid = make_heuristic('euclid', coords)
    t0 = time.perf_counter()
    res_dij = dijkstra(graph, start, goal)
    t_dij = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_astar = a_star(graph, start, goal, h_euclid)
    t_astar = time.perf_counter() - t0
    print(f'  A* 代价 {res_astar["cost"]:.6f}，Dijkstra 代价 {res_dij["cost"]:.6f}，'
          f'完全一致: {res_astar["cost"] == res_dij["cost"]}')
    print(f'  扩展结点数：A* {len(res_astar["expanded"])}，'
          f'Dijkstra {len(res_dij["expanded"])}，A* ≤ Dijkstra: '
          f'{len(res_astar["expanded"]) <= len(res_dij["expanded"])}'
          f'（省 {100 * (1 - len(res_astar["expanded"]) / len(res_dij["expanded"])):.1f}%）')
    pc = path_cost(graph, res_astar['path'])
    print(f'  路径 {len(res_astar["path"])} 个结点，沿路径累加代价 {pc:.6f}，'
          f'与返回值之差 {abs(pc - res_astar["cost"]):.2e}（0 即代价与路径自洽）')
    print(f'  运行耗时：A* {t_astar * 1000:.1f} ms，Dijkstra {t_dij * 1000:.1f} ms')

    # ---------- 2. 4 邻域栅格 + 曼哈顿启发 ----------
    print('\n[2] 4 邻域栅格（30×38），启发函数为曼哈顿距离')
    b4, graph4, coords4, s4, t4, seed4 = build_connected_grid(30, 38, conn=4, seed_from=7)
    h_man = make_heuristic('manhattan', coords4)
    res_dij4 = dijkstra(graph4, s4, t4)
    res_astar4 = a_star(graph4, s4, t4, h_man)
    print(f'  可通行结点 {len(graph4)} 个（种子 {seed4}）')
    print(f'  A* 代价 {res_astar4["cost"]:.6f}，Dijkstra 代价 {res_dij4["cost"]:.6f}，'
          f'完全一致: {res_astar4["cost"] == res_dij4["cost"]}')
    print(f'  扩展结点数：A* {len(res_astar4["expanded"])}，'
          f'Dijkstra {len(res_dij4["expanded"])}，A* ≤ Dijkstra: '
          f'{len(res_astar4["expanded"]) <= len(res_dij4["expanded"])}')

    # ---------- 3. 路网算例（教材图 10-9 风格） ----------
    print('\n[3] 小型路网（12 个结点，19 条路段，权值为路段长度 km）')
    road = road_graph(ROAD_NODES, ROAD_PAIRS)
    s_r, t_r = 0, 11
    res_dij_r = dijkstra(road, s_r, t_r)
    res_astar_r = a_star(road, s_r, t_r, make_heuristic('euclid', ROAD_NODES))
    print(f'  A* 代价 {res_astar_r["cost"]:.4f} km，Dijkstra 代价 '
          f'{res_dij_r["cost"]:.4f} km，完全一致: '
          f'{res_astar_r["cost"] == res_dij_r["cost"]}')
    print(f'  扩展结点数：A* {len(res_astar_r["expanded"])}，'
          f'Dijkstra {len(res_dij_r["expanded"])}（路网小，h 的作用体现为扩展顺序不同）')
    print(f'  A* 路径: {res_astar_r["path"]}')

    # ---------- 4. 可采纳性/一致性核验与 h≡0 退化 ----------
    print('\n[4] 启发函数的两个条件（数值核验）与 h≡0 的退化')
    va, vc = heuristic_quality(graph, goal, h_euclid)
    print(f'  8 邻域欧氏 h：可采纳性最大违反量 {va:.2e}、一致性最大违反量 {vc:.2e}'
          f'（小于 1e-9 视为浮点误差，两个条件同时成立: {va < 1e-9 and vc < 1e-9}），'
          f'h(t) = {h_euclid(goal, goal):.1f}')
    va4, vc4 = heuristic_quality(graph4, t4, h_man)
    print(f'  4 邻域曼哈顿 h：可采纳性最大违反量 {va4:.2e}、一致性最大违反量 '
          f'{vc4:.2e}（同时成立: {va4 < 1e-9 and vc4 < 1e-9}），h(t) = {h_man(t4, t4):.1f}')
    res_zero = a_star(graph, start, goal, make_heuristic('zero', coords))
    same_expand = res_zero['expanded'] == res_dij['expanded']
    print(f'  h≡0：A* 代价 {res_zero["cost"]:.6f}，Dijkstra 代价 '
          f'{res_dij["cost"]:.6f}，一致: {res_zero["cost"] == res_dij["cost"]}')
    print(f'       扩展序列与 Dijkstra 完全相同: {same_expand}'
          f'（{len(res_zero["expanded"])} vs {len(res_dij["expanded"])}），'
          f'即"A* 的 h 置 0 就退化为 Dijkstra"')

    # ---------- 5. 非可采纳启发：搜出的次优反例 ----------
    print('\n[5] 非可采纳启发：h 乘 1.5（高估剩余代价）')
    h_bad = make_heuristic('euclid', coords, scale=1.5)
    va_b, vc_b = heuristic_quality(graph, goal, h_bad)
    res_bad = a_star(graph, start, goal, h_bad)
    print(f'  本节算例：可采纳性最大违反量 {va_b:.3f} > 0（h 不再是下界），'
          f'一致性最大违反量 {vc_b:.3f} > 0')
    print(f'  A* 代价 {res_bad["cost"]:.6f} vs 最优 {res_dij["cost"]:.6f}，'
          f'是否次优: {res_bad["cost"] > res_dij["cost"]}（劣化 '
          f'{100 * (res_bad["cost"] / res_dij["cost"] - 1):.2f}%）；'
          f'扩展 {len(res_bad["expanded"])} vs {len(res_dij["expanded"])}'
          f'（扩展更少却更差，"用最优性换速度"）')
    if not res_bad['cost'] > res_dij['cost']:
        # 该算例恰好没被误导时，换种子继续搜索一个确定的反例
        for seed in range(2024, 2100):
            bk = make_obstacles(rows, cols, seed)
            gk, ck = grid_graph(rows, cols, bk, 8)
            if start not in gk or goal not in gk:
                continue
            opt = dijkstra(gk, start, goal)
            if opt['cost'] == math.inf:
                continue
            bad = a_star(gk, start, goal, make_heuristic('euclid', ck, scale=1.5))
            if bad['cost'] > opt['cost'] + 1e-9:
                print(f'  反例（栅格种子 {seed}）：非可采纳 A* 代价 {bad["cost"]:.6f} > '
                      f'最优 {opt["cost"]:.6f}，劣化 '
                      f'{100 * (bad["cost"] / opt["cost"] - 1):.2f}%；'
                      f'扩展 {len(bad["expanded"])} vs {len(opt["expanded"])}'
                      f'（扩展更少却更差，"用最优性换速度"）')
                break
    print('  结论：h 乘 1.5 后 h(v) > d*(v,t)，关闭集里被过早关闭的结点无法重开，')
    print('       图搜索版本只有在 h 可采纳（配合一致性）时才保证最优，这正是')
    print('       程序 10-7 必须强调可采纳性的原因；h 取 0 则万无一失但退化为 Dijkstra。')

    # ---------- 6. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'astar_search.png')
    draw_figure(rows, cols, blocked, start, goal, res_astar, res_dij, fig_path)
    print(f'\n[6] 图已保存: {fig_path}')
    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
