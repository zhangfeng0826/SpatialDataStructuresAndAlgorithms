"""
Edmonds–Karp 最大流与最小割恢复
对应教材 10.4.3 节：程序 10-14（Edmonds–Karp 最大流与最小割恢复）

说明：
1. 残量网络是最大流算法的载体：正向残量 r(u,v) = c(u,v) - f(u,v) 表示还能再压
   多少流，反向残量 r(v,u) = f(u,v) 允许"退回"已用流量（相当于把不合理的分流
   改道）。一次增广只需 r[u][v] -= Δ、r[v][u] += Δ 两句即可完成更新，无须单独
   维护流矩阵；本文件另用反对称的净流矩阵 f 记账，便于统计与核对（f(u,v) = -f(v,u)）。
2. Edmonds–Karp 用 BFS 在残量网络中找"边数最短"的增广路，这是它与一般
   Ford–Fulkerson 的关键差别：每轮 BFS 为 O(E)，增广轮数 O(VE)，总复杂度
   O(VE²)，不会因为选路不当而长时间不收敛；沿路瓶颈 Δ = min r(u,v)。
3. 最小割恢复依据最大流最小割定理（教材式 10-14）：算法终止时 t 在残量网络中
   不可达，从 s 出发仍可达的结点集就是最小割的 S 侧，原图中所有 u∈S、v∉S 的边
   都已饱和（残量 0），其容量和恰等于最大流值。交叉验证分三步：(a) 打印最大流
   值与割容量，二者相等；(b) 在 ≤16 条边的随机小图上与"暴力枚举全部割"对拍；
   (c) 逐结点检查流守恒（中间结点流入 = 流出）、容量上界 0 ≤ f ≤ c 与反对称性。
   最小割的边集正是路网/管网的瓶颈断面，加固这些边才能提升整体通行能力。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import math
import os
import time
from collections import deque

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 教材程序 10-14 的经典容量网络：0 为源 s，5 为汇 t
CAP_EDGES = [
    (0, 1, 16), (0, 2, 13), (1, 2, 10), (2, 1, 4),
    (1, 3, 12), (2, 4, 14), (3, 2, 9), (4, 3, 7),
    (3, 5, 20), (4, 5, 4),
]
N_NODES = 6
SOURCE, SINK = 0, 5

# 结点布局（仅用于绘图）
POS = {0: (0.0, 1.00), 1: (1.30, 1.85), 2: (1.30, 0.55),
       3: (3.10, 1.70), 4: (3.10, 0.55), 5: (4.40, 1.05)}


def edmonds_karp(n, s, t, edges):
    """
    Edmonds–Karp 最大流（教材程序 10-14）

    实现思路：残量矩阵 r 初值取容量（多重边容量累加）；每轮用 BFS 在 r > 0 的弧
             上找 s→t 的最短增广路（prev 数组记路径），取沿路瓶颈
             Δ = min r(u,v) 后增广：r[u][v] -= Δ、r[v][u] += Δ，同时用反对称的
             净流矩阵 f 记账（f[u][v] += Δ、f[v][u] -= Δ）。当 BFS 无法到达 t
             时终止，累计的增广量即最大流。
    功能：求有向容量网络的最大流，并返回残量网络供最小割恢复
    :param n: 结点数，编号 0..n-1
    :param s: 源点
    :param t: 汇点
    :param edges: [(u, v, c), ...] 有向边与容量（允许多重边）
    :return: dict，含 value（最大流值）、residual（残量矩阵）、flow（净流矩阵）、
             augmentations（[(增广路结点序列, 增量), ...]）
    """
    residual = [[0] * n for _ in range(n)]
    for u, v, c in edges:
        residual[u][v] += c
    flow = [[0] * n for _ in range(n)]
    value = 0
    augmentations = []
    while True:
        prev = [-1] * n
        prev[s] = s
        q = deque([s])
        while q and prev[t] < 0:
            u = q.popleft()
            for v in range(n):
                if prev[v] < 0 and residual[u][v] > 0:
                    prev[v] = u
                    q.append(v)
        if prev[t] < 0:
            break  # 残量网络中 s 到 t 不可达，当前流即最大流
        delta = math.inf
        v = t
        while v != s:
            u = prev[v]
            delta = min(delta, residual[u][v])
            v = u
        v = t
        path = [t]
        while v != s:
            u = prev[v]
            residual[u][v] -= delta
            residual[v][u] += delta
            flow[u][v] += delta
            flow[v][u] -= delta
            v = u
            path.append(v)
        value += delta
        augmentations.append((path[::-1], delta))
    return {'value': value, 'residual': residual, 'flow': flow,
            'augmentations': augmentations}


def reachable_set(n, s, residual):
    """
    残量网络中源点可达的结点集

    实现思路：从 s 出发沿 r > 0 的弧做一次 BFS，返回全部可达结点；最大流终止时
             t 必然不在其中，该集合即最小割的 S 侧。
    功能：求残量网络的可达集
    :param n: 结点数
    :param s: 源点
    :param residual: 残量矩阵
    :return: 可达结点集合
    """
    seen, q = {s}, deque([s])
    while q:
        u = q.popleft()
        for v in range(n):
            if residual[u][v] > 0 and v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def min_cut_from_residual(n, s, edges, residual):
    """
    由残量网络恢复最小割（教材程序 10-14 的割边提取）

    实现思路：取残量网络中 s 的可达集为 S 侧；再扫描原边表，凡端点分居 S 与
             S̄ 的边即割边。由最大流最小割定理，这些边必饱和，容量和等于最大流值。
    功能：给出最小割的 S 侧与割边集
    :param n: 结点数
    :param s: 源点
    :param edges: [(u, v, c), ...] 原边表
    :param residual: 残量矩阵
    :return: (S 侧顶点集，割边集 [(u, v, c), ...])
    """
    s_side = reachable_set(n, s, residual)
    cut_edges = [(u, v, c) for u, v, c in edges if u in s_side and v not in s_side]
    return s_side, cut_edges


def brute_min_cut(n, s, t, edges):
    """
    暴力枚举最小割，仅用于小规模对拍

    实现思路：枚举所有含 s 不含 t 的顶点子集 S（共 2^(n-2) 种），割容量取
             "u∈S 且 v∉S" 的原边容量之和，记录最小者。复杂度指数级，故只用于
             n ≤ 8 的小图；它的意义是完全不依赖最大流算法的独立判据。
    功能：给出最小割容量与对应的 S 侧
    :param n: 结点数
    :param s: 源点
    :param t: 汇点
    :param edges: [(u, v, c), ...] 原边表
    :return: (最小割容量, 取到最小值的 S 侧集合, 枚举的割个数)
    """
    others = [v for v in range(n) if v not in (s, t)]
    best, best_s, count = math.inf, None, 0
    for mask in range(1 << len(others)):
        s_side = {s} | {others[k] for k in range(len(others)) if mask >> k & 1}
        count += 1
        cap_sum = sum(c for u, v, c in edges if u in s_side and v not in s_side)
        if cap_sum < best:
            best, best_s = cap_sum, s_side
    return best, best_s, count


def check_flow(n, s, t, edges, flow):
    """
    流的合法性自检：守恒、容量上界、反对称

    实现思路：净流矩阵 f 已是反对称的，故 f(u,v) > 0 即该弧上的实际流量。逐项
             检查 (1) 每条原边 0 ≤ f(u,v) ≤ c(u,v)；(2) 每个中间结点
             Σ_v f(u,v) = 0（流入 = 流出）；(3) 源点净流出 = 汇点净流入 = 流值；
             (4) f(u,v) + f(v,u) = 0。
    功能：返回检查项列表
    :param n: 结点数
    :param s: 源点
    :param t: 汇点
    :param edges: [(u, v, c), ...] 原边表
    :param flow: 净流矩阵
    :return: [(检查项, 是否通过, 说明字符串), ...]
    """
    items = []
    cap = {}
    for u, v, c in edges:
        cap[(u, v)] = cap.get((u, v), 0) + c
    ok_cap = all(-1e-9 <= flow[u][v] <= c + 1e-9 for (u, v), c in cap.items())
    items.append(('容量上界 0 ≤ f(u,v) ≤ c(u,v)', ok_cap, ''))
    ok_antisym = all(abs(flow[u][v] + flow[v][u]) < 1e-9
                     for u in range(n) for v in range(n))
    items.append(('反对称 f(u,v) = -f(v,u)', ok_antisym, ''))
    bad = []
    for u in range(n):
        if u in (s, t):
            continue
        net = sum(flow[u][v] for v in range(n))  # 净流出（流入则以负值体现）
        if abs(net) > 1e-9:
            bad.append((u, net))
    items.append(('中间结点流守恒 Σf(u,·) = 0', not bad,
                  f'违反结点 {bad}' if bad else '全部中间结点流入 = 流出'))
    net_s = sum(flow[s][v] for v in range(n))
    net_t = sum(flow[t][v] for v in range(n))
    items.append(('源点净流出 = 汇点净流入', abs(net_s + net_t) < 1e-9,
                  f'源点 {net_s}，汇点净流出 {net_t}'))
    return items


def draw_figure(n, edges, flow, value, s_side, cut_edges, path):
    """
    绘制示例网络的流量标注与最小割高亮

    实现思路：左图把每条原边画成箭头，线宽 ∝ 流量、标注 "流量/容量"，源汇点着色，
             互为反向的两条边用圆弧错开以免重叠；右图把 S 侧结点染绿、T 侧染橙，
             割边加粗标红并标注容量，直观呈现"最小割即瓶颈断面"。
    功能：输出一张两联图并保存为 png
    :param n: 结点数
    :param edges: [(u, v, c), ...] 原边表
    :param flow: 净流矩阵
    :param value: 最大流值
    :param s_side: 最小割 S 侧顶点集
    :param cut_edges: 割边集
    :param path: 图片保存路径
    :return: 无
    """
    pair_set = {(u, v) for u, v, _ in edges}
    cut_set = {(u, v) for u, v, _ in cut_edges}
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))

    def draw_edge(ax, u, v, lw, color, alpha=1.0, zorder=3):
        """
        画一条带箭头的有向边

        实现思路：用 annotate 的 arrowstyle='-|>' 画箭头，shrink 让箭头不压住
                 结点；若 (v,u) 也是原边，则给弧线加 rad 把两条反向边错开。
        功能：在指定坐标系上绘制一条有向边
        :param ax: 坐标系
        :param u: 起点编号
        :param v: 终点编号
        :param lw: 线宽
        :param color: 颜色
        :param alpha: 透明度
        :param zorder: 图层顺序
        :return: 无
        """
        rad = 0.18 if (v, u) in pair_set else 0.0
        ax.annotate('', xy=POS[v], xytext=POS[u],
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                                    alpha=alpha, shrinkA=15, shrinkB=15,
                                    connectionstyle=f'arc3,rad={rad}'),
                    zorder=zorder)

    def mid_label(u, v):
        """
        边标签的落点

        实现思路：取两端点中点，再沿垂直于边方向的法向偏移一点，避免标签压线；
                 有反向边时偏移量加倍，与圆弧的弯曲方向配合。
        功能：给出某条边的标注坐标
        :param u: 起点编号
        :param v: 终点编号
        :return: (x, y) 标注位置
        """
        (x1, y1), (x2, y2) = POS[u], POS[v]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        norm = math.hypot(dx, dy) or 1.0
        off = 0.16 if (v, u) in pair_set else 0.07
        return mx - dy / norm * off, my + dx / norm * off

    def draw_nodes(ax, colors):
        """
        画结点圆圈与编号

        实现思路：按 colors 给出的填色逐个 scatter，再在中点写编号，
                 结点大小固定使两幅图观感一致。
        功能：绘制结点
        :param ax: 坐标系
        :param colors: {结点: 颜色}
        :return: 无
        """
        for v in range(n):
            x, y = POS[v]
            ax.scatter([x], [y], s=900, c=colors[v], edgecolors='k',
                       linewidths=1.0, zorder=5)
            ax.text(x, y, str(v), ha='center', va='center',
                    fontsize=13, fontweight='bold', zorder=6)

    # 左图：网络与流量（边宽 ∝ 流量）
    ax = axes[0]
    for u, v, c in edges:
        f = flow[u][v]
        draw_edge(ax, u, v, 0.8 + 4.0 * f / max(c, 1),
                  '#d7301f' if f > 0 else '#bdbdbd',
                  alpha=0.95 if f > 0 else 0.55)
        lx, ly = mid_label(u, v)
        ax.text(lx, ly, f'{f}/{c}', fontsize=8.5, ha='center', va='center',
                color='#b30000' if f > 0 else '#636363',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    draw_nodes(ax, {v: ('#f16913' if v == SOURCE else
                        '#3182bd' if v == SINK else '#f7f7f7') for v in range(n)})
    ax.set_title(f'容量网络（0 = 源 s，5 = 汇 t）：最大流 |f| = {value}\n'
                 f'边宽 ∝ 流量，标注为 "流量/容量"', fontsize=10)
    ax.set_xlim(-0.6, 5.0)
    ax.set_ylim(-0.1, 2.4)
    ax.set_aspect('equal')
    ax.axis('off')

    # 右图：最小割的 S/T 划分与割边
    ax = axes[1]
    for u, v, c in edges:
        draw_edge(ax, u, v, 2.6 if (u, v) in cut_set else 0.9,
                  '#b2182b' if (u, v) in cut_set else '#bdbdbd',
                  alpha=1.0 if (u, v) in cut_set else 0.55,
                  zorder=4 if (u, v) in cut_set else 3)
        lx, ly = mid_label(u, v)
        ax.text(lx, ly, f'{c}', fontsize=8.5, ha='center', va='center',
                color='#b2182b' if (u, v) in cut_set else '#636363',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    draw_nodes(ax, {v: '#a1d99b' if v in s_side else '#fdae6b' for v in range(n)})
    cut_cap = sum(c for _, _, c in cut_edges)
    ax.set_title(f'最小割：S = {sorted(s_side)}，T = {sorted(set(range(n)) - s_side)}\n'
                 f'割边 {[(u, v) for u, v, _ in cut_edges]}，割容量 = {cut_cap} = 最大流',
                 fontsize=10)
    ax.set_xlim(-0.6, 5.0)
    ax.set_ylim(-0.1, 2.4)
    ax.set_aspect('equal')
    ax.axis('off')

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_random_instance(rng, n, max_edges=16):
    """
    随机生成一个小容量网络（边数不超过 max_edges）

    实现思路：在 n 个结点的有向完全图中随机抽样不重复的有序结点对，容量取
             1~20 的整数，边数控制在 max_edges 以内，便于暴力枚举割集对拍。
    功能：构造随机算例
    :param rng: numpy 随机数发生器（也可传 random.Random 风格的接口）
    :param n: 结点数
    :param max_edges: 边数上限
    :return: [(u, v, c), ...]
    """
    pairs = [(u, v) for u in range(n) for v in range(n) if u != v]
    m = min(max_edges, len(pairs))
    idx = rng.choice(len(pairs), size=m, replace=False)
    return [(pairs[int(k)][0], pairs[int(k)][1], int(rng.integers(1, 21))) for k in idx]


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 70)
    print('10.4.3 Edmonds–Karp 最大流与最小割（程序 10-14）')
    print('=' * 70)

    # ---------- 1. 教材程序 10-14 的经典算例 ----------
    print('\n[1] 教材算例（6 个结点，10 条有向边，0 为源、5 为汇）')
    res = edmonds_karp(N_NODES, SOURCE, SINK, CAP_EDGES)
    print(f'  增广轮数 {len(res["augmentations"])}，逐轮增广路与增量：')
    for k, (path, delta) in enumerate(res['augmentations'], 1):
        print(f'    第 {k} 轮: {" → ".join(map(str, path))}，Δ = {delta}')
    print(f'  最大流 |f| = {res["value"]}')
    s_side, cut_edges = min_cut_from_residual(N_NODES, SOURCE, CAP_EDGES,
                                              res['residual'])
    cut_cap = sum(c for _, _, c in cut_edges)
    print(f'  最小割 S 侧 = {sorted(s_side)}，T 侧 = '
          f'{sorted(set(range(N_NODES)) - s_side)}')
    print(f'  割边（S → T）= {cut_edges}，割容量 = {cut_cap}')
    print(f'  自检① 最大流 = 最小割容量: {res["value"] == cut_cap}'
          f'（{res["value"]} vs {cut_cap}）')
    # 割边在残量网络中必然饱和，这是定理成立的结构性原因
    saturated = all(res['residual'][u][v] == 0 and res['flow'][u][v] == c
                    for u, v, c in cut_edges)
    print(f'  自检② 割边在残量网络中全部饱和（f = c）: {saturated}')

    # ---------- 2. 流守恒与容量约束 ----------
    print('\n[2] 流的合法性逐项检查')
    for name, ok, detail in check_flow(N_NODES, SOURCE, SINK, CAP_EDGES, res['flow']):
        print(f'  {name}: {ok}' + (f'（{detail}）' if detail else ''))
    nonzero = [(u, v, res['flow'][u][v]) for u in range(N_NODES)
               for v in range(N_NODES) if res['flow'][u][v] > 0]
    print(f'  各边净流量（>0 者）: '
          f'{[(u, v, f) for u, v, f in nonzero]}')
    print(f'  源点出流合计 = {sum(res["flow"][SOURCE][v] for v in range(N_NODES))}，'
          f'汇点入流合计 = {sum(res["flow"][u][SINK] for u in range(N_NODES))}')

    # ---------- 3. 与暴力枚举最小割对拍（≤16 条边的小图） ----------
    print('\n[3] 与暴力枚举最小割对拍（30 个随机小图，每个至多 16 条边）')
    rng = np.random.default_rng(2024)
    agree, total_enum, sample = 0, 0, None
    for case in range(30):
        n = int(rng.integers(4, 7))          # 4~6 个结点，割集最多 2^4 种
        edges = make_random_instance(rng, n, max_edges=16)
        s, t = 0, n - 1
        f_value = edmonds_karp(n, s, t, edges)['value']
        b_value, b_side, cnt = brute_min_cut(n, s, t, edges)
        total_enum += cnt
        agree += (f_value == b_value)
        if case == 0:
            sample = (n, len(edges), f_value, b_value, sorted(b_side))
    print(f'  对拍结果：{agree}/30 个算例满足"最大流 = 暴力枚举的最小割容量"')
    print(f'  共枚举割 {total_enum} 个（每个算例 2^(n-2) 个 S 侧）')
    print(f'  抽样（第 1 个算例）：n = {sample[0]}，边 {sample[1]} 条，'
          f'最大流 {sample[2]}，枚举最小割 {sample[3]}，'
          f'取到最小值的一个 S 侧 {sample[4]}')

    # ---------- 4. 恢复出的割与暴力解一致（教材算例） ----------
    print('\n[4] 教材算例上，残量法恢复的割与暴力枚举是否一致')
    b_val, b_side, b_cnt = brute_min_cut(N_NODES, SOURCE, SINK, CAP_EDGES)
    print(f'  暴力枚举 {b_cnt} 个割，最小割容量 {b_val}，一个最优 S 侧 {sorted(b_side)}')
    print(f'  残量法 S 侧 {sorted(s_side)}，割容量 {cut_cap}；'
          f'容量一致: {cut_cap == b_val}')

    # ---------- 5. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'max_flow_min_cut.png')
    draw_figure(N_NODES, CAP_EDGES, res['flow'], res['value'], s_side,
                cut_edges, fig_path)
    print(f'\n[5] 图已保存: {fig_path}')
    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
