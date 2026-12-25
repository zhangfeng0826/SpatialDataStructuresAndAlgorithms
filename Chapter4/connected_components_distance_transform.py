"""
连通域标记（两遍扫描 + 并查集）与倒角距离变换（两遍扫描）
对应教材 4.10 节：程序 4-10（连通域标记）与程序 4-11（倒角距离变换）

说明：
1. 连通域标记按 4/8 邻域诱导的等价关系把前景像元聚合成斑块。第一遍行优先扫描，
   只检查已扫描的上、左（8 邻域再加左上、右上）邻居：无标签则新建，有标签则继承，
   两个不同标签相遇说明二者等价，在并查集中 union；第二遍把每个临时标签映射到
   代表元并统计面积，得到连续编号。时间 O(mn·α(mn))，空间 O(mn)。
2. 倒角距离变换把欧氏距离换成 8 邻域格图上的加权最短路：正交步花费 a、对角步
   花费 b。前向遍松弛上/左/左上/右上四个邻居，后向遍松弛下/右/右下/左下四个
   邻居，两遍合起来等价于全图最短路，时间 O(mn)。
3. 交叉验证：连通域与 BFS、scipy.ndimage.label 对拍；距离变换与 scipy 的
   cityblock（精确 L1）、edt（精确 L2）以及多源 Dijkstra 对拍，并给出
   (1,2)、(3,4)、(5,7)、(5,7,11)、(1,√2) 五种权重的"对角误差 / 最大误差"对比。
   注意两个易被说快的结论：(a) 8 邻域上 (1,√2) 只在轴向与纯对角方向精确，
   在 (2,1) 一类方向上仍高估约 8%，要精确 L2 需改用 16 邻域或精确算法；
   (b) 教材所称"5-7-11"要用到 11 的骑士步，只取 (5,7) 时最大误差为 7.7%，
   补上骑士步后降到 2.0%。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import heapq
import math
import os
import time
from collections import deque

import numpy as np
from scipy import ndimage as ndi

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 教材 4.10 的 6×6 算例：对角相接的三像元链用于区分 4 邻域与 8 邻域
GRID = np.array([
    [1, 1, 0, 0, 0, 0],
    [1, 1, 0, 0, 1, 0],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 1, 1],
], dtype=np.uint8)


class UnionFind:
    """
    并查集（不相交集合），用于动态维护临时标签之间的等价关系

    实现思路：每个标签指向一个父标签，find 沿父指针上溯并做路径压缩；
    union 固定把较大根挂到较小根下，使代表元始终是等价类中的最小编号，
    第二遍归一化时不必再比较根的大小。
    """

    def __init__(self):
        self.parent = {}  # 父指针表：临时标签 -> 父标签

    def add(self, x):
        """
        为实际出现的临时标签建立条目
        :param x: 临时标签
        :return: 无
        """
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x):
        """
        查找代表元，迭代实现并做路径压缩（避免递归深度问题）
        :param x: 待查询的标签
        :return: 该标签所在等价类的代表元
        """
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # 路径压缩
            x = self.parent[x]
        return x

    def union(self, a, b):
        """
        合并两个等价类，代表元取较小编号
        :param a: 标签 a
        :param b: 标签 b
        :return: 无
        """
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def label_components(binary, conn=4):
    """
    两遍扫描并查集连通域标记（教材程序 4-10）

    实现思路：第一遍按行优先顺序扫描，对前景像元收集已扫描邻居的标签：
             全为背景则分配新标签；否则继承最小编号，并将其余不同标签 union。
             第二遍把临时标签替换为其代表元（等价类最小编号），同时累计面积。
    功能：按指定邻接规则对二值栅格做连通域标记
    :param binary: 二维二值数组，非零视为前景
    :param conn: 邻接规则，取 4 或 8
    :return: (标签图，0 为背景；字典 {最终标签: 像元数})
    """
    rows, cols = binary.shape
    uf = UnionFind()
    tmp = np.zeros((rows, cols), dtype=int)
    nxt = 1
    for r in range(rows):
        for c in range(cols):
            if binary[r, c] == 0:
                continue
            # 只收集已扫描过的邻居：上、左；8 邻域再补左上、右上
            nb = [tmp[r - 1, c]] if r > 0 else [0]
            nb.append(tmp[r, c - 1] if c > 0 else 0)
            if conn == 8:
                if r > 0 and c > 0:
                    nb.append(tmp[r - 1, c - 1])
                if r > 0 and c + 1 < cols:
                    nb.append(tmp[r - 1, c + 1])
            pos = [v for v in nb if v > 0]
            if not pos:
                uf.add(nxt)
                tmp[r, c] = nxt
                nxt += 1
            else:
                m = min(pos)
                tmp[r, c] = m
                for v in pos:
                    if v != m:
                        uf.union(m, v)  # 情形 4：两个标签实际上等价

    # 第二遍：代表元归一化并统计面积
    rep = {}
    for lab in range(1, nxt):
        root = uf.find(lab)
        rep[root] = min(rep.get(root, lab), lab)
    out = np.zeros_like(tmp)
    areas = {}
    for r in range(rows):
        for c in range(cols):
            if tmp[r, c] > 0:
                lab = rep[uf.find(tmp[r, c])]
                out[r, c] = lab
                areas[lab] = areas.get(lab, 0) + 1
    return out, areas


def label_bfs(binary, conn=4):
    """
    逐像元 BFS 连通域标记，作为两遍扫描的参考实现

    实现思路：顺序扫描，遇到未标记的前景像元就以它为种子做一次 BFS，
             队列中每个像元向 conn 规定的邻居扩展。
    功能：求连通域标记（与 label_components 的划分应完全一致）
    :param binary: 二维二值数组
    :param conn: 邻接规则，取 4 或 8
    :return: 标签图，编号按种子出现顺序递增
    """
    rows, cols = binary.shape
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conn == 8:
        offs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    out = np.zeros((rows, cols), dtype=int)
    lab = 0
    for r in range(rows):
        for c in range(cols):
            if binary[r, c] and out[r, c] == 0:
                lab += 1
                q = deque([(r, c)])
                out[r, c] = lab
                while q:
                    i, j = q.popleft()
                    for di, dj in offs:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < rows and 0 <= nj < cols and binary[ni, nj] and out[ni, nj] == 0:
                            out[ni, nj] = lab
                            q.append((ni, nj))
    return out


def same_partition(lab_a, lab_b):
    """
    判断两幅标签图是否给出同一划分（编号可以不同）

    实现思路：先比较前景掩膜是否一致，再检查标签映射 a->b 是否为双射，
             单值且可逆即说明每个 a 类恰好对应一个 b 类。
    功能：标签图等价性判定
    :param lab_a: 标签图 A
    :param lab_b: 标签图 B
    :return: True 表示二者划分完全相同
    """
    if not np.array_equal(lab_a > 0, lab_b > 0):
        return False
    forward, backward = {}, {}
    for a, b in zip(lab_a.ravel(), lab_b.ravel()):
        if a == 0:
            continue
        if forward.setdefault(a, b) != b or backward.setdefault(b, a) != a:
            return False
    return True


def chamfer_distance(seeds, a=5, b=7, c=None):
    """
    倒角距离变换（教材程序 4-11）：两遍扫描，可切换权重

    实现思路：种子像元距离置 0、其余置无穷大；前向遍按式 (4-21) 用上、左、
             左上、右上四个已访问邻居松弛，后向遍按式 (4-22) 用下、右、
             右下、左下四个邻居松弛；两遍之后任一最短路径的"向下前缀 +
             向上后缀"分解都被覆盖，故结果即 8 邻域加权图上的最短路。
             若给出 c，再补上 8 个"骑士步"（|Δr|,|Δc| = 2,1 或 1,2），
             即把 8 邻域扩展为 16 邻域，这才是完整的 5-7-11 倒角：
             11 对应 (2,1) 方向，用于压掉 8 邻域在 22.5° 附近的过度绕行。
    功能：计算每个像元到最近种子的倒角距离
    :param seeds: 二维数组，非零像元为种子集 S
    :param a: 正交步权重
    :param b: 对角步权重
    :param c: 骑士步权重，None 表示只用 8 邻域
    :return: 与 seeds 同形状的距离场（float）
    """
    rows, cols = seeds.shape
    inf = 10 ** 9
    D = np.where(seeds > 0, 0.0, float(inf))
    # 前向遍只松弛行号不大于当前的邻居，后向遍相反（保证扫描序无环）
    forward = [(-1, 0, a), (0, -1, a), (-1, -1, b), (-1, 1, b)]
    backward = [(1, 0, a), (0, 1, a), (1, 1, b), (1, -1, b)]
    if c is not None:
        forward += [(-2, -1, c), (-2, 1, c), (-1, -2, c), (-1, 2, c)]
        backward += [(2, 1, c), (2, -1, c), (1, 2, c), (1, -2, c)]
    for offsets, rev in ((forward, False), (backward, True)):
        row_range = range(rows - 1, -1, -1) if rev else range(rows)
        col_range = range(cols - 1, -1, -1) if rev else range(cols)
        for r in row_range:
            for col in col_range:
                cur = D[r, col]
                for dr, dc, w in offsets:
                    nr, nc = r + dr, col + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        v = D[nr, nc] + w
                        if v < cur:
                            cur = v
                D[r, col] = cur
    return D


def distance_brute_force(seeds):
    """
    暴力欧氏距离变换，直接按式 (4-19) 枚举全部种子，仅用于小算例校验

    实现思路：对每个像元遍历所有种子像元求最小欧氏距离，复杂度 O(mn|S|)。
    功能：给出精确 L2 距离场
    :param seeds: 二维数组，非零像元为种子集 S
    :return: 精确欧氏距离场
    """
    rows, cols = seeds.shape
    sr, sc = np.nonzero(seeds)
    rr, cc = np.mgrid[0:rows, 0:cols]
    D = np.full((rows, cols), np.inf)
    for i, j in zip(sr, sc):
        np.minimum(D, np.hypot(rr - i, cc - j), out=D)
    return D


def dijkstra_distance(seeds, a=5, b=7, c=None):
    """
    多源 Dijkstra 参考实现：直接在 8 或 16 邻域加权图上求最短路

    实现思路：把所有种子作为多源初值入堆，按当前距离出堆并向邻域松弛。
             倒角两遍扫描本质上是利用了"行号单调"这一拓扑序，本函数则
             不依赖扫描序，任何邻域掩模都可用，故适合作校验的基准。
    功能：给出加权邻域图上的最短路径距离，用于验证两遍扫描是否已收敛
    :param seeds: 二维数组，非零像元为种子集 S
    :param a: 正交步权重
    :param b: 对角步权重
    :param c: 骑士步权重，None 表示 8 邻域
    :return: 与 seeds 同形状的距离场
    """
    rows, cols = seeds.shape
    moves = [(-1, 0, a), (1, 0, a), (0, -1, a), (0, 1, a),
             (-1, -1, b), (-1, 1, b), (1, -1, b), (1, 1, b)]
    if c is not None:
        moves += [(-2, -1, c), (-2, 1, c), (-1, -2, c), (-1, 2, c),
                  (2, -1, c), (2, 1, c), (1, -2, c), (1, 2, c)]
    D = np.full((rows, cols), np.inf)
    heap = []
    for r, col in zip(*np.nonzero(seeds)):
        D[r, col] = 0.0
        heap.append((0.0, r, col))
    heapq.heapify(heap)
    while heap:
        d, r, col = heapq.heappop(heap)
        if d > D[r, col]:
            continue
        for dr, dc, w in moves:
            nr, nc = r + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols and d + w < D[nr, nc]:
                D[nr, nc] = d + w
                heapq.heappush(heap, (d + w, nr, nc))
    return D


def make_blobs(rows=64, cols=64, seed=2024):
    """
    合成一幅含斑块、孔洞与对角链的二值栅格，用于连通域演示

    实现思路：固定随机种子撒若干矩形与随机点，再人为加一条对角相接的像元链，
             使 4 邻域与 8 邻域的标记结果明显不同。
    功能：生成二值测试栅格
    :param rows: 行数
    :param cols: 列数
    :param seed: 随机种子，保证可重复
    :return: uint8 二值数组
    """
    rng = np.random.default_rng(seed)
    g = np.zeros((rows, cols), dtype=np.uint8)
    # 若干实心矩形斑块
    for _ in range(6):
        r0, c0 = rng.integers(0, rows - 12), rng.integers(0, cols - 12)
        h, w = rng.integers(5, 13), rng.integers(5, 13)
        g[r0:r0 + h, c0:c0 + w] = 1
    # 对角相接的像元链（4 邻域下每格独立，8 邻域下连成一条）
    for k in range(10):
        g[5 + k, 5 + k] = 1
    # 稀疏噪点
    g[rng.random((rows, cols)) < 0.03] = 1
    return g


def draw_figure(blobs, lab8, seeds, D, path):
    """
    绘制连通域着色图与倒角距离场

    实现思路：左图按标签着色并叠加前景边界，右图用 imshow + 等距线表示距离场，
             同时标出种子位置，便于观察"距离从种子向外递增"。
    功能：输出一张两联图并保存为 png
    :param blobs: 二值栅格
    :param lab8: 8 邻域标签图
    :param seeds: 种子栅格
    :param D: 倒角距离场
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    cmap = plt.get_cmap('tab20')
    masked = np.ma.masked_where(lab8 == 0, lab8)
    axes[0].imshow(masked, cmap=cmap, interpolation='nearest')
    axes[0].contour(blobs, levels=[0.5], colors='k', linewidths=0.6)
    axes[0].set_title(f'8 邻域连通域标记：{len(np.unique(lab8)) - 1} 个斑块')
    axes[0].set_xlabel('列号 c')
    axes[0].set_ylabel('行号 r')

    im = axes[1].imshow(D, cmap='viridis')
    axes[1].contour(D, levels=4, colors='w', linewidths=0.6, alpha=0.7)
    sr, sc = np.nonzero(seeds)
    axes[1].plot(sc, sr, 'r.', markersize=3, label='种子像元')
    axes[1].set_title('5-7-11 倒角距离场（白线为等距线）')
    axes[1].set_xlabel('列号 c')
    axes[1].set_ylabel('行号 r')
    axes[1].legend(loc='upper right', fontsize=8)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label='倒角距离')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 64)
    print('4.10 连通域标记与倒角距离变换')
    print('=' * 64)

    # ---------- 1. 教材 6×6 算例：4 邻域 5 个域，8 邻域 3 个域 ----------
    print('\n[1] 教材 6×6 算例')
    for conn in (4, 8):
        labs, areas = label_components(GRID, conn)
        print(f'  {conn}-邻域：连通域 {len(areas)} 个，面积 {areas}')
        print(labs)

    # ---------- 2. 与 BFS、scipy 对拍 ----------
    print('\n[2] 三套实现交叉验证（随机 128×128 二值栅格，密度 0.45）')
    rng = np.random.default_rng(7)
    rand_bin = (rng.random((128, 128)) < 0.45).astype(np.uint8)
    # scipy 的 4 邻域结构：仅上下左右相连
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    for conn in (4, 8):
        labs, areas = label_components(rand_bin, conn)
        ref = label_bfs(rand_bin, conn)
        struct = struct4 if conn == 4 else np.ones((3, 3), dtype=int)
        scipy_lab, scipy_n = ndi.label(rand_bin, structure=struct)
        print(f'  {conn}-邻域：两遍扫描 {len(areas)} 个，BFS {len(np.unique(ref)) - 1} 个，'
              f'scipy {scipy_n} 个')
        print(f'    与 BFS 划分一致: {same_partition(labs, ref)}；'
              f'与 scipy 划分一致: {same_partition(labs, scipy_lab)}；'
              f'面积总和 = 前景像元数: {sum(areas.values()) == int(rand_bin.sum())}')

    # ---------- 3. 倒角距离变换与精确距离对拍 ----------
    print('\n[3] 倒角距离变换的权重与精度（随机 96×96，种子比例 2%）')
    seed_grid = (rng.random((96, 96)) < 0.02).astype(np.uint8)
    seed_grid[48, :] = 1  # 加一条水平道路，使种子分布不均匀
    exact = ndi.distance_transform_edt(seed_grid == 0)  # 精确欧氏距离
    l1 = ndi.distance_transform_cdt(1 - seed_grid, metric='taxicab') * 1.0  # 精确 L1
    print('  权重        对角误差   最大误差   平均绝对误差   对照度量')
    for name, a, b, c in (('(1,2)', 1, 2, None), ('(3,4)', 3, 4, None),
                          ('(5,7)', 5, 7, None), ('(5,7,11)', 5, 7, 11),
                          ('(1,√2)', 1, math.sqrt(2), None)):
        # 倒角距离的量纲是"正交步数 × a"，除以 a 后才是像元步数
        D_cell = chamfer_distance(seed_grid, a, b, c) / a
        # (1,2) 对应的度量是精确 L1，其余与精确 L2 比较
        ref = l1 if (a, b) == (1, 2) else exact
        mask = ref > 0
        rel = (D_cell[mask] - ref[mask]) / ref[mask]
        # 纯对角方向的相对误差 (b - √2·a)/(√2·a)，与表 4-3 的口径一致
        diag = (b / (math.sqrt(2) * a) - 1) * 100
        print(f'  {name:<10} {diag:7.2f}% {rel.max() * 100:8.2f}% '
              f'{np.abs(rel).mean() * 100:10.2f}%   {"L1" if (a, b) == (1, 2) else "L2"}')

    # 种子处距离必须为 0，这是倒角实现正确性的快速自检
    D57 = chamfer_distance(seed_grid, 5, 7)
    print(f'  种子处距离全为 0（程序 4-11 的自检条件）: {bool(np.all(D57[seed_grid > 0] == 0))}')
    # (1,2) 与 scipy 的 cityblock 逐像元完全一致，说明"对角走两步 = 绕行两步"
    print(f'  (1,2) 与 scipy cityblock 逐像元完全一致: '
          f'{np.allclose(chamfer_distance(seed_grid, 1, 2), l1)}')

    # 两遍扫描是否等价于全图最短路：与多源 Dijkstra 对拍（8 邻域与 16 邻域各一组）
    small = np.zeros((24, 24), dtype=np.uint8)
    small[2, 3] = small[9, 8] = small[20, 20] = 1
    for c in (None, 11):
        two_pass = chamfer_distance(small, 5, 7, c)
        shortest = dijkstra_distance(small, 5, 7, c)
        print(f'  24×24 算例 c={"无" if c is None else c}：两遍扫描与 Dijkstra 最大偏差 '
              f'{np.max(np.abs(two_pass - shortest)):.2e}')

    # (1,√2) 只在轴向与纯对角方向精确，其余方向会超出真实欧氏距离
    brute = distance_brute_force(small)
    dev = chamfer_distance(small, 1, math.sqrt(2)) - brute
    idx = np.unravel_index(np.argmax(dev), dev.shape)
    print(f'  (1,√2) 相对暴力枚举的最大高估: {dev.max():.2f} 像元'
          f'（该像元 +{dev[idx] / brute[idx] * 100:.2f}%）；原因：8 邻域只能沿 '
          f'8 个方向走，(2,1) 方向须 1+√2={1 + math.sqrt(2):.3f} > √5={math.sqrt(5):.3f}')

    # ---------- 4. 复杂度实测 ----------
    print('\n[4] 复杂度实测（512×512，密度 0.5）')
    big = (rng.random((512, 512)) < 0.5).astype(np.uint8)
    t0 = time.perf_counter()
    label_components(big, 8)
    t_label = time.perf_counter() - t0
    t0 = time.perf_counter()
    chamfer_distance(big, 5, 7)
    t_chamfer = time.perf_counter() - t0
    print(f'  两遍扫描标记（纯 Python）耗时 {t_label * 1000:.0f} ms')
    print(f'  两遍扫描倒角距离（纯 Python）耗时 {t_chamfer * 1000:.0f} ms')
    t0 = time.perf_counter()
    ndi.label(big, structure=np.ones((3, 3), dtype=int))
    print(f'  scipy.ndi.label（C 实现）耗时 {(time.perf_counter() - t0) * 1000:.1f} ms'
          f'，说明常数因子差在实现语言而非算法')

    # ---------- 5. 出图 ----------
    blobs = make_blobs()
    lab8, areas8 = label_components(blobs, 8)
    lab4, areas4 = label_components(blobs, 4)
    seed_fig = np.zeros((200, 200), dtype=np.uint8)
    seed_fig[40, 20:180] = 1
    seed_fig[40:160, 100] = 1
    seed_fig[150, 150] = 1
    D_fig = chamfer_distance(seed_fig, 5, 7, 11)
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'connected_components_distance_transform.png')
    draw_figure(blobs, lab8, seed_fig, D_fig, fig_path)
    print(f'\n[5] 斑块演示：4-邻域 {len(areas4)} 个域，8-邻域 {len(areas8)} 个域 '
          f'（对角链在 4 邻域下被拆开）')
    print(f'  图已保存: {fig_path}')

    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
