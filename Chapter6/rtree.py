"""
R 树的构建、范围查询与最近邻查询，兼与 k-d 树、暴力遍历对照
对应教材 6.5 节（程序 6-9）与 6.6 节（空间索引的工程选型）

说明：
1. R 树用 MBR（最小外接矩形）把点、线、面统一成"带范围的对象"：叶结点项存
   (MBR, OID, 几何)，非叶结点项存 (MBR, 子结点指针)。插入时按面积增量
   expand(A,E)=area(A∪E)-area(A) 选择子树，叶满则二次分裂（先按浪费面积
   waste=area(MBR(E1,E2))-area(E1)-area(E2) 选两个种子，再按面积增量差逐项分配），
   并沿插入路径向上刷新祖先 MBR（AdjustTree）。
2. 范围查询是两阶段："过滤"只比 MBR（R 树能做的部分），"精炼"才做真实几何
   相交判定（本章 6.1.2）。本文件用线段对象统计过滤率 η=|候选|/n。
3. 6.6 的选型结论用实测支撑：同一批点在 R 树、平衡 k-d 树与暴力遍历上的
   建树与查询耗时做表，点数据 + 最近邻走 k-d 树，带范围的对象 + 动态更新走 R 树。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import heapq
import math
import os
import sys
import time

import numpy as np

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 让同目录的 point.py、kdtree.py 可以被导入（不论从哪个工作目录运行本文件）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kdtree  # noqa: E402  同目录的 k-d 树实现，用作选型对照
from kdtree import build_avl_kdtree, search_rectangle  # noqa: E402
from point import Point  # noqa: E402


# ---------------- MBR 基本运算（教材 6.5.2 的式 (6-11)、(6-13)、(6-14)） ----------------
def union_mbr(a, b):
    """
    求两个 MBR 的联合外接矩形
    :param a: (xmin, ymin, xmax, ymax)
    :param b: (xmin, ymin, xmax, ymax)
    :return: 联合 MBR
    """
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def mbr_area(a):
    """
    求 MBR 面积（退化为点或线时为 0）
    :param a: MBR
    :return: 面积
    """
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def expand_area(a, b):
    """
    式 (6-13)：矩形 a 吸收矩形 b 的面积增量
    :param a: 已有 MBR
    :param b: 待纳入的 MBR
    :return: 面积增量
    """
    return mbr_area(union_mbr(a, b)) - mbr_area(a)


def mbr_intersects(a, b):
    """
    两个 MBR 是否相交（闭区间，边界相接算相交）
    :param a: MBR
    :param b: MBR
    :return: True 表示相交
    """
    return max(a[0], b[0]) <= min(a[2], b[2]) and max(a[1], b[1]) <= min(a[3], b[3])


def min_dist_point_mbr(q, a):
    """
    点到 MBR 的最小距离（式 (6-11)），作为最近邻分支限界的下界
    :param q: 查询点 (x, y)
    :param a: MBR
    :return: 距离
    """
    dx = max(a[0] - q[0], 0.0, q[0] - a[2])
    dy = max(a[1] - q[1], 0.0, q[1] - a[3])
    return math.hypot(dx, dy)


def geom_mbr(geom):
    """
    由坐标点序列（折线、闭合环或单点）求 MBR
    :param geom: [(x, y), ...]
    :return: (xmin, ymin, xmax, ymax)
    """
    xs = [p[0] for p in geom]
    ys = [p[1] for p in geom]
    return (min(xs), min(ys), max(xs), max(ys))


class RNode:
    """
    R 树结点类

    实现思路：叶结点与非叶结点共用同一结构，靠 leaf 标志区分 items 的含义；
             mbr 缓存本结点全部项的联合外接矩形，供上层选择子树与剪枝使用。
    """

    def __init__(self, leaf=True):
        self.leaf = leaf
        self.items = []   # 叶: (mbr, oid, geom)；非叶: (mbr, child)
        self.mbr = None   # 结点自身的 MBR


class RTree:
    """
    R 树类（二次分裂）

    实现思路：m 为结点项数下界、M 为上界；插入按面积增量选路、溢出二次分裂、
             并沿路径刷新祖先 MBR；查询用显式栈只下探 MBR 相交的子树。
    """

    def __init__(self, m=2, M=4):
        self.m, self.M = m, M
        self.root = RNode(leaf=True)

    def _refresh(self, node):
        """
        重算结点 MBR（等于全部项 MBR 的并）
        :param node: 结点
        :return: 无
        """
        node.mbr = node.items[0][0]
        for it in node.items[1:]:
            node.mbr = union_mbr(node.mbr, it[0])

    def _choose_child(self, node, mbr):
        """
        选择子树：面积增量最小者优先，增量相同则取原面积较小者
        :param node: 当前非叶结点
        :param mbr: 待插入项的 MBR
        :return: 选中的子结点
        """
        return min(node.items, key=lambda it: (expand_area(it[0], mbr), mbr_area(it[0])))[1]

    def _quadratic_split(self, items):
        """
        二次分裂：按式 (6-14) 选两个种子，再按面积增量差逐项分配
        :param items: 溢出结点的全部项（共 M+1 项）
        :return: (第一组, 第二组)
        """
        seed_i, seed_j, worst = 0, 1, -float('inf')
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i][0], items[j][0]
                waste = mbr_area(union_mbr(a, b)) - mbr_area(a) - mbr_area(b)
                if waste > worst:
                    seed_i, seed_j, worst = i, j, waste
        g1 = [items[seed_i]]
        g2 = [items[seed_j]]
        left = [it for k, it in enumerate(items) if k not in (seed_i, seed_j)]
        m1, m2 = g1[0][0], g2[0][0]
        limit = len(items) - self.m  # 一组达到此数即须停止，保证另一组不低于下界 m
        while left:
            if len(g1) >= limit:
                g2.extend(left)
                break
            if len(g2) >= limit:
                g1.extend(left)
                break
            best_k, to_g1, best_diff = 0, True, -float('inf')
            for k, it in enumerate(left):
                d1, d2 = expand_area(m1, it[0]), expand_area(m2, it[0])
                if abs(d1 - d2) > best_diff:
                    best_diff, best_k, to_g1 = abs(d1 - d2), k, (d1 < d2)
            chosen = left.pop(best_k)
            if to_g1:
                g1.append(chosen)
                m1 = union_mbr(m1, chosen[0])
            else:
                g2.append(chosen)
                m2 = union_mbr(m2, chosen[0])
        return g1, g2

    def _split_node(self, node):
        """
        把溢出结点分裂为两个同层结点
        :param node: 溢出结点
        :return: (新结点 1, 新结点 2)
        """
        g1, g2 = self._quadratic_split(node.items)
        s1, s2 = RNode(node.leaf), RNode(node.leaf)
        s1.items, s2.items = g1, g2
        self._refresh(s1)
        self._refresh(s2)
        return s1, s2

    def insert(self, oid, geom):
        """
        插入一个对象（教材 6.5.2 的三步：选子树、插叶项、溢出分裂）
        :param oid: 对象标识
        :param geom: 几何，为 [(x, y), ...] 的坐标序列
        :return: 无
        """
        entry = (geom_mbr(geom), oid, geom)
        path = []                    # (父结点, 子结点)，用于回溯刷新 MBR
        node = self.root
        while not node.leaf:
            child = self._choose_child(node, entry[0])
            path.append((node, child))
            node = child
        node.items.append(entry)
        self._refresh(node)
        while True:
            if len(node.items) <= self.M:
                # AdjustTree：自底向上替换父项中的子 MBR 并刷新父结点
                for parent, child in reversed(path):
                    for k, it in enumerate(parent.items):
                        if it[1] is child:
                            parent.items[k] = (child.mbr, child)
                            break
                    self._refresh(parent)
                return
            s1, s2 = self._split_node(node)
            if not path:
                root = RNode(leaf=False)
                root.items = [(s1.mbr, s1), (s2.mbr, s2)]
                self._refresh(root)
                self.root = root
                return
            parent, _ = path.pop()
            parent.items = [it for it in parent.items if it[1] is not node]
            parent.items.extend([(s1.mbr, s1), (s2.mbr, s2)])
            self._refresh(parent)
            node = parent           # 父结点若也溢出，由下一轮继续向上分裂

    def range_query(self, qrect):
        """
        范围查询的过滤阶段：返回 MBR 与查询矩形相交的候选 OID
        :param qrect: 查询矩形 (xmin, ymin, xmax, ymax)
        :return: 候选 OID 列表
        """
        out = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if not mbr_intersects(node.mbr, qrect):
                continue
            for it in node.items:
                if node.leaf:
                    if mbr_intersects(it[0], qrect):
                        out.append(it[1])
                elif mbr_intersects(it[0], qrect):
                    stack.append(it[1])
        return out

    def nearest(self, q, k=1):
        """
        分支限界最近邻：以点到 MBR 的最小距离为下界，按下界升序扩展
        :param q: 查询点 (x, y)
        :param k: 返回前 k 个
        :return: [(MBR 距离, OID, 几何), ...]
        """
        heap = [(min_dist_point_mbr(q, self.root.mbr), 0, self.root)]
        results, counter = [], 0
        while heap:
            dmin, _, node = heapq.heappop(heap)
            if len(results) >= k and dmin >= results[-1][0]:
                break
            if node.leaf:
                for it in node.items:
                    results.append((min_dist_point_mbr(q, it[0]), it[1], it[2]))
                results.sort(key=lambda t: t[0])
                results = results[:k]
            else:
                for it in node.items:
                    counter += 1
                    heapq.heappush(heap, (min_dist_point_mbr(q, it[0]), counter, it[1]))
        return results

    def height(self):
        """
        树高：自根沿最左子结点下探到叶的层数
        :return: 层数（只有根时为 1）
        """
        h, node = 1, self.root
        while not node.leaf:
            h += 1
            node = node.items[0][1]
        return h

    def node_count(self):
        """
        结点总数
        :return: 结点个数
        """
        n, stack = 0, [self.root]
        while stack:
            node = stack.pop()
            n += 1
            if not node.leaf:
                stack.extend(it[1] for it in node.items)
        return n

    def check_invariants(self):
        """
        自检 R 树的结构不变量

        实现思路：逐层遍历，检查 (1) 父项 MBR 与子结点 MBR 一致，
                 (2) 所有叶结点等深，(3) 除根外结点项数落在 [m, M]。
        功能：返回问题列表，空表示结构正确
        :return: 问题描述列表
        """
        problems = []
        leaf_depth = set()
        stack = [(self.root, 1)]
        while stack:
            node, depth = stack.pop()
            if node is not self.root and not (self.m <= len(node.items) <= self.M):
                problems.append(f'层 {depth} 的结点项数 {len(node.items)} 越界')
            if node.leaf:
                leaf_depth.add(depth)
            else:
                for it in node.items:
                    child = it[1]
                    if it[0] != child.mbr:
                        problems.append(f'层 {depth} 的父项 MBR 与子结点不一致')
                    stack.append((child, depth + 1))
        if len(leaf_depth) > 1:
            problems.append(f'叶结点不等深：{sorted(leaf_depth)}')
        return problems


def seg_rect_intersect(p, q, rect):
    """
    线段与轴对齐矩形是否相交（Liang-Barsky 裁剪）

    实现思路：把线段写成参数式 p+t(q-p)，用四个半平面约束求参数区间 [t0,t1]，
             区间非空即相交；该函数是范围查询的"精炼"阶段。
    功能：判断线段是否穿过查询矩形
    :param p: 线段端点 1 (x, y)
    :param q: 线段端点 2 (x, y)
    :param rect: (xmin, ymin, xmax, ymax)
    :return: True 表示相交（含端点落在矩形内）
    """
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for pk, qk in ((-dx, p[0] - rect[0]), (dx, rect[2] - p[0]),
                   (-dy, p[1] - rect[1]), (dy, rect[3] - p[1])):
        if pk == 0:
            if qk < 0:
                return False
        else:
            r = qk / pk
            if pk < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return False
    return True


def brute_range(objs, qrect):
    """
    暴力范围查询：逐个对象比较 MBR
    :param objs: [(oid, geom), ...]
    :param qrect: 查询矩形
    :return: 候选 OID 列表
    """
    return [oid for oid, geom in objs if mbr_intersects(geom_mbr(geom), qrect)]


def draw_figure(objs, tree, qrect, cand, exact, path):
    """
    绘制 R 树的 MBR 层次与一次范围查询的过滤—精炼结果

    实现思路：左图叠加根结点与第二层 MBR，右图画出查询矩形、候选 MBR 与
             精炼后真正相交的线段，直观呈现"过滤"与"精炼"的差别。
    功能：输出两联图并保存 png
    :param objs: [(oid, geom), ...]
    :param tree: 已建好的 R 树
    :param qrect: 查询矩形
    :param cand: 候选 OID 集合
    :param exact: 精炼后相交的 OID 集合
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax in axes:
        for oid, geom in objs:
            ax.plot([geom[0][0], geom[1][0]], [geom[0][1], geom[1][1]],
                    color='#bdbdbd', lw=0.9, zorder=1)

    # 左图：根与第二层 MBR
    ax = axes[0]
    for it in tree.root.items:
        child = it[1]
        ax.add_patch(Rectangle((child.mbr[0], child.mbr[1]),
                               child.mbr[2] - child.mbr[0], child.mbr[3] - child.mbr[1],
                               fill=False, ec='#2c7fb8', lw=1.0, zorder=2))
        if not child.leaf:
            for it2 in child.items:
                m = it2[0]
                ax.add_patch(Rectangle((m[0], m[1]), m[2] - m[0], m[3] - m[1],
                                       fill=False, ec='#41ab5d', lw=0.7, ls='--', zorder=2))
    rm = tree.root.mbr
    ax.add_patch(Rectangle((rm[0], rm[1]), rm[2] - rm[0], rm[3] - rm[1],
                           fill=False, ec='#d7301f', lw=2.0, zorder=3))
    ax.set_title(f'R 树 MBR 层次（n={len(objs)}，树高 {tree.height()}，'
                 f'结点 {tree.node_count()}）', fontsize=10)
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # 右图：过滤—精炼（放大到查询区域附近，否则候选线段看不清）
    ax = axes[1]
    for oid, geom in objs:
        if oid in cand:
            ax.plot([geom[0][0], geom[1][0]], [geom[0][1], geom[1][1]],
                    color='#ef8a62', lw=2.2, zorder=4)
    for oid, geom in objs:
        if oid in exact:
            ax.plot([geom[0][0], geom[1][0]], [geom[0][1], geom[1][1]],
                    color='#d7301f', lw=1.6, zorder=5)
    ax.add_patch(Rectangle((qrect[0], qrect[1]), qrect[2] - qrect[0],
                           qrect[3] - qrect[1], fill=True, fc='#41ab5d',
                           alpha=0.18, ec='#238b45', lw=2.2, zorder=6))
    handles = [Rectangle((0, 0), 1, 1, fill=False, ec='#238b45', lw=2.0),
               plt.Line2D([], [], color='#ef8a62', lw=2.2),
               plt.Line2D([], [], color='#d7301f', lw=1.6)]
    ax.legend(handles, [f'查询矩形', f'过滤候选 {len(cand)} 条',
                        f'精炼后真相交 {len(exact)} 条'],
              loc='upper right', fontsize=8, framealpha=0.9)
    pad_x = max(8.0, (qrect[2] - qrect[0]) * 0.6)
    pad_y = max(8.0, (qrect[3] - qrect[1]) * 0.6)
    ax.set_xlim(qrect[0] - pad_x, qrect[2] + pad_x)
    ax.set_ylim(qrect[1] - pad_y, qrect[3] + pad_y)
    ax.set_title(f'过滤得 {len(cand)} 个候选，精炼后 {len(exact)} 个真相交'
                 f'（η={len(cand) / len(objs):.1%}）', fontsize=10)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 70)
    print('6.5 R 树与 6.6 空间索引选型')
    print('=' * 70)

    # ---------- 1. 教材 6-9 的六个对象算例 ----------
    print('\n[1] 教材程序 6-9 的六对象算例（m=2, M=4）')
    objs6 = [
        ('O1', [(1, 1), (4, 1), (4, 3), (1, 3)]),
        ('O2', [(5, 2), (9, 2), (9, 5), (5, 5)]),
        ('O3', [(1, 6), (8, 7)]),
        ('O4', [(12, 3), (16, 3), (16, 6), (12, 6)]),
        ('O5', [(13, 7), (18, 9)]),
        ('O6', [(12, 9), (16, 9), (16, 12), (12, 12)]),
    ]
    demo = RTree(m=2, M=4)
    for oid, geom in objs6:
        demo.insert(oid, geom)
    q6 = (3.0, 2.0, 10.0, 6.0)
    print(f'  范围查询 {q6} 候选: {sorted(demo.range_query(q6))}')
    print(f'  暴力对照:            {sorted(brute_range(objs6, q6))}')
    print(f'  最近邻 k=2 @(6,4): {[(round(d, 3), oid) for d, oid, _ in demo.nearest((6.0, 4.0), k=2)]}')

    # ---------- 2. 随机线段：结构不变量与过滤—精炼 ----------
    print('\n[2] 500 条随机线段（m=4, M=8）')
    rng = np.random.default_rng(2024)
    n_seg = 500
    objs = []
    for i in range(n_seg):
        p = rng.uniform(0, 100, 2)
        ang = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(8, 25)  # 斜长线段的 MBR 很松，正好暴露"过滤"的代价
        q = p + length * np.array([math.cos(ang), math.sin(ang)])
        objs.append((i, [tuple(p), tuple(q)]))

    tree = RTree(m=4, M=8)
    t0 = time.perf_counter()
    for oid, geom in objs:
        tree.insert(oid, geom)
    build_ms = (time.perf_counter() - t0) * 1000
    problems = tree.check_invariants()
    visits = [0]
    print(f'  建树耗时 {build_ms:.0f} ms，树高 {tree.height()}，结点 {tree.node_count()} 个')
    print(f'  结构不变量自检: {"通过（父项 MBR 一致、叶等深、项数在 [m,M]）" if not problems else problems}')

    # 随机查询：候选（过滤）与真相交（精炼）
    qrects = []
    ratio = []
    for _ in range(200):
        x, y = rng.uniform(0, 90, 2)
        w, h = rng.uniform(3, 12, 2)
        qr = (x, y, x + w, y + h)
        qrects.append(qr)
        cand = set(tree.range_query(qr))
        ref = set(brute_range(objs, qr))
        assert cand == ref, 'R 树候选集与暴力解不一致'
        ratio.append(len(cand) / n_seg)
    print(f'  200 次随机查询：候选集与暴力解完全一致；平均候选比例 η={np.mean(ratio):.1%}'
          f'（即剪掉 {1 - np.mean(ratio):.1%} 的对象，越小说明 MBR 剪枝越有效）')

    qx = (30.0, 30.0, 45.0, 42.0)
    cand = set(tree.range_query(qx))
    exact = {oid for oid, geom in objs
             if oid in cand and seg_rect_intersect(geom[0], geom[1], qx)}
    print(f'  典型查询 {qx}: 候选 {len(cand)} 条 → 精炼后 {len(exact)} 条'
          f'（多出的 {len(cand) - len(exact)} 条是"只有 MBR 相交"的假阳性，'
          f'必须靠精炼阶段剔除）')

    # ---------- 3. 与 k-d 树、暴力遍历的选型对照 ----------
    print('\n[3] 选型实测：2000 个点 × 200 次范围查询')
    n_pt, n_q = 2000, 200
    pts = rng.uniform(0, 100, (n_pt, 2))
    queries = []
    for _ in range(n_q):
        x, y = rng.uniform(0, 90, 2)
        queries.append((x, y, x + 6, y + 6))
    pt_objs = [(i, [(float(pts[i, 0]), float(pts[i, 1]))]) for i in range(n_pt)]
    pt_keys = {(float(pts[i, 0]), float(pts[i, 1])): i for i in range(n_pt)}

    # R 树
    t0 = time.perf_counter()
    rtree = RTree(m=4, M=8)
    for oid, geom in pt_objs:
        rtree.insert(oid, geom)
    t_rtree_build = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    rtree_res = [sorted(rtree.range_query(qr)) for qr in queries]
    t_rtree_q = (time.perf_counter() - t0) * 1000

    # 平衡 k-d 树（同目录 kdtree.py）
    t0 = time.perf_counter()
    kd_root = build_avl_kdtree([Point(float(x), float(y)) for x, y in pts], 0)
    t_kd_build = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    kd_res = []
    for qr in queries:
        found = []
        rect = [[qr[0], qr[1]], [qr[2], qr[3]]]
        search_rectangle(kd_root, rect, 0, found)
        kd_res.append(sorted(pt_keys[(p.x, p.y)] for p in found))
    t_kd_q = (time.perf_counter() - t0) * 1000

    # 暴力遍历
    t0 = time.perf_counter()
    bf_res = [sorted(brute_range(pt_objs, qr)) for qr in queries]
    t_bf_q = (time.perf_counter() - t0) * 1000

    print(f'  {"结构":<10}{"建树(ms)":>10}{"200 次查询(ms)":>16}{"单查询(µs)":>12}'
          f'{"与暴力解一致":>14}')
    for name, tb, tq, res in (('R 树', t_rtree_build, t_rtree_q, rtree_res),
                              ('k-d 树', t_kd_build, t_kd_q, kd_res),
                              ('暴力', 0.0, t_bf_q, bf_res)):
        ok = all(r == b for r, b in zip(res, bf_res))
        print(f'  {name:<10}{tb:>10.1f}{tq:>16.1f}{tq / n_q * 1000:>12.1f}{str(ok):>14}')
    print('  结论（对应表 6-2）：点数据 + 最近邻 → k-d 树（无 MBR 面积开销，剪枝更早）；')
    print('  带范围的对象与频繁增删 → R 树；数据一次导入且只查一次 → 暴力反而最省。')

    # ---------- 4. 最近邻对拍 ----------
    print('\n[4] 最近邻对拍（k=1 与 k=5，20 个随机查询点）')
    mism = 0
    for _ in range(20):
        qx_, qy_ = rng.uniform(0, 100, 2)
        res = rtree.nearest((qx_, qy_), k=1)
        best = min(pt_objs, key=lambda it: min_dist_point_mbr((qx_, qy_), geom_mbr(it[1])))
        if res[0][1] != best[0]:
            mism += 1
    res5 = rtree.nearest((50.0, 50.0), k=5)
    brute5 = sorted(pt_objs, key=lambda it: min_dist_point_mbr((50.0, 50.0), geom_mbr(it[1])))[:5]
    print(f'  k=1 与暴力解不一致次数: {mism}/20')
    print(f'  k=5 @(50,50) R 树距离: {[round(d, 2) for d, _, _ in res5]}')
    print(f'  k=5 @(50,50) 暴力距离: {[round(min_dist_point_mbr((50.0, 50.0), geom_mbr(it[1])), 2) for it in brute5]}')

    # ---------- 5. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rtree.png')
    draw_figure(objs, tree, qx, cand, exact, fig_path)
    print(f'\n[5] 图已保存: {fig_path}')
    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
