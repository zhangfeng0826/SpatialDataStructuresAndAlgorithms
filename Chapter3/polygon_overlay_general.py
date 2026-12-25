"""
凹多边形的边界切分 + 中点判定求交，以及面—面矢量叠加与属性组合
对应教材 3.3.1 节程序 3-10 与 3.3.2 节程序 3-11

说明：
1. 求交按教材 3.3.1 的四步走：先对 A、B 的边界弧段两两求交得到交点集合；
   再把交点插入所在边、把每条边切成互不相交的原子子弧段；然后用子弧段
   中点判定它是否落在对方内部；最后按端点连接关系把保留的子弧段追踪成
   闭合环。与 Sutherland-Hodgman 凸裁剪相比，本方法只依赖"中点内外判定 +
   环追踪"，不要求任何一方是凸多边形，因此凹多边形、以及交集为多个分离块
   （多环）的情形都能直接处理——这正是 Chapter3/topological_operations.py
   里 convex_polygon_intersection 只能处理凸多边形的缺口。
2. 程序 3-11 的叠加分析复用同一套弧段分类：交集保留"中点落在对方内部
   （含边界）"的弧段；并集保留"中点落在对方外部"的弧段；差集 A-B 保留
   A 在外部的弧段，并把 B 落在 A 内部的弧段反向。三者都沿用原环的逆时针
   走向，因此外环带符号面积为正、洞环为负，用鞋带公式求和即得净面积。
   属性组合按 dict(attr_a) 后 update(attr_b) 完成，同名字段以后者为准。
3. 交叉验证不依赖 shapely 等几何库，用四路互相印证：(a) 格网采样面积——
   把叠加结果当成黑箱，逐格心判断"点是否在 A∩B（或 A∪B、A-B）内"再累加，
   与矢量追踪完全独立；(b) 教材 3-10 的凸特例解析值（两个正方形的交集）；
   (c) 面积恒等式 area(A∪B)+area(A∩B)=area(A)+area(B)、
   area(A-B)=area(A)-area(A∩B)；(d) 环的闭合性与外环/洞环的走向。
   同时给出同一凹多边形上凸裁剪的失效表现（返回 1 个含共线重叠边的退化环，
   而不是 2 个分离的简单环），说明为什么需要本文件这套一般化实现。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import math
import os
import sys
import time

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 让同目录的 topological_operations.py 可以被导入（不论从哪个工作目录运行本文件）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import topological_operations as topo  # noqa: E402  仅用于凸特例对拍

EPS = 1e-9  # 几何判定的容差，与教材程序 3-10 一致


# ---------------- 基础几何运算（教材 3.1、3.3.1 的式 (3-11)） ----------------
def cross2(ux, uy, vx, vy):
    """
    二维叉积 u x v = ux*vy - uy*vx

    功能：给出两向量的叉积，用于共线判定与相对位置判定
    :param ux: 向量 u 的 x 分量
    :param uy: 向量 u 的 y 分量
    :param vx: 向量 v 的 x 分量
    :param vy: 向量 v 的 y 分量
    :return: 叉积标量（>0 表示 v 在 u 的左侧）
    """
    return ux * vy - uy * vx


def seg_intersect_params(a, b, c, d):
    """
    两线段的交点参数（教材式 (3-11)）

    实现思路：把线段写成参数式 a+t(b-a)、c+u(d-c)，用叉积解出 t、u；
             分母为叉积，接近 0 即平行（含共线，本教学版不处理共线重叠），
             t、u 都落在 [0,1] 才说明交点落在线段内部。
    功能：求两线段的交点参数
    :param a: 线段 1 起点 (x, y)
    :param b: 线段 1 终点 (x, y)
    :param c: 线段 2 起点 (x, y)
    :param d: 线段 2 终点 (x, y)
    :return: (t, u)；平行或不相交返回 None
    """
    ux, uy = b[0] - a[0], b[1] - a[1]
    vx, vy = d[0] - c[0], d[1] - c[1]
    wx, wy = c[0] - a[0], c[1] - a[1]
    den = cross2(ux, uy, vx, vy)
    if abs(den) < EPS:
        return None
    t = cross2(wx, wy, vx, vy) / den
    u = cross2(wx, wy, ux, uy) / den
    if -EPS <= t <= 1 + EPS and -EPS <= u <= 1 + EPS:
        return max(0.0, min(1.0, t)), max(0.0, min(1.0, u))
    return None


def point_in_polygon(p, poly):
    """
    射线法判断点是否在多边形内部（左闭右开，避免顶点重复计数）

    实现思路：从待判点向右发出水平射线，统计与各边的交叉次数；一边的两端
             在射线的异侧才可能被跨越，此时比较交点 x 与待判点 x；次数为
             奇数即在内部。
    功能：严格内部判定（落在边界上的点结果不确定，需配合 point_on_boundary）
    :param p: 待判点 (x, y)
    :param poly: 多边形顶点环，首尾不重复
    :return: True 表示在内部
    """
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            if x1 + (y - y1) * (x2 - x1) / (y2 - y1) > x:
                inside = not inside
    return inside


def point_on_boundary(p, poly):
    """
    判断点是否恰好落在多边形边界上

    实现思路：逐边检查"叉积为 0（共线）且投影落在边内"，与教材程序 3-10
             的边界判定同源，只是拆成独立函数便于复用。
    功能：边界判定
    :param p: 待判点 (x, y)
    :param poly: 多边形顶点环
    :return: True 表示落在某条边上
    """
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        vx, vy = b[0] - a[0], b[1] - a[1]
        if abs(cross2(vx, vy, p[0] - a[0], p[1] - a[1])) < EPS and \
                min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS and \
                min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS:
            return True
    return False


def point_in_or_on_polygon(p, poly):
    """
    内部或落在边界上均算通过

    实现思路：先做严格内部判定，再补边界判定。交集边界的子弧段对其中一个
             多边形而言恰好落在其边上，若只用严格内部判定会被误判为外部，
             从而导致交集边界缺失（教材程序 3-10 的"逐步讲解"第 3 条）。
    功能：含边界的包含判定
    :param p: 待判点 (x, y)
    :param poly: 多边形顶点环
    :return: True 表示在内部或边界上
    """
    return point_in_polygon(p, poly) or point_on_boundary(p, poly)


def key_pt(p):
    """
    把坐标舍入成可哈希的键，消除浮点误差带来的"同一点不同坐标"

    功能：坐标归一化
    :param p: 坐标 (x, y)
    :return: (round(x, 7), round(y, 7))
    """
    return (round(p[0], 7), round(p[1], 7))


def signed_area(ring):
    """
    鞋带公式求环的带符号面积（逆时针为正、顺时针为负）

    实现思路：sum(x_i*y_{i+1} - x_{i+1}*y_i) / 2；首尾重复的闭合环直接适用，
             因为闭合点贡献的项正好抵消。
    功能：面积与走向一体化判定
    :param ring: 环顶点列表（首尾可重复）
    :return: 带符号面积
    """
    s = 0.0
    for i in range(len(ring)):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % len(ring)]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def ring_area(ring):
    """
    环的面积（不带方向）

    功能：取带符号面积的绝对值
    :param ring: 环顶点列表
    :return: 面积
    """
    return abs(signed_area(ring))


def total_area(rings):
    """
    环组的净面积（外环为正、洞环为负，直接求和）

    实现思路：追踪出的环保持逆时针时外环为正，被反向的洞环为负，
             故代数和不需再判断包含关系。
    功能：求叠加结果的面积
    :param rings: 环列表
    :return: 净面积
    """
    return sum(signed_area(r) for r in rings)


# ---------------- 程序 3-10：切分、判定、追踪 ----------------
def split_boundaries(A, B):
    """
    步骤 1、2：求两多边形边界的全部交点，并按交点把每条边切成子弧段

    实现思路：对 A 的每条边与 B 的每条边调用 seg_intersect_params（共
             n_A*n_B 对），交点同时登记到两边的切分集合；再把每条边上的
             交点投影为参数 t，与 0、1 一起排序去重，相邻参数对即是一段
             不含内部交点的原子子弧段，方向与原环一致。
    功能：把两条带交叉的边界拆成互不相交的有向子弧段
    :param A: 多边形 A 的顶点环（首尾不重复）
    :param B: 多边形 B 的顶点环（首尾不重复）
    :return: (子弧段列表 [(起点, 终点, 'A'/'B'), ...], 边对比较次数)
    """
    cuts = {'A': [set() for _ in A], 'B': [set() for _ in B]}
    pairs = 0
    for i, a in enumerate(A):
        a2 = A[(i + 1) % len(A)]
        for j, b in enumerate(B):
            b2 = B[(j + 1) % len(B)]
            pairs += 1
            r = seg_intersect_params(a, a2, b, b2)
            if r is not None:
                t, u = r
                # 交点分别按各自边的参数落到坐标上，再舍入成同一把键
                cuts['A'][i].add(key_pt((a[0] + t * (a2[0] - a[0]),
                                         a[1] + t * (a2[1] - a[1]))))
                cuts['B'][j].add(key_pt((b[0] + u * (b2[0] - b[0]),
                                         b[1] + u * (b2[1] - b[1]))))

    arcs = []
    for tag, poly in (('A', A), ('B', B)):
        n = len(poly)
        for i in range(n):
            p1, p2 = poly[i], poly[(i + 1) % n]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            ts = [0.0, 1.0]
            for kp in cuts[tag][i]:
                # 用变化较大的分量反解参数，数值上更稳（与教材程序一致）
                if abs(dx) >= abs(dy):
                    ts.append((kp[0] - p1[0]) / dx)
                else:
                    ts.append((kp[1] - p1[1]) / dy)
            ts = sorted(set(round(v, 9) for v in ts if -EPS <= v <= 1 + EPS))
            for t0, t1 in zip(ts[:-1], ts[1:]):
                if t1 - t0 > 1e-12:
                    arcs.append(((p1[0] + t0 * dx, p1[1] + t0 * dy),
                                 (p1[0] + t1 * dx, p1[1] + t1 * dy), tag))
    return arcs, pairs


def classify_arcs(arcs, A, B, op='intersection'):
    """
    步骤 3：按子弧段中点相对另一多边形的位置决定去留与走向

    实现思路：三种叠加共用一套分类规则——
             交集：保留"中点在对方内部（含边界）"的弧段，走向不变；
             并集：保留"中点在对方外部"的弧段，走向不变；
             差集 A-B：保留 A 在外部的弧段（走向不变），并把 B 在 A 内部
             的弧段反向，使洞环与外环走向相反、面积可以代数相加。
    功能：为指定叠加算子筛选并定向子弧段
    :param arcs: split_boundaries 输出的子弧段
    :param A: 多边形 A
    :param B: 多边形 B
    :param op: 'intersection' / 'union' / 'difference'
    :return: 有向保留弧段列表 [(起点, 终点), ...]
    """
    if op not in ('intersection', 'union', 'difference'):
        raise ValueError('op 必须是 intersection / union / difference')
    kept = []
    for p1, p2, tag in arcs:
        mid = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)  # 子弧段中点
        other = B if tag == 'A' else A
        inside = point_in_or_on_polygon(mid, other)
        if op == 'intersection':
            if inside:
                kept.append((p1, p2))
        elif op == 'union':
            if not inside:
                kept.append((p1, p2))
        else:  # 差集 A-B
            if tag == 'A':
                if not inside:
                    kept.append((p1, p2))
            elif inside:
                kept.append((p2, p1))  # 反向：洞环与外部边界走向相反
    return kept


def trace_rings(arcs):
    """
    步骤 4：按端点连接关系把保留弧段追踪成闭合环

    实现思路：以舍入后的端点为键建邻接表，从任一未使用的有向弧段出发，
             每次取一条未走过的出边继续走，回到起点即闭合。一般位置下
             每个交点的出入度都恰为 1，出边唯一；若退化到多弧共点，则按
             "相对入射方向最左转"选边，保证贴着同一块区域走。
    功能：把有向弧段装配成环
    :param arcs: 有向保留弧段
    :return: (环列表（末点等于首点）, 未被追踪到的悬空弧段数)
    """
    adj = {}
    for k, (p1, p2) in enumerate(arcs):
        adj.setdefault(key_pt(p1), []).append((key_pt(p2), k))
    used = set()
    rings = []
    for k0, (p1, _) in enumerate(arcs):
        if k0 in used:
            continue
        start = key_pt(p1)
        ring = [start]
        used.add(k0)
        cur, prev = key_pt(arcs[k0][1]), start
        closed = False
        while True:
            ring.append(cur)
            if cur == start:
                closed = True
                break
            cand = [(e, kk) for e, kk in adj.get(cur, []) if kk not in used]
            if not cand:
                break
            if len(cand) > 1:
                # 退化顶点：按相对入射方向的左转角从大到小排序，取最左转
                din = (cur[0] - prev[0], cur[1] - prev[1])

                def turn(item):
                    dout = (item[0][0] - cur[0], item[0][1] - cur[1])
                    return math.atan2(cross2(din[0], din[1], dout[0], dout[1]),
                                      din[0] * dout[0] + din[1] * dout[1])

                cand.sort(key=turn, reverse=True)
            nxt, kk = cand[0]
            used.add(kk)
            prev, cur = cur, nxt
        if closed and len(ring) >= 4:  # 至少三个不同顶点才构成面
            rings.append(ring)
    return rings, len(arcs) - len(used)


def overlay(A, B, op='intersection'):
    """
    叠加主入口：切分 → 分类 → 追踪（教材程序 3-10 的四步封装）

    功能：求 A∩B、A∪B 或 A-B 的闭合边界环
    :param A: 多边形 A 的顶点环（逆时针，首尾不重复）
    :param B: 多边形 B 的顶点环（逆时针，首尾不重复）
    :param op: 'intersection' / 'union' / 'difference'
    :return: (环列表, 过程统计字典)
    """
    arcs, pairs = split_boundaries(A, B)
    kept = classify_arcs(arcs, A, B, op)
    rings, dangling = trace_rings(kept)
    info = {'pairs': pairs, 'arcs': len(arcs), 'kept': len(kept),
            'dangling': dangling, 'rings': len(rings)}
    return rings, info


# ---------------- 程序 3-11：面—面叠加与属性组合 ----------------
def mbr(poly):
    """
    求多边形的外接矩形

    功能：为叠加前的 MBR 过滤提供包围盒
    :param poly: 多边形顶点环
    :return: (xmin, ymin, xmax, ymax)
    """
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def mbr_disjoint(a, b):
    """
    两个外接矩形是否分离（闭区间，边界相接不算分离）

    功能：叠加分析第一层"过滤"
    :param a: MBR
    :param b: MBR
    :return: True 表示必不相交，可以跳过精确求交
    """
    return a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]


def polygon_overlay(layer_a, layer_b, op='intersection'):
    """
    面—面矢量叠加与属性组合（教材程序 3-11）

    实现思路：两层要素两两组合，先用外接矩形过滤（常数时间排除绝大多数
             组合），通过过滤的再调用程序 3-10 的 overlay 精确求交；每个
             交集环生成一个新要素，属性取两层的并集，并顺带算出面积。
    功能：对两个带属性的面图层做叠加，返回新要素
    :param layer_a: [(多边形, 属性字典), ...]
    :param layer_b: [(多边形, 属性字典), ...]
    :param op: 叠加算子，同 overlay
    :return: (新要素列表 [(环, 合并属性, 面积), ...], 被 MBR 过滤掉的组合数)
    """
    results = []
    skipped = 0
    for poly_a, attr_a in layer_a:
        box_a = mbr(poly_a)
        for poly_b, attr_b in layer_b:
            if mbr_disjoint(box_a, mbr(poly_b)):
                skipped += 1
                continue
            rings, _ = overlay(poly_a, poly_b, op)
            for ring in rings:
                merged = dict(attr_a)
                merged.update(attr_b)  # 属性取两层并集，同名字段以后者为准
                results.append((ring, merged, signed_area(ring)))
    return results, skipped


# ---------------- 独立对拍：格网采样面积 ----------------
def inside_mask(xs, ys, ring):
    """
    向量化射线法：判断一批采样点是否落在某个环内

    实现思路：把 point_in_polygon 的逐点循环改写成整体布尔运算——
             用 (y1>ys)!=(y2>ys) 筛出被水平射线跨越的边，再比较交点 x，
             奇偶翻转用异或累计，一次处理整张格网。
    功能：批量内部判定
    :param xs: 采样点 x 坐标数组
    :param ys: 采样点 y 坐标数组（与 xs 同形状）
    :param ring: 环顶点列表
    :return: 与 xs 同形状的布尔数组
    """
    inside = np.zeros(np.shape(xs), dtype=bool)
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if y1 == y2:
            continue
        crossed = (y1 > ys) != (y2 > ys)
        x_int = x1 + (ys - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crossed & (x_int > xs)
    return inside


def grid_areas(A, B, n=600):
    """
    格网采样估算三种叠加结果的面积（与矢量追踪无关的独立方法）

    实现思路：在两多边形联合外接矩形上布 n*n 个格心，逐格判断它是否属于
             A∩B、A∪B、A-B，命中格数乘以格面积即为面积估计。误差量级
             为 周长*格宽/2，随 n 增大收敛；用于和鞋带公式对拍。
    功能：给出三种算子的面积独立估计值
    :param A: 多边形 A
    :param B: 多边形 B
    :param n: 每个方向的采样数
    :return: {'intersection': .., 'union': .., 'difference': ..}
    """
    pts = list(A) + list(B)
    x0 = min(p[0] for p in pts) - 0.5
    x1 = max(p[0] for p in pts) + 0.5
    y0 = min(p[1] for p in pts) - 0.5
    y1 = max(p[1] for p in pts) + 0.5
    xs = np.linspace(x0, x1, n)  # 格心横坐标
    ys = np.linspace(y0, y1, n)  # 格心纵坐标
    X, Y = np.meshgrid(xs, ys)
    in_a = inside_mask(X, Y, A)
    in_b = inside_mask(X, Y, B)
    cell = ((x1 - x0) / (n - 1)) * ((y1 - y0) / (n - 1))
    return {'intersection': float((in_a & in_b).sum() * cell),
            'union': float((in_a | in_b).sum() * cell),
            'difference': float((in_a & ~in_b).sum() * cell)}


def draw_figure(A, B, res, path):
    """
    绘制输入多边形与三种叠加结果

    实现思路：2×2 布局，左上叠画 A、B 的填充与边界；其余三格分别画交集、
             并集、差集，正面积环填色、负面积（洞）环填白，直观区分外环
             与洞环，标题标注环数与净面积。
    功能：输出一张四联图并保存为 png
    :param A: 多边形 A
    :param B: 多边形 B
    :param res: {'intersection': 环列表, 'union': .., 'difference': ..}
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))

    def plot_rings(ax, rings, face, edge):
        """把环列表画成填充多边形：正面积环填 face，负面积（洞）环填白色"""
        for ring in sorted(rings, key=lambda r: -abs(signed_area(r))):
            color = face if signed_area(ring) > 0 else '#ffffff'
            ax.add_patch(MplPolygon([(x, y) for x, y in ring], closed=True,
                                    facecolor=color, edgecolor=edge,
                                    alpha=0.45, lw=1.5, zorder=3))

    titles = (('输入：凹多边形 A 与矩形 B', None),
              ('A ∩ B', 'intersection'),
              ('A ∪ B', 'union'),
              ('A - B', 'difference'))
    for ax, (title, op) in zip(axes.ravel(), titles):
        if op is None:
            plot_rings(ax, [A], '#2c7fb8', '#1f5c8b')
            plot_rings(ax, [B], '#fdae61', '#d94801')
            ax.plot([], [], color='#1f5c8b', lw=6, alpha=0.45, label='A（U 形，凹）')
            ax.plot([], [], color='#d94801', lw=6, alpha=0.45, label='B（条形）')
            ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
            ax.set_title(title, fontsize=11)
        else:
            rings = res[op]
            plot_rings(ax, rings, '#41ab5d', '#238b45')
            holes = sum(1 for r in rings if signed_area(r) < 0)
            ax.set_title(f'{title}：{len(rings)} 个环（洞环 {holes} 个），'
                         f'净面积 {total_area(rings):.3f}', fontsize=11)
        ax.autoscale_view()
        ax.set_aspect('equal')
        ax.grid(alpha=0.3, ls=':')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 68)
    print('3.3 凹多边形叠加：边界切分 + 中点判定（程序 3-10 / 3-11）')
    print('=' * 68)

    # ---------- 1. 教材 3-10 算例：两个正方形 ----------
    print('\n[1] 教材程序 3-10 算例（两个正方形，凸特例）')
    A1 = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    B1 = [(2.0, 2.0), (6.0, 2.0), (6.0, 6.0), (2.0, 6.0)]
    rings1, info1 = overlay(A1, B1, 'intersection')
    print(f'  边对比较 {info1["pairs"]} 次 → 子弧段 {info1["arcs"]} 段 → '
          f'保留 {info1["kept"]} 段 → 闭合环 {info1["rings"]} 个'
          f'（悬空弧段 {info1["dangling"]} 段）')
    for ring in rings1:
        print(f'  交集环: {[(round(x, 3), round(y, 3)) for x, y in ring]}'
              f'  面积 {signed_area(ring):.3f}')
    conv1 = topo.convex_polygon_intersection(A1, B1)
    print(f'  与凸裁剪 convex_polygon_intersection 对拍：顶点 {len(conv1)} 个，'
          f'面积 {ring_area(conv1):.3f}；解析值 2×2=4.000')

    # ---------- 2. 凹多边形：交集为两个分离块 ----------
    print('\n[2] 凹多边形求交：U 形 A 与条形 B（交集应为 2 个分离块）')
    A2 = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (6.5, 8.0),
          (6.5, 3.0), (3.5, 3.0), (3.5, 8.0), (0.0, 8.0)]
    B2 = [(-2.0, 4.5), (12.0, 4.5), (12.0, 7.0), (-2.0, 7.0)]
    rings2, info2 = overlay(A2, B2, 'intersection')
    print(f'  边对比较 {info2["pairs"]} 次 → 子弧段 {info2["arcs"]} 段 → '
          f'保留 {info2["kept"]} 段 → 闭合环 {info2["rings"]} 个'
          f'（悬空弧段 {info2["dangling"]} 段）')
    for k, ring in enumerate(sorted(rings2, key=signed_area), 1):
        print(f'    环 {k}: 顶点 {len(ring) - 1} 个，带符号面积 {signed_area(ring):.3f}')
    print(f'  交集净面积 {total_area(rings2):.3f}（解析值 2 × 3.5 × 2.5 = 17.500）')
    conv2 = topo.convex_polygon_intersection(A2, B2)
    print(f'  对比凸裁剪（Sutherland-Hodgman）：返回 {1 if conv2 else 0} 个环、'
          f'顶点 {len(conv2)} 个，面积 {ring_area(conv2) if conv2 else 0.0:.3f}')
    print('    面积侥幸相等，但那个环沿凹口底边来回走了两遍（含共线重叠边），')
    print('    得不到"2 个分离块"的拓扑，后续无法按环归属属性与图元。')

    # ---------- 3. 三种叠加算子与面积恒等式 ----------
    print('\n[3] 三种叠加算子（intersection / union / difference）')
    grid = grid_areas(A2, B2, n=700)
    area_a = ring_area(A2)
    area_b = ring_area(B2)
    vec = {}
    for op in ('intersection', 'union', 'difference'):
        rings, _ = overlay(A2, B2, op)
        vec[op] = total_area(rings)
        holes = sum(1 for r in rings if signed_area(r) < 0)
        print(f'  {op:<12} 环 {len(rings)} 个（洞环 {holes} 个），净面积 {vec[op]:8.3f}；'
              f'格网采样 {grid[op]:8.3f}，相对偏差 '
              f'{abs(vec[op] - grid[op]) / max(grid[op], 1e-12):.2%}')
    print('  并集的洞环来自凹口顶部（x 3.5~6.5、y 7~8 既不在 A 也不在 B 内），')
    print('  说明这套"弧段分类 + 追踪"对带洞结果同样适用，无需额外处理。')
    print(f'  area(A)={area_a:.3f}，area(B)={area_b:.3f}')
    print(f'  恒等式 area(A∪B)+area(A∩B)=area(A)+area(B)：'
          f'{vec["union"] + vec["intersection"]:.3f} vs {area_a + area_b:.3f} → '
          f'{abs(vec["union"] + vec["intersection"] - area_a - area_b) < 1e-6}')
    print(f'  恒等式 area(A-B)=area(A)-area(A∩B)：'
          f'{vec["difference"]:.3f} vs {area_a - vec["intersection"]:.3f} → '
          f'{abs(vec["difference"] - area_a + vec["intersection"]) < 1e-6}')

    # ---------- 4. 含洞差集：大方形减去内接小方形 ----------
    print('\n[4] 含洞差集：大方形 A 减内接小方形 B（应得外环 + 洞环）')
    A3 = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    B3 = [(4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0)]
    rings3, info3 = overlay(A3, B3, 'difference')
    print(f'  交点 0 个（B 完全在 A 内，无边界交叉），子弧段 {info3["arcs"]} 段 → '
          f'保留 {info3["kept"]} 段 → 环 {info3["rings"]} 个')
    for k, ring in enumerate(sorted(rings3, key=lambda r: -abs(signed_area(r))), 1):
        kind = '外环 CCW' if signed_area(ring) > 0 else '洞环 CW'
        print(f'    环 {k}: {kind}，顶点 {len(ring) - 1} 个，'
              f'带符号面积 {signed_area(ring):+.3f}')
    g3 = grid_areas(A3, B3, n=700)
    print(f'  净面积 {total_area(rings3):.3f}（解析值 100-4=96.000）；'
          f'格网采样 {g3["difference"]:.3f}，相对偏差 '
          f'{abs(total_area(rings3) - g3["difference"]) / g3["difference"]:.2%}')

    # ---------- 5. 面—面叠加与属性组合（程序 3-11） ----------
    print('\n[5] 面—面叠加与属性组合（程序 3-11）：土地利用 × 行政区')
    land = [(A2, {'landuse': '林地', 'code': '01'}),
            (A3, {'landuse': '耕地', 'code': '02'}),
            ([(20.0, 0.0), (30.0, 0.0), (30.0, 10.0), (20.0, 10.0)],
             {'landuse': '园地', 'code': '03'})]
    admin = [(B2, {'district': 'A区'}),
             (B3, {'district': 'B区'})]
    feats, skipped = polygon_overlay(land, admin, 'intersection')
    print(f'  组合 {len(land) * len(admin)} 对，MBR 过滤跳过 {skipped} 对，'
          f'精确求交后生成 {len(feats)} 个新要素')
    print(f'  {"landuse":<8}{"district":<10}{"顶点数":>8}{"面积":>10}')
    for ring, attr, area in feats:
        print(f'  {attr["landuse"]:<8}{attr["district"]:<10}'
              f'{len(ring) - 1:>8}{area:>10.3f}')
    per_use = {}
    for _, attr, area in feats:
        per_use[attr['landuse']] = per_use.get(attr['landuse'], 0.0) + area
    print(f'  按 landuse 汇总面积: '
          f'{{{", ".join(f"{k}: {v:.3f}" for k, v in per_use.items())}}}')
    print(f'  汇总面积 {sum(per_use.values()):.3f} 与逐对求交面积之和一致: '
          f'{abs(sum(per_use.values()) - vec["intersection"] - (10.0 * 2.5) - 4.0) < 1e-6}'
          f'（林地 17.5、耕地 25.0+4.0）')
    print(f'  MBR 过滤只是必要条件：U 形 A 与 B 区的外接矩形相交，但精确求交为空；')
    print(f'  通过过滤的 {len(land) * len(admin) - skipped} 对里只有 3 对产出要素'
          f'（U 形与 A 区一对产出 2 块），共 {len(feats)} 个新要素——'
          f'过滤之后必须再做精确求交（教材 3.3.2 的步骤 3）。')

    # ---------- 6. 出图 ----------
    res = {'intersection': rings2}
    res['union'] = overlay(A2, B2, 'union')[0]
    res['difference'] = overlay(A2, B2, 'difference')[0]
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'polygon_overlay_general.png')
    draw_figure(A2, B2, res, fig_path)
    print(f'\n[6] 图已保存: {fig_path}')
    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
