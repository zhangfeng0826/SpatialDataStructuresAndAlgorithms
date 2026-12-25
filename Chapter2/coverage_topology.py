"""
Coverage 拓扑表构建、边界追踪与邻接查询
对应教材 2.4.2 节（Coverage 的强制拓扑）与程序 2-3

说明：
1. Coverage 把几何坐标与拓扑关系分开存放：lab.adf 存结点坐标，arc.adf 与 AAT
   存弧段—结点（FNODE#/TNODE#）和弧段—左/右多边形（LPOLY#/RPOLY#），pal.adf
   存带符号弧号的多边形—弧段表。约定沿弧段方向地块始终在左侧，故面在左侧记正
   弧号、在右侧记负弧号（反向使用），外部面统一记 0，与 ArcInfo 惯例一致。
2. 边界追踪（2.3.3 节的后继规则）只依赖弧段—结点表：从一条有向弧走到其终点，
   在未用弧段中找「起点等于当前终点」的下一条，找不到即说明拓扑表与坐标不一致，
   全部用完即闭合。追踪出的环面积、周长应与独立写出的多边形坐标环完全相等。
3. 程序末尾做四项对拍：(a) 追踪环与原始坐标环的闭合性、面积、周长、逐点移位
   一致性；(b) 每条弧段在 PAL（含外部面序列）中恰被引用两次且符号相反；
   (c) 有符号面积之和为 0，欧拉公式 V-E+F=2；(d) 邻接查询结果与「共享边」
   几何统计一致，并说明「边邻接」查弧段—面表、「点接触」必须另查结点—面表。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import math
import os
import time

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 结点表 lab.adf（逻辑视图）：NODE# -> (x, y)，对应教材表 2-8 左半部分
NODES = {1: (0.0, 0.0), 2: (2.0, 0.0), 3: (6.0, 0.0), 4: (6.0, 2.0),
         5: (6.0, 4.0), 6: (2.0, 4.0), 7: (0.0, 4.0), 8: (2.0, 2.0)}

# 弧段—结点表 + 弧段—左/右多边形表（arc.adf / AAT，教材表 2-8 右半部分）：
# ARC# -> (FROM-NODE, TO-NODE, LEFT-POLY, RIGHT-POLY)，外部面记 0
ARCS = {1: (1, 2, 'A', 0), 2: (2, 3, 'C', 0), 3: (3, 4, 'C', 0),
        4: (4, 5, 'B', 0), 5: (5, 6, 'B', 0), 6: (6, 7, 'A', 0),
        7: (7, 1, 'A', 0), 8: (2, 8, 'A', 'C'), 9: (8, 6, 'A', 'B'),
        10: (8, 4, 'B', 'C')}

POLYS = ['A', 'B', 'C']  # 面编号，0 专指外部面

# 独立写出的多边形坐标环（简单要素存储视角），用于检验拓扑表重建是否正确；
# 它们与拓扑表无任何引用关系，是"另一条路径"算出的面积与周长
RINGS = {
    'A': [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0), (0.0, 0.0)],
    'B': [(6.0, 2.0), (6.0, 4.0), (2.0, 4.0), (2.0, 2.0), (6.0, 2.0)],
    'C': [(2.0, 0.0), (6.0, 0.0), (6.0, 2.0), (2.0, 2.0), (2.0, 0.0)],
}

FILL = {'A': '#8dd3c7', 'B': '#fdb462', 'C': '#b3de69'}  # 三个面的填充色


def shoelace(ring):
    """
    鞋带公式（教材式 (2-1)）求有符号面积，逆时针为正、顺时针为负
    :param ring: 闭合坐标环 [(x, y), ...]，首末点相同
    :return: 有符号面积
    """
    return 0.5 * sum(ring[k][0] * ring[k + 1][1] - ring[k + 1][0] * ring[k][1]
                     for k in range(len(ring) - 1))


def perimeter(ring):
    """
    闭合环周长（各边欧氏长度之和）
    :param ring: 闭合坐标环
    :return: 周长
    """
    return sum(math.hypot(ring[k + 1][0] - ring[k][0], ring[k + 1][1] - ring[k][1])
               for k in range(len(ring) - 1))


def pal_table(arcs=None, polys=None):
    """
    由弧段—左/右多边形表反推多边形—弧段表 PAL（pal.adf 的逻辑视图）

    实现思路：沿弧段方向地块位于左侧，故左面记正弧号、右面记负弧号（反向使用）；
             外部面 0 同样参与建表，只有这样每条边界弧段才会被引用两次，
             才能用「引用两次且符号相反」检验左右关系的正确性。
    功能：生成 {面编号: [带符号弧号, ...]}，外部面的键为 0
    :param arcs: 弧段表，None 表示取教材表 2-8 的 ARCS
    :param polys: 面编号列表，None 表示取 POLYS
    :return: PAL 字典
    """
    arcs = ARCS if arcs is None else arcs
    faces = list(POLYS if polys is None else polys) + [0]
    pal = {p: [] for p in faces}
    for a, (_, _, lp, rp) in arcs.items():
        if lp in pal:
            pal[lp].append(a)   # 面在弧段左侧，正向使用
        if rp in pal:
            pal[rp].append(-a)  # 面在弧段右侧，须反向使用
    return pal


def arc_endpoints(signed):
    """
    有向弧的起点、终点坐标：正弧号按 FROM->TO 取，负弧号反向取
    :param signed: 带符号弧号，负号表示反向遍历
    :return: (起点坐标, 终点坐标)
    """
    a = abs(signed)
    f, t = ARCS[a][0], ARCS[a][1]
    return (NODES[f], NODES[t]) if signed > 0 else (NODES[t], NODES[f])


def arc_length(signed):
    """
    弧段长度（本例弧段均为两点直线段）
    :param signed: 带符号弧号
    :return: 长度
    """
    p, q = arc_endpoints(signed)
    return math.hypot(q[0] - p[0], q[1] - p[1])


def trace_ring(pal_ring):
    """
    按 2.3.3 节的后继规则把带符号弧段序列追踪为闭合坐标环

    实现思路：从第一条有向弧出发取其终点，在尚未使用的弧段中找起点与之相同的
             下一条并接上；找不到候选即声明边界断裂（拓扑表与坐标不一致），
             全部弧段用完即停止，首弧起点加各弧终点构成闭合环。
    功能：边界追踪，得到有向弧序列与闭合坐标环
    :param pal_ring: 某个面的带符号弧号序列（PAL 的一行）
    :return: (有向弧序列, 闭合坐标环)
    """
    order, used = [pal_ring[0]], {pal_ring[0]}
    while len(order) < len(pal_ring):
        cur = arc_endpoints(order[-1])[1]  # 当前终点
        nxt = None
        for s in pal_ring:
            if s not in used and arc_endpoints(s)[0] == cur:
                nxt = s
                break
        if nxt is None:
            raise ValueError('边界未闭合，当前结点坐标 %s' % (cur,))
        order.append(nxt)
        used.add(nxt)
    ring = [arc_endpoints(order[0])[0]] + [arc_endpoints(s)[1] for s in order]
    return order, ring


def neighbors(p, arcs=None):
    """
    由弧段—多边形表直接回答邻接查询，完全不做坐标运算

    实现思路：扫描全部弧段，凡左面或右面等于 p，就把另一侧的面记为邻接面；
             外部面 0 也保留，便于判别"只与外部相邻"的边界弧段。
    功能：一次邻接查询（边邻接，不含点接触）
    :param p: 面编号
    :param arcs: 弧段表，None 表示取 ARCS
    :return: 邻接面列表（按字符串排序，含外部面 0）
    """
    arcs = ARCS if arcs is None else arcs
    out = set()
    for _, (_, _, lp, rp) in arcs.items():
        if lp == p:
            out.add(rp)
        if rp == p:
            out.add(lp)
    return sorted(out, key=str)


def arc_references(pal):
    """
    统计每条弧段在 PAL（含外部面序列）中的被引用情况
    :param pal: PAL 字典
    :return: {弧号: [带符号弧号, ...]}
    """
    refs = {a: [] for a in ARCS}
    for seq in pal.values():
        for s in seq:
            refs[abs(s)].append(s)
    return refs


def node_faces(nodes=None, arcs=None):
    """
    结点—面关联表：由弧段两端的结点号与左/右多边形推导

    实现思路：一条弧段的左右面必然在该弧两个端点上相互接触，故把它累加到
             两个端点的关联面集合中，即得到"哪些面在某结点处碰头"。
    功能：为区分「边邻接」与「点接触」提供依据
    :param nodes: 结点表，None 表示取 NODES
    :param arcs: 弧段表，None 表示取 ARCS
    :return: {结点号: 关联面集合（含 0）}
    """
    nodes = NODES if nodes is None else nodes
    arcs = ARCS if arcs is None else arcs
    inc = {n: set() for n in nodes}
    for f, t, lp, rp in arcs.values():
        inc[f].update([lp, rp])
        inc[t].update([lp, rp])
    return inc


def shared_edges_from_rings(rings):
    """
    从独立坐标环统计共享边界，作为邻接查询的几何对拍（与程序 2-2 同一思路）

    实现思路：把每个环拆成无向边集合（端点按字典序规范化），两个面的边集求交即
             共享边，再按边长求和得到共享边界长度。
    功能：给出「几何上谁和谁共享边、共享多长」
    :param rings: {面编号: 闭合坐标环}
    :return: {(面 i, 面 j): (共享边段数, 共享边界长度)}
    """
    esets = {}
    for p, ring in rings.items():
        es = []
        for k in range(len(ring) - 1):
            a, b = ring[k], ring[k + 1]
            es.append((a, b) if a <= b else (b, a))
        esets[p] = es
    names = sorted(esets)
    out = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = [e for e in esets[names[i]] if e in esets[names[j]]]
            out[(names[i], names[j])] = (len(common),
                                         sum(math.hypot(e[1][0] - e[0][0],
                                                        e[1][1] - e[0][1]) for e in common))
    return out


def ring_same(ring_a, ring_b):
    """
    判断两个闭合环是否逐点相同（允许起点不同，方向必须一致）

    实现思路：去掉重复的末点后，枚举 ring_b 的全部循环移位，逐一与 ring_a 比较。
    功能：环同构判定，用于确认追踪结果与原始坐标环是同一个环
    :param ring_a: 闭合环 A
    :param ring_b: 闭合环 B
    :return: True 表示至多相差一个循环移位
    """
    a, b = ring_a[:-1], ring_b[:-1]
    n = len(a)
    if n != len(b):
        return False
    for s in range(n):
        if all(a[k] == b[(k + s) % n] for k in range(n)):
            return True
    return False


def draw_figure(traced, path):
    """
    绘制 Coverage 拓扑：左图为地块、弧段编号与结点，右图为面邻接图

    实现思路：左图按面填色并叠加每条弧段的走向箭头（FNODE->TNODE）与弧号，弧号
             偏在弧段左侧即所属面一侧，结点处标注 NODE#；右图把弧段—左/右多边形
             表导出的邻接关系画成图，边标注共享弧段号，直观呈现"拓扑表即邻接"。
    功能：输出一张两联图并保存为 png
    :param traced: {面编号: (有向弧序列, 闭合坐标环)}
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # 左图：地块 + 弧段编号 + 结点
    ax = axes[0]
    for p in POLYS:
        ring = np.asarray(traced[p][1], dtype=float)
        ax.fill(ring[:, 0], ring[:, 1], color=FILL[p], alpha=0.55, zorder=1)
        ax.text(ring[:-1, 0].mean(), ring[:-1, 1].mean(), p, ha='center', va='center',
                fontsize=16, fontweight='bold', zorder=5)
    for a, (f, t, _, _) in ARCS.items():
        p, q = NODES[f], NODES[t]
        ax.plot([p[0], q[0]], [p[1], q[1]], color='#333333', lw=1.6, zorder=4)
        # 在 40%~60% 处画箭头，表示由 FROM-NODE 指向 TO-NODE
        ax.annotate('', xy=(p[0] + 0.6 * (q[0] - p[0]), p[1] + 0.6 * (q[1] - p[1])),
                    xytext=(p[0] + 0.4 * (q[0] - p[0]), p[1] + 0.4 * (q[1] - p[1])),
                    arrowprops=dict(arrowstyle='-|>', color='#d7301f', lw=1.2), zorder=6)
        # 弧号偏到弧段左侧（即左侧多边形一侧），避免压线
        dx, dy = q[0] - p[0], q[1] - p[1]
        norm = math.hypot(dx, dy) or 1.0
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx - dy / norm * 0.30, my + dx / norm * 0.30, f'a{a}', fontsize=8.5,
                color='#d7301f', ha='center', va='center', zorder=7,
                bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.0))
    for n, (x, y) in NODES.items():
        ax.plot([x], [y], 'o', ms=5, color='#2c7fb8', zorder=8)
        ax.text(x - 0.10, y - 0.14, f'n{n}', fontsize=8, color='#08519c',
                ha='right', va='top', zorder=8)
    ax.set_xlim(-0.7, 6.5)
    ax.set_ylim(-0.7, 4.5)
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Coverage 拓扑：地块、弧段编号（箭头 FNODE→TNODE，面在左侧）与结点',
                 fontsize=10)

    # 右图：面邻接图（边 = 共享弧段）
    ax = axes[1]
    pos = {'A': (0.0, 1.0), 'B': (2.2, 1.0), 'C': (1.1, 0.0)}
    pairs = {}
    for a, (_, _, lp, rp) in ARCS.items():
        if lp in pos and rp in pos:
            pairs.setdefault(tuple(sorted((lp, rp))), []).append(a)
    for (u, v), arc_ids in pairs.items():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color='#555555', lw=2.0, zorder=1)
        ax.text((pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2,
                '、'.join(f'a{a}' for a in arc_ids), fontsize=9, color='#d7301f',
                ha='center', va='center', zorder=4,
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.5))
    for p, (x, y) in pos.items():
        ax.plot([x], [y], 'o', ms=26, color=FILL[p], mec='#333333', zorder=3)
        ax.text(x, y, p, ha='center', va='center', fontsize=12, fontweight='bold', zorder=5)
    ax.text(1.1, -0.55, 'n8 为 a8、a9、a10 三弧交汇，A、B、C 三面于此共点',
            fontsize=8, ha='center', va='center', color='#08519c')
    ax.set_xlim(-0.7, 2.9)
    ax.set_ylim(-0.8, 1.6)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('面邻接图：边为共享弧段（由弧段—左/右多边形表导出）', fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 74)
    print('2.4.2 Coverage 拓扑表构建、边界追踪与邻接查询（程序 2-3）')
    print('=' * 74)

    # ---------- 1. 由左—右多边形表反推 PAL ----------
    print('\n[1] PAL（多边形—弧段表，负号=反向引用该弧段）')
    pal = pal_table()
    for p in POLYS:
        print(f'  面 {p}: {pal[p]}')
    print(f'  外部面 0: {pal[0]}')
    print('  说明：面在弧段左侧记正弧号、右侧记负弧号；各面弧段集合与教材表 2-9 一致'
          '（列序按逐弧扫描的先后）')

    # ---------- 2. 边界追踪并与原始坐标环对拍 ----------
    print('\n[2] 边界追踪（后继规则）与独立坐标环对拍')
    traced = {}
    area_ok = per_ok = same_ok = 0
    for p in POLYS:
        order, ring = trace_ring(pal[p])
        traced[p] = (order, ring)
        ref = RINGS[p]
        area_t, area_r = abs(shoelace(ring)), abs(shoelace(ref))
        per_t, per_r = perimeter(ring), perimeter(ref)
        closed = ring[0] == ring[-1]
        a_ok = abs(area_t - area_r) < 1e-9
        p_ok = abs(per_t - per_r) < 1e-9
        s_ok = ring_same(ring, ref)
        area_ok += a_ok
        per_ok += p_ok
        same_ok += s_ok
        print(f'  {p}: 追踪序列 {order}，闭合={closed}')
        print(f'     面积 {area_t:.2f}（原始环 {area_r:.2f}，{"一致" if a_ok else "不一致"}）'
              f'  周长 {per_t:.2f}（原始环 {per_r:.2f}，{"一致" if p_ok else "不一致"}）'
              f'  逐点同环={s_ok}')
    order0, ring0 = trace_ring(pal[0])
    ext_area = shoelace(ring0)
    print(f'  外部面 0: 追踪序列 {order0}，闭合={ring0[0] == ring0[-1]}，'
          f'有符号面积 {ext_area:.2f}（PAT 记录 0 取负值 -24.00，'
          f'{"一致" if abs(ext_area + 24.0) < 1e-9 else "不一致"}）')
    print(f'  小结：三个地块的面积/周长/环同构判定 {area_ok}/3、{per_ok}/3、{same_ok}/3 '
          f'{"全部一致" if min(area_ok, per_ok, same_ok) == 3 else "存在不一致"}')

    # ---------- 3. 弧段引用一致性 ----------
    print('\n[3] 弧段引用一致性（每条弧段应被两个面各引用一次且符号相反）')
    refs = arc_references(pal)
    for a in sorted(refs):
        print(f'  a{a:<2}: {refs[a]}')
    bad = [a for a in sorted(refs) if len(refs[a]) != 2 or refs[a][0] * refs[a][1] >= 0]
    print(f'  满足「两次且异号」的弧段 {len(refs) - len(bad)}/{len(refs)} 条'
          f'（{"全部一致" if not bad else "异常弧段 " + str(bad)}）')
    shared = [a for a in sorted(ARCS) if ARCS[a][2] != 0 and ARCS[a][3] != 0]
    print(f'  共享弧段（左右都是地块）: {["a%d" % a for a in shared]}，'
          f'长度合计 {sum(arc_length(a) for a in shared):.2f}')

    # ---------- 4. 全局一致性检验 ----------
    print('\n[4] 全局一致性检验')
    total = sum(shoelace(traced[p][1]) for p in POLYS) + ext_area
    print(f'  有符号面积之和 = {sum(shoelace(traced[p][1]) for p in POLYS):.2f} '
          f'+ ({ext_area:.2f}) = {total:.2f}'
          f'（{"一致" if abs(total) < 1e-9 else "不一致"}：平面分割的内部面与外部面相消）')
    V, E, F = len(NODES), len(ARCS), len(POLYS) + 1
    print(f'  欧拉检验 V - E + F = {V} - {E} + {F} = {V - E + F}'
          f'（式 (2-2) 连通平面图应为 2，{"一致" if V - E + F == 2 else "不一致"}）')
    deg = {n: 0 for n in NODES}
    for f, t, _, _ in ARCS.values():
        deg[f] += 1
        deg[t] += 1
    dangling = sorted(n for n, d in deg.items() if d == 1)
    print(f'  结点度 {deg}；悬挂结点（度为 1，即悬挂弧段端点）: '
          f'{dangling if dangling else "无"}')
    bridge = [a for a, (_, _, lp, rp) in ARCS.items() if lp == rp]
    print(f'  左右多边形相同的桥弧段: {["a%d" % a for a in bridge] if bridge else "无"}')

    # ---------- 5. 邻接查询与几何对拍 ----------
    print('\n[5] 邻接查询（只查弧段—多边形表，不做坐标运算）')
    for p in POLYS:
        print(f'  {p} 的邻接面: {neighbors(p)}（含外部面 0）')
    geo = shared_edges_from_rings(RINGS)
    print('  几何对拍（把独立坐标环拆成边集求交）:')
    same_cnt = 0
    for (u, v), (cnt, length) in geo.items():
        arc_ids = [a for a, (_, _, lp, rp) in ARCS.items()
                   if sorted((lp, rp), key=str) == sorted((u, v), key=str)]
        arc_len = sum(arc_length(a) for a in arc_ids)
        ok = abs(arc_len - length) < 1e-9 and len(arc_ids) == cnt
        same_cnt += ok
        print(f'    {u}-{v}: 共享边 {cnt} 段、长 {length:.2f}；拓扑表对应 '
              f'{["a%d" % a for a in arc_ids]}、长 {arc_len:.2f}（{"一致" if ok else "不一致"}）')
    print(f'  三对邻接关系与几何统计 {"全部一致" if same_cnt == len(geo) else "存在不一致"}')
    inc = node_faces()
    print('  结点—面关联（"点接触"须查结点，弧段—面表看不到）:')
    for n in sorted(inc):
        faces = sorted((f for f in inc[n] if f != 0), key=str)
        print(f'    n{n} @{NODES[n]}: 关联面 {faces}')
    print('  n8 同时关联 A、B、C：a8、a9、a10 三弧在此交汇，"三面共点"这类点接触'
          '关系只能由结点—面表表达')

    # ---------- 6. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'coverage_topology.png')
    draw_figure(traced, fig_path)
    print(f'\n[6] 图已保存: {fig_path}')
    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
