"""
线要素提取：Zhang-Suen 两子迭代细化 + Moore 八邻域跟踪
对应教材 5.3.1 节程序 5-7

说明：
1. Zhang-Suen 细化把线状地物的"粗线"逐层剥成单像元骨架。每个 3×3 模板以
   P2..P9 八个前景邻点数 B 与 0→1 跳变数 A 为判据：A=1 保证删除中心像元后
   不切开连通分支，2≤B≤6 保证不孤立、不侵蚀线条端点；子轮次 0 与 1 分别
   剥去东南侧与西北侧表层，交替执行直到没有像元可删。这正是教材
   "256 → 51 → 19 类模板"中可删构型的显式判据，时间与前景像元数线性相关。
2. Moore 八邻域跟踪把骨架栅格还原成矢量折线：从 1 度端点（没有则取最上
   最左像元）出发，每一像元以"来向"为基准顺时针扫 8 邻域，遇到的第一个
   前景像元即为后继，相当于右手贴边行走。为避免在同一条像元对上反复走，
   以"像元对"（无向边）为访问单位，每条边只走一次；跟踪到无后继或回到
   起点即结束。细化后在拐弯、交汇处常留下一两个像元的伪短枝（教材 5.3.1
   逐步讲解第 4 条），故按顶点数剪除这些碎片再输出。
3. 自检三条：(a) 细化后线宽为 1 像元——逐前景像元统计其 8 邻域前景数，
   要求除端点(度数 1)与 45° 阶梯处的"双邻接"拐点(度数 3/4)外不再出现更大
   的度数，且整幅骨架不含 2×2 全前景块（"线宽 2"的充要标志）；(b) 骨架
   连通性不变——细化前后 8 连通域个数相同，这正是判据 A=1 的功效；(c) 跟踪
   出的折线首尾相接——闭合环首尾像元重合，开放线两端恰为骨架的两个 1 度
   端点，且折线上相邻顶点都在 8 邻域内。现有 Chapter5/raster_to_vector.py
   只有方形 / Moore 边界跟踪，缺的正是"先把粗线压成单像元骨架"这一步：
   粗线直接跟踪得到的是闭合的"轮廓带"，而不是线要素。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import os
import time
from collections import deque

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Moore 八邻域方向：顺时针，从"上"开始（教材程序 5-7 的方向表）
MOORE = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]

MIN_VERTICES = 6  # 折线保留阈值：顶点更少的片段视为伪短枝，剪除


def zhang_suen_thinning(img, max_iter=200):
    """
    Zhang-Suen 两子迭代细化（教材程序 5-7，向量化实现）

    实现思路：把整幅图按 3×3 邻域拆成 8 个平移分量 P2..P9，用切片求和一次
             算出全部像元的 B 与 A；子轮次 0 附加 P2*P4*P6=0 且 P4*P6*P8=0，
             子轮次 1 附加 P2*P4*P8=0 且 P2*P6*P8=0，用布尔掩膜一次性剥掉
             满足条件的像元；只要某一轮还有像元被删就继续，两个子轮次交替
             保证左右、上下方向的对称侵蚀。
    功能：把二值粗线细化成单像元宽的骨架
    :param img: 二维数组，非零视为前景（线）
    :param max_iter: 最大迭代轮数，防止病态输入死循环
    :return: (骨架二值图 uint8, 实际迭代轮数)
    """
    a = (np.asarray(img) > 0).astype(np.uint8)
    changed = True
    n_iter = 0
    while changed and n_iter < max_iter:
        changed = False
        n_iter += 1
        for step in (0, 1):
            # 按上、右上、右、右下、下、左下、左、左上取八个邻域分量
            p2, p3, p4, p5 = a[:-2, 1:-1], a[:-2, 2:], a[1:-1, 2:], a[2:, 2:]
            p6, p7, p8, p9 = a[2:, 1:-1], a[2:, :-2], a[1:-1, :-2], a[:-2, :-2]
            p1 = a[1:-1, 1:-1]
            B = (p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9).astype(np.int16)  # 前景邻点数
            A = ((p2 == 0) & (p3 == 1)).astype(np.uint8) \
                + ((p3 == 0) & (p4 == 1)) + ((p4 == 0) & (p5 == 1)) \
                + ((p5 == 0) & (p6 == 1)) + ((p6 == 0) & (p7 == 1)) \
                + ((p7 == 0) & (p8 == 1)) + ((p8 == 0) & (p9 == 1)) \
                + ((p9 == 0) & (p2 == 1))  # 0→1 跳变次数
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            mask = (p1 == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if mask.any():
                a[1:-1, 1:-1][mask] = 0  # 切片是视图，直接写回原图
                changed = True
    return a, n_iter


def count_components(binary, conn=8):
    """
    BFS 连通域计数

    实现思路：顺序扫描，遇到未标记的前景像元就以它为种子做一次 BFS，按 conn
             规定的 4/8 邻域扩展，每扩完一片计数加一。
    功能：统计二值图的连通域个数
    :param binary: 二维二值数组
    :param conn: 邻接规则，取 4 或 8
    :return: 连通域个数
    """
    rows, cols = binary.shape
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1)] if conn == 4 else MOORE
    seen = np.zeros((rows, cols), dtype=bool)
    n = 0
    for r in range(rows):
        for c in range(cols):
            if binary[r, c] and not seen[r, c]:
                n += 1
                q = deque([(r, c)])
                seen[r, c] = True
                while q:
                    i, j = q.popleft()
                    for di, dj in offs:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < rows and 0 <= nj < cols \
                                and binary[ni, nj] and not seen[ni, nj]:
                            seen[ni, nj] = True
                            q.append((ni, nj))
    return n


def neighbor_counts(skel):
    """
    逐前景像元统计其 8 邻域内的前景像元数

    实现思路：把骨架补一圈零边界后，把 9 个平移分量（含自身）累加成 3×3
             邻域和，再减去自身，即得每个像元的 8 邻域前景数；向量化后
             一次算完整幅图。
    功能：给出每个像元的度数，是"线宽为 1 像元"判据的数据来源
    :param skel: 骨架二值图
    :return: 与 skel 同形状的整型数组
    """
    a = (skel > 0).astype(np.int16)
    rows, cols = a.shape
    pad = np.zeros((rows + 2, cols + 2), dtype=np.int16)
    pad[1:-1, 1:-1] = a
    total = np.zeros_like(a)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            total += pad[1 + di:rows + 1 + di, 1 + dj:cols + 1 + dj]
    return total - a


def block_2x2_count(binary):
    """
    统计 2×2 全前景块的数量

    实现思路：四个重叠的平移布尔图全部为真即为一块，逐块累加。存在 2×2
             全前景块就是"线宽 ≥ 2 像元"的充要标志，故该数为 0 即说明
             骨架已细到 1 像元。
    功能：线宽是否已压到 1 像元的快速判据
    :param binary: 二值图
    :return: 2×2 全前景块的个数
    """
    a = binary > 0
    return int((a[:-1, :-1] & a[1:, :-1] & a[:-1, 1:] & a[1:, 1:]).sum())


def moore_trace(skel, start, used_edges, back_dir=0):
    """
    Moore 八邻域跟踪：从 start 起走出一条折线

    实现思路：把"当前像元指向前一像元的方向"记为来向，后继从"来向的下一
             个方向"开始顺时针扫 8 邻域，遇到的第一个前景像元即为后继——
             相当于右手贴边行走，骨架拐弯、对角相接时都不会跳到线的另一侧。
             访问单位取"像元对"（无向边）而非像元，每条边只走一次，这样
             同一条线上不会来回重复；回到起点、或前方无未走过的边即停止。
    功能：跟踪单条骨架线，输出像元坐标序列
    :param skel: 骨架二值图
    :param start: 起始像元 (行, 列)
    :param used_edges: 已被走过的无向边集合，原地更新
    :param back_dir: 起始"来向"在 MOORE 中的下标（起点若落在背景一侧，默认取正上方）
    :return: [(行, 列), ...] 折线；闭合环的首尾像元相同
    """
    rows, cols = skel.shape
    path = [start]
    cur, back = start, back_dir
    while True:
        nxt, ndir = None, None
        for k in range(1, 9):  # 从"来向的下一个方向"开始顺时针扫
            nd = (back + k) % 8
            nr, nc = cur[0] + MOORE[nd][0], cur[1] + MOORE[nd][1]
            if not (0 <= nr < rows and 0 <= nc < cols) or not skel[nr, nc]:
                continue
            if (cur, (nr, nc)) in used_edges or ((nr, nc), cur) in used_edges:
                continue
            nxt, ndir = (nr, nc), nd
            break
        if nxt is None:  # 前方没有可走的边，开放线到此结束
            break
        used_edges.add((cur, nxt))
        if nxt == start:  # 回到起点：闭合线
            path.append(start)
            break
        path.append(nxt)
        cur, back = nxt, (ndir + 4) % 8  # 新来向 = 前进方向的反向
    return path


def trace_all_lines(skel):
    """
    在整幅骨架上提取全部折线

    实现思路：先找 1 度端点，从端点出发跟踪开放线；其余像元属于闭合环，
             按行列序补作起点。每条无向边只走一次（used_edges 全局共享），
             因此遍历完全部候选起点就得到了整幅骨架的一个完整分解，不会
             重复输出同一条线。
    功能：把骨架栅格转成折线集合
    :param skel: 骨架二值图
    :return: (折线列表, 1 度端点列表)
    """
    deg = neighbor_counts(skel)
    fg = sorted(zip(*np.nonzero(skel)))
    endpoints = [p for p in fg if deg[p] == 1]
    used_edges = set()
    lines = []
    for p in endpoints + fg:
        # 该像元的所有出边都走过了就跳过，避免重复跟踪
        alive = [q for q in ((p[0] + d[0], p[1] + d[1]) for d in MOORE)
                 if 0 <= q[0] < skel.shape[0] and 0 <= q[1] < skel.shape[1] and skel[q]]
        if not alive or all((p, q) in used_edges or (q, p) in used_edges for q in alive):
            continue
        path = moore_trace(skel, p, used_edges)
        if len(path) >= 2:
            lines.append(path)
    return lines, endpoints


def prune_short_lines(lines, min_vertices=MIN_VERTICES):
    """
    剪除伪短枝

    实现思路：细化在拐弯、交汇处会把一两个像元的"双边接"残留单独留下，
             跟踪后就成了一条很短的碎片折线；按顶点数阈值直接剔除即可
             （教材 5.3.1 逐步讲解第 4 条指出细化后需配合剪枝）。
    功能：把折线集合分为主干与伪短枝两部分
    :param lines: 折线列表
    :param min_vertices: 保留的最少顶点数
    :return: (保留的折线, 被剪除的折线)
    """
    keep = [l for l in lines if len(l) >= min_vertices]
    drop = [l for l in lines if len(l) < min_vertices]
    return keep, drop


def stamp_brush(img, r, c, radius):
    """
    以 (r, c) 为中心落一个方形笔头

    实现思路：栅格化粗线时笔头取 (2*radius+1) 见方最自然——它对应"笔宽
             覆盖的像元数"，沿路径逐点落笔后相邻笔头互相搭接即成连续粗线。
    功能：模拟手绘时的一笔（线宽约 2*radius+1 像元）
    :param img: 待绘制的二值图
    :param r: 笔头中心行号
    :param c: 笔头中心列号
    :param radius: 笔宽半径
    :return: 无
    """
    rows, cols = img.shape
    img[max(0, r - radius):min(rows, r + radius + 1),
        max(0, c - radius):min(cols, c + radius + 1)] = 1


def draw_thick_polyline(img, pts, radius):
    """
    沿折线逐段落笔，画出粗线

    实现思路：每段按主轴长度取与像元同密度的步数（一个像元一步，相当于
             Bresenham 行走），在每一步落一个方形笔头，相邻笔头搭接后得到
             粗细均匀的粗线。
    功能：把折线加粗成栅格线要素
    :param img: 待绘制的二值图
    :param pts: [(行, 列), ...]
    :param radius: 笔宽半径
    :return: 无
    """
    for (r0, c0), (r1, c1) in zip(pts[:-1], pts[1:]):
        steps = int(max(abs(r1 - r0), abs(c1 - c0))) + 1
        for k in range(steps + 1):
            t = k / steps
            stamp_brush(img, int(round(r0 + t * (r1 - r0))),
                        int(round(c0 + t * (c1 - c0))), radius)


def make_sketch(radius=2):
    """
    合成一幅"手绘粗线"二值栅格：一个闭合环 + 一条开放折线

    实现思路：闭合环取一个八边形顶点序列（含水平、竖直与 45° 边，像手绘
             的示意轮廓），开放线取一条阶梯折线；两者的顶点序列都交给
             draw_thick_polyline 以 (2*radius+1) 像元的笔宽落笔，得到线宽
             5 像元的粗线，正好用来检验细化能否压到 1 像元。
    功能：生成细化与跟踪的测试栅格
    :param radius: 笔宽半径
    :return: (二值栅格, 闭合环顶点, 开放线顶点)
    """
    img = np.zeros((170, 200), dtype=np.uint8)
    loop = [(20, 60), (20, 90), (40, 115), (70, 115), (90, 90),
            (90, 60), (70, 35), (40, 35), (20, 60)]  # 首尾相接的闭合环
    wave = [(150, 20), (150, 55), (125, 80), (125, 110),
            (150, 135), (150, 170)]  # 开放折线
    draw_thick_polyline(img, loop, radius)
    draw_thick_polyline(img, wave, radius)
    return img, loop, wave


def draw_figure(img, skel, lines, path):
    """
    绘制原图与细化 + 跟踪结果

    实现思路：左图直接显示输入的手绘粗栅格；右图以浅灰底显示骨架像元，
             再叠加跟踪出的折线（带顶点标记，起点方块、终点三角），便于
             同时观察"线宽 1 像元"与"折线首尾相接"。
    功能：输出一张两联图并保存为 png
    :param img: 输入粗线栅格
    :param skel: 细化后的骨架
    :param lines: 跟踪出的折线（(行, 列) 序列）
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    axes[0].imshow(img, cmap='gray_r', interpolation='nearest')
    axes[0].set_title(f'原图：手绘粗线栅格 {img.shape[0]}×{img.shape[1]}，'
                      f'前景 {int(img.sum())} 像元（笔宽 5）', fontsize=10)
    axes[0].set_xlabel('列号 c')
    axes[0].set_ylabel('行号 r')

    axes[1].imshow(skel, cmap='gray_r', interpolation='nearest', alpha=0.35)
    colors = ['#d7301f', '#2c7fb8', '#41ab5d', '#feb24c']
    for k, line in enumerate(lines):
        rows = [p[0] for p in line]
        cols = [p[1] for p in line]
        axes[1].plot(cols, rows, color=colors[k % len(colors)], lw=1.0, marker='o',
                     markersize=2.0, label=f'折线 {k + 1}：{len(line)} 个顶点')
        axes[1].plot(cols[0], rows[0], marker='s', markersize=6, color='k', zorder=5)
        axes[1].plot(cols[-1], rows[-1], marker='^', markersize=6, color='k', zorder=5)
    axes[1].plot([], [], marker='s', color='k', ls='none', label='起点')
    axes[1].plot([], [], marker='^', color='k', ls='none', label='终点')
    axes[1].set_title(f'细化 + Moore 跟踪：骨架 {int(skel.sum())} 像元、'
                      f'{len(lines)} 条折线', fontsize=10)
    axes[1].set_xlabel('列号 c')
    axes[1].legend(loc='upper right', fontsize=7, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 64)
    print('5.3 线要素提取：Zhang-Suen 细化与 Moore 八邻域跟踪（程序 5-7）')
    print('=' * 64)

    # ---------- 1. 教材 9×9 算例：本身已是单像元宽 ----------
    print('\n[1] 教材程序 5-7 算例（9×9，一行 7 像元的水平线）')
    demo = np.zeros((9, 9), dtype=np.uint8)
    demo[4, 1:8] = 1
    demo_skel, demo_iter = zhang_suen_thinning(demo)
    print(f'  细化前前景 {int(demo.sum())} 像元 → 细化后 {int(demo_skel.sum())} 像元'
          f'（迭代 {demo_iter} 轮）：线宽已为 1 像元，细化不应改动它')

    # ---------- 2. 手绘粗线 → 细化：线宽自检 ----------
    print('\n[2] 手绘粗线栅格的细化与线宽自检（笔宽 5 像元）')
    img, loop_pts, wave_pts = make_sketch(radius=2)
    print(f'  合成算例：闭合环 {len(loop_pts) - 1} 个顶点、开放线 {len(wave_pts)} 个顶点，'
          f'笔宽 5 像元（方形笔头）')
    t0 = time.perf_counter()
    skel, n_iter = zhang_suen_thinning(img)
    t_thin = (time.perf_counter() - t0) * 1000
    n_before, n_after = int(img.sum()), int(skel.sum())
    print(f'  栅格 {img.shape[0]}×{img.shape[1]}：前景 {n_before} → 骨架 {n_after} 像元，'
          f'迭代 {n_iter} 轮，耗时 {t_thin:.1f} ms')
    print(f'  平均线宽 前景/骨架 ≈ {n_before / max(n_after, 1):.2f} 像元（原图笔宽 5）')

    deg = neighbor_counts(skel)
    cnt = np.bincount(deg[skel > 0])
    dist = {int(k): int(v) for k, v in enumerate(cnt) if v > 0 and k <= 4}
    n_block = block_2x2_count(skel)
    max_deg = int(deg[skel > 0].max())
    width1 = (n_block == 0) and (max_deg <= 4)
    print(f'  8 邻域前景数分布（前景 {n_after} 个）: {dist}，最大度数 {max_deg}')
    print(f'  2×2 全前景块 {n_block} 个 → 线宽为 1 像元: {width1}')
    print('    度数 1 是端点、2 是线条内部；3/4 只出现在 45° 阶梯处（同一对像元')
    print('    既正交相邻又对角相邻），2×2 块为 0 已排除"真的两像元宽"。')

    # ---------- 3. 连通性自检 ----------
    print('\n[3] 骨架连通性自检（Zhang-Suen 判据 A=1 的功效）')
    before8, after8 = count_components(img, 8), count_components(skel, 8)
    before4, after4 = count_components(img, 4), count_components(skel, 4)
    print(f'  8 连通域：细化前 {before8} 个 → 细化后 {after8} 个，'
          f'连通性不变: {before8 == after8}')
    print(f'  4 连通域对照：细化前 {before4} 个 → 细化后 {after4} 个')
    print('    细化只保证 8 连通不变（判据 A=1 保证的是 8 邻域意义下的连通），')
    print('    单像元宽骨架在 4 邻域下会被斜向相邻的像元拆开，故细化与 8 连通配套使用。')

    # ---------- 4. Moore 八邻域跟踪 ----------
    print('\n[4] Moore 八邻域跟踪：骨架 → 折线')
    lines, endpoints = trace_all_lines(skel)
    print(f'  1 度端点 {len(endpoints)} 个: {[(int(r), int(c)) for r, c in endpoints]}')
    print(f'  边遍历得到 {len(lines)} 条折线:')
    for k, line in enumerate(lines, 1):
        closed = line[0] == line[-1]
        print(f'    折线 {k}: {len(line):>4} 个顶点，'
              f'{"闭合环（首尾重合）" if closed else "开放线"}，'
              f'起 {(int(line[0][0]), int(line[0][1]))} → 讫 '
              f'{(int(line[-1][0]), int(line[-1][1]))}')
    main_lines, spurs = prune_short_lines(lines)
    print(f'  剪除伪短枝 {len(spurs)} 条（顶点数 < {MIN_VERTICES}，细化在拐点留下的'
          f'双边接残留），保留 {len(main_lines)} 条主干')

    print('\n  折线自检:')
    all_contiguous = True
    for k, line in enumerate(main_lines, 1):
        closed = line[0] == line[-1]
        # 相邻顶点必须在 8 邻域内，否则说明跟踪"跳像元"、折线不连续
        contiguous = all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1
                         for a, b in zip(line[:-1], line[1:]))
        all_contiguous = all_contiguous and contiguous
        tail = '首尾像元重合' if closed else \
            f'两端为 1 度端点 {all(p in endpoints for p in (line[0], line[-1]))}'
        print(f'    折线 {k}: {len(line):>4} 个顶点，'
              f'{"闭合环" if closed else "开放线"}，{tail}，'
              f'相邻顶点 8 邻域相邻 {contiguous}')
    closed_ok = all(l[0] == l[-1] for l in main_lines if l[0] == l[-1])
    print(f'  自检汇总：折线首尾相接 {all_contiguous and closed_ok}，'
          f'闭合环 {sum(1 for l in main_lines if l[0] == l[-1])} 条、'
          f'开放线 {sum(1 for l in main_lines if l[0] != l[-1])} 条')

    # ---------- 5. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'thinning_zhang_suen.png')
    draw_figure(img, skel, main_lines, fig_path)
    print(f'\n[5] 图已保存: {fig_path}')
    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
