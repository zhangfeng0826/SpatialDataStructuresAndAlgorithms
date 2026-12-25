"""
Geodatabase 按需拓扑规则验证（无缝隙、不重叠）与脏区定位
对应教材 2.4.2 节（Geodatabase 的规则驱动拓扑）与程序 2-4

说明：
1. Geodatabase 不强制把共享边界抽成弧段，每个面独立存完整坐标环（简单要素存储），
   拓扑是附加在要素数据集上的「拓扑对象」，由用户按需创建、执行验证（Validate）。
   验证器只检查脏区（dirty area）内的要素，把违规位置记为错误要素或错误标注，
   允许错误暂时存在，修正后再重验；这正是它与 Coverage 强制拓扑的根本差别。
2. 「无缝隙」「不重叠」两条规则可由教材式 (2-3) 的面积条件精确表述：研究区域内部
   未被覆盖的面积为 0，任两面交面积也为 0。程序针对轴对齐矩形地块，用坐标网格
   剖分求这两个积分：把研究区域外框与所有面的边界值合并排序，单元内部覆盖状态恒定，
   故按单元中心点统计被几个面覆盖即可——0 次即缝隙、大于 1 次即重叠。
3. 程序用四种编辑状态对拍：初始正确、缝隙（C 上界 2.0→1.8）、重叠（2.0→2.3）与
   两者兼有（B 左界右移造缝隙 + C 上界抬高造重叠）。每种状态都把网格剖分得到的
   错误面积与解析值、与 80 万点蒙特卡洛估计三方对照，并核对脏区外包矩形是否与
   人工推算一致；最后以细网格覆盖次数热力图呈现两块脏区。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import os
import time

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BOUNDS = (0.0, 0.0, 6.0, 4.0)  # 研究区域外框 R
# 统一示例的正确状态：每个面 = 独立坐标环的外包矩形 (xmin, ymin, xmax, ymax)
OK = {'A': (0.0, 0.0, 2.0, 4.0), 'B': (2.0, 2.0, 6.0, 4.0), 'C': (2.0, 0.0, 6.0, 2.0)}
GAP = dict(OK, C=(2.0, 0.0, 6.0, 1.8))       # 误把 C 的上界由 2.0 拖到 1.8
OVERLAP = dict(OK, C=(2.0, 0.0, 6.0, 2.3))   # 误把 C 的上界由 2.0 拖到 2.3
# 组合错误：B 的左界右移 0.2 造出缝隙，同时 C 上界抬到 2.3 造出重叠
BOTH = dict(OK, B=(2.2, 2.0, 6.0, 4.0), C=(2.0, 0.0, 6.0, 2.3))

FILL = {'A': '#8dd3c7', 'B': '#fdb462', 'C': '#b3de69'}  # 三个面的填充色


def rect_area(r):
    """
    轴对齐矩形面积
    :param r: (xmin, ymin, xmax, ymax)
    :return: 面积
    """
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def fmt_rect(r):
    """
    脏区外包矩形的可读格式
    :param r: (xmin, ymin, xmax, ymax) 或 None
    :return: 字符串
    """
    return '无' if r is None else '[%.2f,%.2f]-[%.2f,%.2f]' % r


def partition_axes(faces, bounds=BOUNDS):
    """
    收集坐标网格剖分的网格线

    实现思路：把所有面的四条边界值与研究区域外框的边界值合并去重并排序；轴对齐
             矩形下这些网格线之间的单元内部覆盖状态恒定，剖分因此是精确的。
    功能：给出剖分用的 x、y 网格线
    :param faces: {面编号: 矩形}
    :param bounds: 研究区域外框
    :return: (升序 x 网格线列表, 升序 y 网格线列表)
    """
    rects = [bounds] + list(faces.values())
    xs = sorted({v for r in rects for v in (r[0], r[2])})
    ys = sorted({v for r in rects for v in (r[1], r[3])})
    return xs, ys


def validate(faces, bounds=BOUNDS, eps=1e-9):
    """
    对轴对齐矩形要素类执行 Must Not Have Gaps / Must Not Overlap

    实现思路：由 partition_axes 得到剖分网格线后，逐单元取中心点统计被几个面覆盖：
             0 次记为缝隙单元格，大于 1 次记为重叠单元格，两者面积求和就是式 (2-3)
             的两个积分；脏区取全部违规单元的外包矩形，涉及要素取与该矩形相交或
             接触的面（即验证器需要重验的对象）。
    功能：按需拓扑规则验证 + 脏区定位
    :param faces: {面编号: (xmin, ymin, xmax, ymax)}
    :param bounds: 研究区域外框
    :param eps: 容差，"接触"也算相交，用于筛选需重验的要素
    :return: (缝隙单元列表, 重叠单元列表, 脏区外包矩形或 None, 涉及要素列表)
    """
    xs, ys = partition_axes(faces, bounds)
    gaps, overlaps = [], []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            c = (xs[i], ys[j], xs[i + 1], ys[j + 1])
            xm, ym = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2  # 单元中心
            cnt = sum(1 for x0, y0, x1, y1 in faces.values()
                      if x0 < xm < x1 and y0 < ym < y1)
            if cnt == 0:
                gaps.append(c)       # 违反 Must Not Have Gaps
            elif cnt > 1:
                overlaps.append(c)   # 违反 Must Not Overlap
    bad = gaps + overlaps
    dirty = (min(c[0] for c in bad), min(c[1] for c in bad),
             max(c[2] for c in bad), max(c[3] for c in bad)) if bad else None
    touched = sorted({k for k, r in faces.items() for c in bad
                      if r[0] <= c[2] + eps and r[2] >= c[0] - eps
                      and r[1] <= c[3] + eps and r[3] >= c[1] - eps})
    return gaps, overlaps, dirty, touched


def error_areas(gaps, overlaps):
    """
    汇总两类违规单元的面积，对应式 (2-3) 的两个积分
    :param gaps: 缝隙单元列表
    :param overlaps: 重叠单元列表
    :return: (缝隙总面积, 重叠总面积)
    """
    return sum(rect_area(c) for c in gaps), sum(rect_area(c) for c in overlaps)


def monte_carlo_areas(faces, bounds=BOUNDS, n=800000, seed=2024):
    """
    蒙特卡洛估算缝隙与重叠面积，作为网格剖分算法的独立交叉验证

    实现思路：在研究区域内均匀撒 n 个随机点，统计覆盖次数为 0 与大于 1 的点所占
             比例，再乘研究区域面积，即得两个面积的无偏估计，标准差约
             area·sqrt(p(1-p)/n)，与剖分算法无任何共用逻辑。
    功能：给出第二路（随机）面积估计
    :param faces: {面编号: 矩形}
    :param bounds: 研究区域外框
    :param n: 采样点数
    :param seed: 随机种子，保证结果可重复
    :return: (缝隙面积估计, 重叠面积估计)
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(bounds[0], bounds[2], n)
    y = rng.uniform(bounds[1], bounds[3], n)
    cnt = np.zeros(n, dtype=np.int16)
    for x0, y0, x1, y1 in faces.values():
        cnt += (x > x0) & (x < x1) & (y > y0) & (y < y1)
    total = rect_area(bounds)
    return float(np.mean(cnt == 0) * total), float(np.mean(cnt >= 2) * total)


def raster_counts(faces, bounds=BOUNDS, nx=640, ny=420):
    """
    把研究区域网格化为规则像元，统计每个像元被几个面覆盖

    实现思路：取像元中心为采样点，对每个面做向量化的包含判断并累加计数；计数 0
             即缝隙、≥2 即重叠，正是热力图要突出的两类脏区。
    功能：生成覆盖次数栅格（仅用于绘制脏区热力图）
    :param faces: {面编号: 矩形}
    :param bounds: 研究区域外框
    :param nx: 列数
    :param ny: 行数
    :return: 覆盖次数栅格（行 0 对应 ymin）
    """
    xs = bounds[0] + (np.arange(nx) + 0.5) * (bounds[2] - bounds[0]) / nx
    ys = bounds[1] + (np.arange(ny) + 0.5) * (bounds[3] - bounds[1]) / ny
    gx, gy = np.meshgrid(xs, ys)
    cnt = np.zeros((ny, nx), dtype=np.int8)
    for x0, y0, x1, y1 in faces.values():
        cnt += ((gx > x0) & (gx < x1) & (gy > y0) & (gy < y1))
    return cnt


def draw_figure(panels, path):
    """
    绘制两块网格化的脏区热力图（缝隙、重叠各一幅）

    实现思路：每幅图把研究区域划为细网格，用覆盖次数着色（浅色=覆盖一次，最深色=
    覆盖两次以上，白色=0 次），再把违规单元叠一层红色半透明图层，并画出要素轮廓、
    编号与脏区外包矩形虚线框，使脏区位置与受影响要素一目了然。
    功能：输出一张两联图并保存为 png
    :param panels: [(标题, {面编号: 矩形}, 'gap' 或 'overlap'), ...]
    :param path: 图片保存路径
    :return: 无
    """
    # imshow 的 extent 顺序为 (left, right, bottom, top)，与 (xmin,ymin,xmax,ymax) 不同
    ext = (BOUNDS[0], BOUNDS[2], BOUNDS[1], BOUNDS[3])
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    for ax, (title, faces, kind) in zip(axes, panels):
        cnt = raster_counts(faces)
        im = ax.imshow(cnt, origin='lower', extent=ext, cmap='Blues',
                       vmin=0, vmax=2, interpolation='nearest')
        mask = (cnt == 0) if kind == 'gap' else (cnt >= 2)
        overlay = np.zeros(cnt.shape + (4,))
        overlay[mask] = (0.85, 0.12, 0.10, 0.72)  # 违规单元统一涂红
        ax.imshow(overlay, origin='lower', extent=ext, interpolation='nearest')
        for name, r in faces.items():
            ax.add_patch(Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1],
                                   fill=False, ec='#222222', lw=1.3, zorder=3))
            ax.text((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, name, ha='center',
                    va='center', fontsize=13, fontweight='bold', zorder=4,
                    bbox=dict(fc=FILL[name], ec='#222222', alpha=0.85, pad=2.5))
        gaps, overlaps, dirty, _ = validate(faces)
        # 违规单元直接描边，避免热力图层看不清边界
        for c in (gaps if kind == 'gap' else overlaps):
            ax.add_patch(Rectangle((c[0], c[1]), c[2] - c[0], c[3] - c[1],
                                   fill=False, ec='#b2182b', lw=0.6, ls='-', zorder=5))
        if dirty is not None:
            ax.add_patch(Rectangle((dirty[0], dirty[1]), dirty[2] - dirty[0],
                                   dirty[3] - dirty[1], fill=False, ec='#b2182b',
                                   lw=1.8, ls='--', zorder=6))
        ax.set_xlim(BOUNDS[0], BOUNDS[2])
        ax.set_ylim(BOUNDS[1], BOUNDS[3])
        ax.set_aspect('equal')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 1, 2],
                     label='覆盖次数（0=缝隙，≥2=重叠）')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 78)
    print('2.4.2 Geodatabase 按需拓扑规则验证与脏区定位（程序 2-4）')
    print('=' * 78)

    SCENARIOS = [('初始正确', OK), ('缝隙编辑', GAP), ('重叠编辑', OVERLAP), ('组合错误', BOTH)]
    FACE_OF = dict(SCENARIOS)
    # 解析期望值：前三个直接由教材表 2-12 给出，组合错误按面积手算
    EXPECT = {'初始正确': (0.0, 0.0), '缝隙编辑': (0.80, 0.0),
              '重叠编辑': (0.0, 1.20), '组合错误': (0.34, 1.14)}
    EXPECT_DIRTY = {'初始正确': None, '缝隙编辑': (2.0, 1.8, 6.0, 2.0),
                    '重叠编辑': (2.0, 2.0, 6.0, 2.3), '组合错误': (2.0, 2.0, 6.0, 4.0)}

    # ---------- 1. 按需验证结果 ----------
    print('\n[1] 按需验证结果（式 (2-3)：缝隙面积为 0 且重叠面积为 0 才算合法）')
    results = {}
    for name, faces in SCENARIOS:
        gaps, overlaps, dirty, touched = validate(faces)
        ag, ao = error_areas(gaps, overlaps)
        rules = []
        if ag > 1e-9:
            rules.append('Must Not Have Gaps(%.2f)' % ag)
        if ao > 1e-9:
            rules.append('Must Not Overlap(%.2f)' % ao)
        results[name] = (gaps, overlaps, dirty, touched, ag, ao)
        verdict = '、'.join(rules) if rules else '验证通过'
        print('  %s: %s | 脏区=%s | 涉及要素=%s'
              % (name, verdict, fmt_rect(dirty), touched if touched else '无'))
        print('      违规单元：缝隙 %d 个、重叠 %d 个' % (len(gaps), len(overlaps)))

    # ---------- 2. 错误面积三重对拍 ----------
    print('\n[2] 错误面积对拍：坐标网格剖分 vs 解析期望 vs 蒙特卡洛（80 万点）')
    print('  %-8s%12s%12s%12s%12s%20s%8s'
          % ('状态', '缝隙(剖分)', '缝隙(解析)', '重叠(剖分)', '重叠(解析)', '蒙特卡洛(缝/重)', '结论'))
    tol = 0.05
    all_ok = True
    for name, faces in SCENARIOS:
        ag, ao = results[name][4], results[name][5]
        eg, eo = EXPECT[name]
        mg, mo = monte_carlo_areas(faces)
        ok = (abs(ag - eg) < 1e-9 and abs(ao - eo) < 1e-9
              and abs(mg - eg) < tol and abs(mo - eo) < tol)
        all_ok = all_ok and ok
        print('  %-8s%12.2f%12.2f%12.2f%12.2f%14.3f/%-5.3f%8s'
              % (name, ag, eg, ao, eo, mg, mo, '一致' if ok else '不一致'))
    print('  四种状态的剖分面积与解析值%s（蒙特卡洛为独立随机估计，容差 %.2f）'
          % ('全部一致' if all_ok else '存在不一致', tol))

    # ---------- 3. 脏区定位对拍 ----------
    print('\n[3] 脏区定位对拍')
    dirty_ok = 0
    for name, _ in SCENARIOS:
        dirty = results[name][2]
        exp = EXPECT_DIRTY[name]
        ok = (dirty is None) if exp is None else (dirty == exp)
        dirty_ok += ok
        print('  %s: 脏区 %s，推算值 %s → %s；涉及要素 %s'
              % (name, fmt_rect(dirty), fmt_rect(exp),
                 '一致' if ok else '不一致', results[name][3] or '无'))
    print('  四种状态的脏区内包矩形 %d/4 %s' % (dirty_ok, '全部一致' if dirty_ok == 4 else '存在不一致'))
    print('  说明：缝隙与重叠都在 C 的上边界一带，故脏区只覆盖 [2,1.8/2.0]~[6,2/2.3] 这条带；'
          '验证器只需重验与其相交的要素')
    print('  注意：A 的东边界在 y∈[1.8,2.0] 一段"悬空"，没有面与之配对——这正是缝隙的'
          '几何表现，但它本身不是面，故 A 也需要重验')

    # ---------- 4. 脏区对验证范围的作用 ----------
    print('\n[4] 脏区对验证范围的作用（剖分单元数）')
    for name, faces in SCENARIOS:
        gaps, overlaps = results[name][0], results[name][1]
        xs, ys = partition_axes(faces)
        total = (len(xs) - 1) * (len(ys) - 1)
        bad = len(gaps) + len(overlaps)
        print('  %s: 剖分单元 %d 个，其中违规单元 %d 个（%.0f%%）'
              % (name, total, bad, bad / total * 100))
    print('  结论：按需验证只碰脏区内的单元，要素规模大时这也是 Geodatabase 把拓扑'
          '做成"可选规则"的现实理由')

    # ---------- 5. 出图 ----------
    panels = []
    for key, kind, rule in (('缝隙编辑', 'gap', 'Must Not Have Gaps'),
                            ('重叠编辑', 'overlap', 'Must Not Overlap')):
        gaps, overlaps, dirty, _, ag, ao = results[key]
        err = ag if kind == 'gap' else ao
        panels.append(('C 上界 %s：%s\n错误面积 %.2f，脏区 %s'
                       % ('拖到 1.8' if kind == 'gap' else '抬到 2.3', rule, err, fmt_rect(dirty)),
                       FACE_OF[key], kind))
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'topology_rules.png')
    draw_figure(panels, fig_path)
    print('\n[5] 图已保存: %s' % fig_path)
    print('\n全部完成，总耗时 %.2f s' % (time.perf_counter() - t_start))
