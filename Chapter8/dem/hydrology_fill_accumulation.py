"""
填洼、D8 汇流累积、河网提取与流域划分
对应教材 8.11 节（程序 8-11）：程序 8-11 填洼、汇流累积、河网提取与流域划分

说明：
1. 填洼用 Priority-Flood（优先泛洪）：把全部边界像元按高程入最小堆，每次弹出当前
   最低像元并向 4 邻域扩散，邻域若低于"当前高程 + eps"就抬升到该值。弹出顺序
   等价于水从边界向内淹没的顺序，因此每个像元只被抬升到其溢出口高程，总抬升量
   最小。eps>0 用于破除平台——教材原版直接抬升到 z 会留下等高平台，平台上无严格
   下坡、D8 编码为 0，汇流累积就在平台上截断；加上 eps 后填洼结果处处严格下坡，
   流向图必然无环，自检"每个非边界像元都有更低邻居"才能成立。
2. 汇流累积把 D8 流向图看成"每个像元唯一指向下游"的反向树，按填洼后高程降序做
   拓扑递推 A(i,j)=1+ΣA(上游)（式 8-11）：处理某像元时，所有可能汇入它的上游都
   更高、其 A 已算出，故只需把 A 累加到下游。水量守恒须按式 (8-12) 对**终端出口**
   的 A 求和（应等于 mn），全图 acc.sum() 会沿路径重复计入中间像元，不能作校验。
3. 河网按阈值 τ 取 A≥τ 的像元，τ 越大保留的支流越少，故河网像元数随 τ 单调不增；
   流域用式 (8-13) 从出口沿反向流向漫水，因每个像元只有唯一下游，各流域互不相交
   且并集即研究区，于是"流域像元数之和 = 研究区像元数"可作为划分正确性的判据。
   本文件的自检项：填洼后内部洼地数为 0、出口累积量之和等于像元总数、河网像元数
   随阈值单调不增、各流域面积之和等于研究区像元数。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import heapq
import os
import time

import numpy as np

import matplotlib

matplotlib.use('Agg')  # 无界面后端，便于在服务器或无显示环境运行
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 教材 8.10 的八邻域方向编码（2 的幂次，与 ESRI 约定一致）
DIRS = [(0, 1, 1), (-1, 1, 2), (-1, 0, 4), (-1, -1, 8),
        (0, -1, 16), (1, -1, 32), (1, 0, 64), (1, 1, 128)]
OFFSET = {code: (di, dj) for di, dj, code in DIRS}


def make_dem(rows=96, cols=120, seed=2024):
    """
    合成一幅含河谷、山丘、噪声与三处闭合洼地的 DEM

    实现思路：解析式地形——整体自北向南倾斜，叠加三条并列的南向谷（离谷轴越远越高，
             谷间即分水岭）与两座高斯山丘，再叠正弦微地形和固定随机种子的观测噪声；
             最后在谷地内挖三个高斯碗状洼地，使填洼前后差异明显。三条谷各自在底边
             开口，形成三个出水口，便于演示多流域划分。
    功能：生成可直接用于水文分析的教学 DEM
    :param rows: 行数
    :param cols: 列数
    :param seed: 随机种子，保证结果可重复
    :return: (rows, cols) 的 float64 高程数组
    """
    rng = np.random.default_rng(seed)
    r = np.arange(rows, dtype=float)[:, None] * np.ones((1, cols))  # 行坐标
    c = np.ones((rows, 1)) * np.arange(cols, dtype=float)[None, :]  # 列坐标

    # 三条南向谷：谷轴略作正弦摆动，像元高程 = 整体南倾 + 到最近谷轴的横向抬升
    meander = 6.0 * np.sin(2 * np.pi * r / rows)
    dmin = np.full((rows, cols), np.inf)
    for c0 in (20.0, 62.0, 104.0):
        dmin = np.minimum(dmin, np.abs(c - (c0 + meander)))
    z = 150.0 - 55.0 * (r / (rows - 1)) + 0.9 * dmin ** 1.15

    # 两座高斯山丘，加厚分水岭
    for ri, ci, h, sr, sc in ((22, 41, 24.0, 12.0, 14.0), (70, 83, 20.0, 12.0, 12.0)):
        z += h * np.exp(-(((r - ri) ** 2) / (2 * sr ** 2) + ((c - ci) ** 2) / (2 * sc ** 2)))

    # 正弦微地形与观测噪声
    z += 1.6 * np.sin(2 * np.pi * r / 11.0) * np.cos(2 * np.pi * c / 17.0)
    z += rng.normal(0.0, 0.35, (rows, cols))

    # 三处闭合洼地：填洼需要把碗底抬到碗沿
    for ri, ci, depth, sr, sc in ((30, 62, 12.0, 5.0, 6.0), (58, 20, 9.0, 6.0, 5.0),
                                  (44, 104, 7.0, 4.0, 5.0)):
        z -= depth * np.exp(-(((r - ri) ** 2) / (2 * sr ** 2) + ((c - ci) ** 2) / (2 * sc ** 2)))
    return z


def priority_flood(dem, eps=1e-3):
    """
    Priority-Flood 优先泛洪填洼（教材程序 8-11 的 priority_flood）

    实现思路：全部边界像元先入最小堆（它们是水能流出的"已知溢出口"）；每次弹出
             当前最低像元 z，向 4 邻域扩散未访问像元：邻域高程不足 z+eps 时抬升
             到 z+eps，再入堆。弹出的值即该像元最终高程（此后不会被再抬高），
             故每个像元的抬升量恰为其溢出口高程，总抬升量最小。eps 破除平台，
             使填洼后每个非边界像元都有严格更低的上游邻居可用。
    功能：消除闭合洼地，返回只做必要抬升的填平 DEM
    :param dem: 二维高程数组
    :param eps: 抬升的最小坡度，eps>0 时填洼结果无平台
    :return: 与 dem 同形状的填平 DEM
    """
    rows, cols = dem.shape
    filled = np.array(dem, dtype=float, copy=True)
    visited = np.zeros((rows, cols), dtype=bool)
    heap = []
    for j in range(cols):
        for i in (0, rows - 1):
            if not visited[i, j]:
                visited[i, j] = True
                heap.append((filled[i, j], i, j))
    for i in range(rows):
        for j in (0, cols - 1):
            if not visited[i, j]:
                visited[i, j] = True
                heap.append((filled[i, j], i, j))
    heapq.heapify(heap)
    while heap:
        z, i, j = heapq.heappop(heap)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < rows and 0 <= nj < cols and not visited[ni, nj]:
                visited[ni, nj] = True
                if filled[ni, nj] < z + eps:
                    filled[ni, nj] = z + eps  # 抬升到溢出口高程（含 eps 坡度）
                heapq.heappush(heap, (filled[ni, nj], ni, nj))
    return filled


def count_inner_pits(filled):
    """
    统计填洼后仍存在的内部洼地像元数（每格是否有更低的八邻域邻居）

    实现思路：逐像元取 8 邻域的填平高程最小值，若不存在严格更低的邻居，说明该像元
             仍是无出流的洼地（或平台）。缺省边界像元不参与判定，因为水流允许
             流出研究区。
    功能：填洼正确性的判据，结果应为 0
    :param filled: 填平后的 DEM
    :return: 内部洼地像元数
    """
    rows, cols = filled.shape
    bad = 0
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            low = min(filled[i + di, j + dj] for di, dj, _ in DIRS)
            if not low < filled[i, j]:
                bad += 1
    return bad


def d8_direction(filled):
    """
    在填平 DEM 上计算 D8 流向编码（教材程序 8-11 的 d8_direction）

    实现思路：遍历全部像元（含边界，使边界像元也能指向区内的更低像元），在 8 个
             邻域中取坡度 (z0-zn)/d 最大者为流向，d 取 1 或 √2；无下坡或越界时
             编码为 0，表示水流离开研究区。
    功能：生成 D8 流向图
    :param filled: 填平后的 DEM
    :return: uint8 流向编码矩阵
    """
    rows, cols = filled.shape
    fd = np.zeros((rows, cols), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            best_slope, best_code = 0.0, 0
            for di, dj, code in DIRS:
                ni, nj = i + di, j + dj
                if 0 <= ni < rows and 0 <= nj < cols:
                    dist = np.sqrt(2) if di != 0 and dj != 0 else 1.0
                    slope = (filled[i, j] - filled[ni, nj]) / dist
                    if slope > best_slope:
                        best_slope, best_code = slope, code
            fd[i, j] = best_code
    return fd


def downstream(fd, i, j):
    """
    取像元的下游像元坐标

    实现思路：查流向编码 0 表示无下游（水流出界），否则按编码偏移得到下游坐标；
             是否越界由调用方判定（边界像元可能指向区外）。
    功能：D8 流向的一步映射
    :param fd: 流向编码矩阵
    :param i: 行号
    :param j: 列号
    :return: (i', j') 或 None
    """
    code = int(fd[i, j])
    if code == 0:
        return None
    di, dj = OFFSET[code]
    return (i + di, j + dj)


def flow_accumulation(filled, fd):
    """
    D8 汇流累积（教材程序 8-11 的 flow_accumulation）

    实现思路：填平 DEM 的高程降序即流向图的拓扑序——处理像元 (i,j) 时，任何可能
             汇入它的上游都严格更高、A 值已算出，故把 A(i,j) 直接累加到下游即可，
             每个像元只处理一次，复杂度 O(mn log(mn))（排序占主导，可用桶排降到
             线性）。
    功能：计算每个像元的上游像元总数（含自身），即汇流累积量
    :param filled: 填平后的 DEM
    :param fd: D8 流向编码
    :return: 与 filled 同形状的累积量矩阵（float，值为像元数）
    """
    rows, cols = filled.shape
    acc = np.ones((rows, cols), dtype=float)
    order = np.argsort(-filled, axis=None, kind='stable')
    for k in order:
        i, j = divmod(int(k), cols)
        nxt = downstream(fd, i, j)
        if nxt is not None and 0 <= nxt[0] < rows and 0 <= nxt[1] < cols:
            acc[nxt] += acc[i, j]
    return acc


def find_outlets(fd):
    """
    找终端出口：无下游或下游越界的像元

    实现思路：逐像元看 downstream 是否为空 / 越界，两者都表示水流离开研究区；
             式 (8-12) 的水量守恒只能对这些像元的 A 求和。
    功能：列出全部出水口
    :param fd: D8 流向编码
    :return: [(i, j), ...]
    """
    rows, cols = fd.shape
    out = []
    for i in range(rows):
        for j in range(cols):
            nxt = downstream(fd, i, j)
            if nxt is None or not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols):
                out.append((i, j))
    return out


def extract_streams(acc, tau):
    """
    按汇流阈值提取河网

    实现思路：教材 8.11.2 的流式河网定义——A(i,j)≥τ 的像元即为河道。τ 越大条件
             越严，故河网像元集合随 τ 单调缩小（可实现为"真值集合的包含关系"）。
    功能：返回河网布尔矩阵
    :param acc: 汇流累积量
    :param tau: 汇流阈值（像元数）
    :return: 与 acc 同形状的布尔矩阵
    """
    return acc >= tau


def delineate_watershed(fd, outlet):
    """
    从出口沿反向流向漫水划分流域（教材程序 8-11 的 delineate_watershed）

    实现思路：式 (8-13) 的可达集。把出口压栈，反复检查其 8 邻域中"下游正好是当前
             像元"的上游像元并入流域；因每个像元只有唯一下游，同一像元不可能从两
             个不同出口被漫到，每次入栈一次，复杂度 O(mn)。
    功能：给出单个出口控制的汇水范围
    :param fd: D8 流向编码
    :param outlet: 出口像元 (i, j)
    :return: 布尔矩阵，True 表示属于该流域
    """
    rows, cols = fd.shape
    basin = np.zeros((rows, cols), dtype=bool)
    basin[outlet] = True
    stack = [outlet]
    while stack:
        i, j = stack.pop()
        for di, dj, _ in DIRS:
            ni, nj = i + di, j + dj
            if 0 <= ni < rows and 0 <= nj < cols and not basin[ni, nj]:
                if downstream(fd, ni, nj) == (i, j):
                    basin[ni, nj] = True
                    stack.append((ni, nj))
    return basin


def label_watersheds(fd, outlets):
    """
    对全部出口划分流域并连续编号

    实现思路：按出口累积量从大到小编号（1 号最大流域，便于出图配色），逐个调用
             delineate_watershed 后写入标签图；若某像元已被更早（更大）的流域占用，
             说明编号逻辑有误，用断言暴露。
    功能：生成全区分流域标签图与各流域面积
    :param fd: D8 流向编码
    :param outlets: 出口列表
    :return: (标签图，0 为未归属；列表 [(出口, 像元数), ...])
    """
    labels = np.zeros(fd.shape, dtype=int)
    stats = []
    for k, o in enumerate(outlets, start=1):
        basin = delineate_watershed(fd, o)
        overlap = int((labels[basin] > 0).sum())
        assert overlap == 0, '流域之间存在重叠，说明反向漫水有误'
        labels[basin] = k
        stats.append((o, int(basin.sum())))
    return labels, stats


def draw_figure(dem, filled, acc, tau, labels, stats, path):
    """
    绘制"原始 DEM / 填洼后 / 汇流累积 / 河网与流域"四联图

    实现思路：前两幅用 terrain 色标对照填洼前后的地形，并用白色等值线勾出被抬升的
             洼地范围；第三幅对累积量取对数色标（LogNorm），否则主干与支流的数量级
             差异会把支流压成一片背景色；第四幅叠加河网像元与主要流域的着色。
    功能：输出一张 2×2 图并保存为 png
    :param dem: 原始 DEM
    :param filled: 填平后的 DEM
    :param acc: 汇流累积量
    :param tau: 出图用的河网阈值
    :param labels: 流域标签图
    :param stats: [(出口, 像元数), ...]，按标签顺序排列
    :param path: 图片保存路径
    :return: 无
    """
    raised = (filled - dem) > 1e-9  # 被抬升的像元即填洼范围（与统计口径一致）
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))

    ax = axes[0, 0]
    im = ax.imshow(dem, cmap='terrain', interpolation='nearest')
    ax.contour(raised, levels=[0.5], colors='cyan', linewidths=1.0, linestyles='--')
    ax.set_title(f'原始 DEM（{dem.shape[0]}×{dem.shape[1]}，青色虚线为闭合洼地）', fontsize=10)
    ax.set_xlabel('列号 c')
    ax.set_ylabel('行号 r')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='高程 / m')

    ax = axes[0, 1]
    im = ax.imshow(filled, cmap='terrain', interpolation='nearest')
    ax.contour(raised, levels=[0.5], colors='w', linewidths=1.0, linestyles='--')
    ax.set_title(f'Priority-Flood 填洼后（抬升 {int(raised.sum())} 个像元，'
                 f'最大抬升 {float((filled - dem).max()):.2f} m）', fontsize=10)
    ax.set_xlabel('列号 c')
    ax.set_ylabel('行号 r')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='高程 / m')

    ax = axes[1, 0]
    im = ax.imshow(acc, cmap='Blues', norm=LogNorm(vmin=1, vmax=acc.max()),
                   interpolation='nearest')
    ax.contour(raised, levels=[0.5], colors='#d7301f', linewidths=0.8, linestyles=':')
    ax.set_title(f'汇流累积量（对数色标，最大 {int(acc.max())} 像元）', fontsize=10)
    ax.set_xlabel('列号 c')
    ax.set_ylabel('行号 r')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='上游像元数 A')

    ax = axes[1, 1]
    river = extract_streams(acc, tau)
    # 只给面积较大的流域上色，零碎小流域留灰底，避免图例过密
    keep = [k for k, (o, n) in enumerate(stats, start=1) if n >= 0.02 * acc.size]
    shown = np.where(np.isin(labels, keep), labels, 0)
    masked = np.ma.masked_where(shown == 0, shown)
    ax.imshow(np.ones_like(acc), cmap='Greys', vmin=0, vmax=3,
              interpolation='nearest')  # 灰色底图代替空白
    ax.imshow(masked, cmap='tab10', interpolation='nearest', alpha=0.55)
    ax.contour(river, levels=[0.5], colors='#08306b', linewidths=1.0)
    ax.set_title(f'河网（τ={tau}，{int(river.sum())} 像元）与流域划分'
                 f'（{len(stats)} 个出口）', fontsize=10)
    ax.set_xlabel('列号 c')
    ax.set_ylabel('行号 r')

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 68)
    print('8.11 填洼、汇流累积、河网提取与流域划分（程序 8-11）')
    print('=' * 68)

    # ---------- 1. 合成 DEM ----------
    dem = make_dem()
    rows, cols = dem.shape
    print(f'\n[1] 合成 DEM：{rows}×{cols}，共 {dem.size} 个像元，'
          f'高程 {dem.min():.1f} ~ {dem.max():.1f} m')

    # ---------- 2. 填洼 ----------
    print('\n[2] Priority-Flood 填洼（eps=1e-3 破除平台）')
    t0 = time.perf_counter()
    filled = priority_flood(dem)
    t_fill = time.perf_counter() - t0
    delta = filled - dem
    print(f'  填洼耗时 {t_fill * 1000:.0f} ms；被抬升像元 {int((delta > 1e-9).sum())} 个'
          f'（占 {(delta > 1e-9).mean():.1%}），最大抬升 {delta.max():.2f} m')
    pits_before = count_inner_pits(dem)
    pits_after = count_inner_pits(filled)
    print(f'  内部洼地数：原始 DEM {pits_before} 个 → 填洼后 {pits_after} 个'
          f'（自检：填洼后应为 0，实际 {"通过" if pits_after == 0 else "失败"}）')
    print(f'  填洼后无平台（每个非边界像元都有严格更低的邻居）: {pits_after == 0}')

    # ---------- 3. 流向与汇流累积 ----------
    print('\n[3] D8 流向与汇流累积')
    t0 = time.perf_counter()
    fd = d8_direction(filled)
    acc = flow_accumulation(filled, fd)
    t_acc = time.perf_counter() - t0
    no_dir = int((fd == 0).sum())
    print(f'  流向 + 累积耗时 {t_acc * 1000:.0f} ms；编码为 0（无区内下游）的像元 {no_dir} 个')
    outlets = find_outlets(fd)
    out_acc = [float(acc[o]) for o in outlets]
    print(f'  终端出口 {len(outlets)} 个，累积量 {[int(v) for v in out_acc]}')
    print(f'  式 (8-12) 守恒：出口累积量之和 = {int(sum(out_acc))}，研究区像元数 = {dem.size}'
          f' → {"一致" if int(sum(out_acc)) == dem.size else "不一致"}')
    print(f'  对照：全图 acc.sum() = {int(acc.sum())}（沿路径重复计入中间像元，'
          f'多出 {int(acc.sum()) - dem.size}，故不能用作守恒检验）')
    main_outlet = max(outlets, key=lambda o: acc[o])
    print(f'  最大出口 {main_outlet}，累积量 {int(acc[main_outlet])}'
          f'（占研究区 {acc[main_outlet] / dem.size:.1%}）')

    # ---------- 4. 河网阈值与单调性 ----------
    print('\n[4] 河网提取：阈值 τ 与河网像元数（自检：随 τ 单调不增）')
    taus = [5, 15, 40, 100, 200, 400]
    counts = []
    for tau in taus:
        river = extract_streams(acc, tau)
        counts.append(int(river.sum()))
        print(f'  τ={tau:4d}：河网 {int(river.sum()):5d} 像元，'
              f'占研究区 {(river.sum() / dem.size):.2%}，密度 {river.sum() / acc.size * 1e4:.2f} 像元/万像元')
    mono = all(a >= b for a, b in zip(counts, counts[1:]))
    # 单调不增还应体现为集合的包含关系（更严格的判据）
    subset = all(np.all(extract_streams(acc, b) <= extract_streams(acc, a))
                 for a, b in zip(taus, taus[1:]))
    print(f'  河网像元数随 τ 单调不增: {mono}；相邻阈值的河网满足集合包含关系: {subset}')

    # ---------- 5. 流域划分 ----------
    print('\n[5] 流域划分（从出口沿反向流向漫水）')
    outlets_sorted = sorted(outlets, key=lambda o: -acc[o])
    labels, stats = label_watersheds(fd, outlets_sorted)
    total_basin = sum(n for _, n in stats)
    for k, (o, n) in enumerate(stats, start=1):
        print(f'  流域 {k}：出口 {o}，{n} 像元（占 {n / dem.size:.1%}）')
    print(f'  流域像元数之和 = {total_basin}，研究区像元数 = {dem.size}'
          f' → {"一致（且各流域互不相交）" if total_basin == dem.size else "不一致"}')
    print(f'  未被任何流域覆盖的像元: {int((labels == 0).sum())} 个')
    print('  注：出口位于第 0 行的流域是边界局部高点导致的北向出流，'
          '其水流由北侧离开研究区，仍计入水量守恒')

    # ---------- 6. 出图 ----------
    tau_fig = 60
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'hydrology_fill_accumulation.png')
    draw_figure(dem, filled, acc, tau_fig, labels, stats, fig_path)
    print(f'\n[6] 图已保存: {fig_path}')

    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
