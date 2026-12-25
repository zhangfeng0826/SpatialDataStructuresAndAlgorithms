"""
点云地面滤波与 DEM/DSM/CHM 生成
对应教材 7.5 节：当采样点从"一万个"变成"十亿个"

说明：
1. 机载 LiDAR 的首回波大量打在树冠与屋顶上，直接内插得到的是 DSM 而不是 DEM，
   因此内插之前必须先做地面滤波，次序不可交换（先滤波后内插）。
2. 本文件用固定种子合成一份"地面起伏 + 建筑 + 植被"的点云（含 10 cm 单点噪声），
   地面点、建筑点与植被点各带真实标记，因而可以定量评价滤波效果。
3. 地面滤波采用形态学开运算（先取最小值腐蚀、再取最大值膨胀，等价于
   scipy.ndimage.grey_opening），窗口 w 必须大于最大非地面地物的水平尺度；
   文件对比 w=9、15、31 三种窗口的漏分/误分，验证 7.5.2 的这条判据。
4. 点云到格网比较三条路径：格内最低点、格内中值、反距离加权（IDW），
   并给出与真实地面的 RMSE，用数值说明"点云单点误差 ≠ DEM 误差"（7.5.4）。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import math
import os
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

AREA = 200.0        # 研究区边长（米）
CELL = 1.0          # 目标格网边长（米）
SIGMA = 0.10        # 单点高程噪声（米，1σ），对应机载 LiDAR 的 10 cm 量级
COLS = int(AREA / CELL)
ROWS = int(AREA / CELL)

# 三处建筑（矩形：中心 x, 中心 y, 宽, 高）与六处植被（中心 x, 中心 y, 冠幅半径）
BUILDINGS = [(45.0, 55.0, 26.0, 18.0), (120.0, 40.0, 32.0, 22.0), (150.0, 150.0, 18.0, 14.0)]
TREES = [(30.0, 130.0, 6.0), (70.0, 160.0, 5.0), (95.0, 105.0, 7.0),
         (160.0, 95.0, 6.0), (110.0, 175.0, 5.0), (185.0, 60.0, 6.0)]


def ground_surface(x, y):
    """
    真实地面（解析式），用于评价滤波与内插的误差

    实现思路：低频正弦面叠加整体缓坡，模拟丘陵地形，保证"地面"是光滑可微的。
    功能：给出任意平面位置的真实地面高程
    :param x: 东坐标（米），可为数组
    :param y: 北坐标（米），可为数组
    :return: 地面高程
    """
    return 100.0 + 4.0 * np.sin(x / 70.0) + 3.0 * np.cos(y / 90.0) + 0.04 * y


def synth_point_cloud(seed=2024):
    """
    合成机载 LiDAR 点云

    实现思路：地面点按 1.5 点/m² 均匀撒布并叠加 10 cm 噪声（建筑轮廓内不布点，
             因为屋顶之下没有地面回波）；建筑只在屋顶撒点（高度 8～13 m）；
             植被在圆形冠幅内按椭球面撒点（高度 6～12 m），冠下仍有地面回波。
             每点附 is_ground 真值与 layer 标记，便于评价滤波精度。
    功能：生成演示点云
    :param seed: 随机种子
    :return: (x, y, z, is_ground, layer) 五个一维数组
    """
    rng = np.random.default_rng(seed)
    xs, ys, zs, lab, lay = [], [], [], [], []

    # 地面点：1.5 点/m²；建筑下方没有地面回波，须剔除（真实点云同理）
    n_ground = int(1.5 * AREA * AREA)
    gx = rng.uniform(0, AREA, n_ground)
    gy = rng.uniform(0, AREA, n_ground)
    under_roof = np.zeros(n_ground, dtype=bool)
    for cx, cy, w, h in BUILDINGS:
        under_roof |= (np.abs(gx - cx) <= w / 2) & (np.abs(gy - cy) <= h / 2)
    gx, gy = gx[~under_roof], gy[~under_roof]
    gz = ground_surface(gx, gy) + rng.normal(0, SIGMA, len(gx))
    xs.append(gx)
    ys.append(gy)
    zs.append(gz)
    lab.append(np.ones(len(gx), dtype=bool))
    lay.append(np.zeros(len(gx), dtype=np.uint8))  # 0 地面

    # 建筑：屋顶撒点
    for k, (cx, cy, w, h) in enumerate(BUILDINGS):
        n = 1200
        bx = rng.uniform(cx - w / 2, cx + w / 2, n)
        by = rng.uniform(cy - h / 2, cy + h / 2, n)
        height = 8.0 + 2.5 * k
        bz = ground_surface(bx, by) + height + rng.normal(0, SIGMA, n)
        xs.append(bx)
        ys.append(by)
        zs.append(bz)
        lab.append(np.zeros(n, dtype=bool))
        lay.append(np.ones(n, dtype=np.uint8))       # 1 建筑

    # 植被：椭球冠层
    for k, (cx, cy, r) in enumerate(TREES):
        n = 900
        ang = rng.uniform(0, 2 * math.pi, n)
        rr = r * np.sqrt(rng.uniform(0, 1, n))
        tx = cx + rr * np.cos(ang)
        ty = cy + rr * np.sin(ang)
        top = 6.0 + 1.2 * k                            # 树高
        tz = ground_surface(tx, ty) + top * (1 - (rr / r) ** 2) * 1.0 + rng.normal(0, SIGMA, n)
        xs.append(tx)
        ys.append(ty)
        zs.append(tz)
        lab.append(np.zeros(n, dtype=bool))
        lay.append(np.full(n, 2, dtype=np.uint8))      # 2 植被

    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(zs),
            np.concatenate(lab), np.concatenate(lay))


def bin_index(x, y):
    """
    把平面坐标映射到格网线性下标
    :param x: 东坐标
    :param y: 北坐标
    :return: 线性下标（行优先，行号对应 y）
    """
    j = np.clip((x / CELL).astype(int), 0, COLS - 1)
    i = np.clip((y / CELL).astype(int), 0, ROWS - 1)
    return i * COLS + j


def fill_holes(grid, cells=1):
    """
    用最近有效值填补空洞

    实现思路：对 nan 掩膜做欧氏距离变换并取最近邻下标，直接把最近有效像元的值
             搬过来；仅用于出图与统计，真实工程应把空洞保留为无数据。
    功能：填补栅格空洞
    :param grid: 二维数组，含 nan
    :param cells: 参与填补的最大距离（像元数）
    :return: 填补后的二维数组
    """
    mask = np.isnan(grid)
    if not mask.any():
        return grid
    dist, idx = ndi.distance_transform_edt(mask, return_indices=True)
    filled = grid[tuple(idx)]
    filled[dist > cells] = np.nan
    return filled


def bin_lowest(x, y, z):
    """
    格内最低点（路径一的一种）

    实现思路：用 np.minimum.at 按格网下标做分散最小值归约，空格保持 nan。
    功能：最低点法成格网
    :param x: 东坐标
    :param y: 北坐标
    :param z: 高程
    :return: (ROWS, COLS) 栅格，空格为 nan
    """
    idx = bin_index(x, y)
    flat = np.full(ROWS * COLS, np.inf)
    np.minimum.at(flat, idx, z)
    grid = flat.reshape(ROWS, COLS)
    grid[np.isinf(grid)] = np.nan
    return grid


def bin_highest(x, y, z):
    """
    格内最高点：DSM 的粗略生成方式（全部首回波）
    :param x: 东坐标
    :param y: 北坐标
    :param z: 高程
    :return: 栅格，空格为 nan
    """
    idx = bin_index(x, y)
    flat = np.full(ROWS * COLS, -np.inf)
    np.maximum.at(flat, idx, z)
    grid = flat.reshape(ROWS, COLS)
    grid[np.isinf(grid)] = np.nan
    return grid


def bin_median(x, y, z):
    """
    格内中值（路径一的稳健版本）

    实现思路：按格网下标稳定排序后，用 searchsorted 求出每格的起止区间，
             逐格取中值；中值能抵抗个别噪声低点与残留的高点。
    功能：中值法成格网
    :param x: 东坐标
    :param y: 北坐标
    :param z: 高程
    :return: 栅格，空格为 nan
    """
    idx = bin_index(x, y)
    order = np.argsort(idx, kind='stable')
    idx_s, z_s = idx[order], z[order]
    starts = np.searchsorted(idx_s, np.arange(ROWS * COLS), side='left')
    ends = np.searchsorted(idx_s, np.arange(ROWS * COLS), side='right')
    flat = np.full(ROWS * COLS, np.nan)
    for c in np.nonzero(ends > starts)[0]:
        flat[c] = np.median(z_s[starts[c]:ends[c]])
    return flat.reshape(ROWS, COLS)


def idw_grid(x, y, z, k=8, power=2):
    """
    反距离加权（IDW）内插成格网（路径二）

    实现思路：以 cKDTree 为每个格网中心找 k 个最近点，按 1/d^power 加权求和；
             与逐点遍历相比只改索引结构，公式仍是 7.2.5 的 IDW。
    功能：IDW 内插
    :param x: 东坐标
    :param y: 北坐标
    :param z: 高程
    :param k: 邻点个数
    :param power: 幂次 p
    :return: 栅格
    """
    tree = cKDTree(np.column_stack([x, y]))
    cx = (np.arange(COLS) + 0.5) * CELL
    cy = (np.arange(ROWS) + 0.5) * CELL
    gx, gy = np.meshgrid(cx, cy)
    centers = np.column_stack([gx.ravel(), gy.ravel()])
    d, idx = tree.query(centers, k=k)
    d = np.maximum(d, 1e-6)
    w = 1.0 / d ** power
    vals = (w * z[idx]).sum(axis=1) / w.sum(axis=1)
    return vals.reshape(ROWS, COLS)


def ground_filter(x, y, z, window, tol=0.5):
    """
    形态学开运算地面滤波（7.5.2 的第一类方法）

    实现思路：先把全部点归约为"格内最低点"栅格（最近回波优先），空洞用最近值补，
             再做灰度开运算（先腐蚀取最小、后膨胀取最大）；原始点与开运算面
             的高差小于 tol 即判为地面点。窗口 w 必须大于最大地物的水平尺度。
    功能：区分地面点与非地面点
    :param x: 东坐标
    :param y: 北坐标
    :param z: 高程
    :param window: 开运算窗口边长（像元数，本文件 1 像元 = 1 m）
    :param tol: 高差阈值（米）
    :return: (布尔数组，True 为地面点；开运算面)
    """
    low = bin_lowest(x, y, z)
    filled = fill_holes(low, cells=int(window))
    surface = ndi.grey_opening(filled, size=(window, window))
    idx = bin_index(x, y)
    surface_flat = surface.ravel()
    pred = (z - surface_flat[idx]) <= tol
    return pred, surface


def metrics(pred, truth):
    """
    滤波精度指标：漏分（把地面点误删）与误分（把地物点当地面）

    实现思路：由混淆矩阵四项导出，recall 衡量地面点保留率，
             omission = 1 - recall，commission 为被误判为地面的非地面点比例。
    功能：返回 (TP, 漏分率, 误分率, Kappa 简化为总体精度)
    :param pred: 预测为地面
    :param truth: 真实地面
    :return: (保留率, 漏分率, 误分率, 总体精度)
    """
    tp = int(np.sum(pred & truth))
    fn = int(np.sum(~pred & truth))
    fp = int(np.sum(pred & ~truth))
    tn = int(np.sum(~pred & ~truth))
    recall = tp / max(tp + fn, 1)
    commission = fp / max(tp + fp, 1)
    overall = (tp + tn) / max(tp + fn + fp + tn, 1)
    return recall, 1 - recall, commission, overall


def rmse(a, b):
    """
    两组数值的均方根误差（忽略 nan）
    :param a: 数组 A
    :param b: 数组 B
    :return: RMSE
    """
    d = np.asarray(a) - np.asarray(b)
    d = d[~np.isnan(d)]
    return float(np.sqrt(np.mean(d ** 2)))


def draw_figure(x, y, z, is_ground, pred, dem, dsm, chm, path):
    """
    绘制滤波分类与 DEM / DSM / CHM

    实现思路：左上用散点画出被保留的地面点，右上与左下分别是 DEM 与 DSM，
             右下是二者之差 CHM；统一用高程色标，便于对照"同一个山谷"在三张
             图上的差别。
    功能：输出 2×2 四联图并保存 png
    :param x: 东坐标
    :param y: 北坐标
    :param z: 高程
    :param is_ground: 真实地面标记
    :param pred: 滤波判定结果
    :param dem: 数字高程模型
    :param dsm: 数字表面模型
    :param chm: 冠层高度模型
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.6))
    ext = (0, AREA, 0, AREA)

    ax = axes[0, 0]
    ax.scatter(x[~pred], y[~pred], c='#bdbdbd', s=1, label='判为非地面')
    ax.scatter(x[pred], y[pred], c='#2c7fb8', s=1, label='判为地面')
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_title(f'地面滤波结果（窗口 31 m，{pred.sum()} 个地面点）', fontsize=10)
    ax.legend(markerscale=8, fontsize=8, loc='upper right')
    ax.set_aspect('equal')

    vmin, vmax = np.nanmin(dem), np.nanmax(dsm)
    for ax, data, title, cmap in (
            (axes[0, 1], dem, 'DEM（仅地面点，中值成格网）', 'terrain'),
            (axes[1, 0], dsm, 'DSM（全部首回波，最高点）', 'terrain')):
        im = ax.imshow(data, extent=ext, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label='高程 / m')

    ax = axes[1, 1]
    im = ax.imshow(chm, extent=ext, origin='lower', cmap='YlGn', vmin=0,
                   vmax=float(np.nanpercentile(chm, 99)))
    ax.set_title('CHM = DSM - DEM（冠层高度）', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label='冠层高度 / m')

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 70)
    print('7.5 点云与 LiDAR：地面滤波与 DEM / DSM / CHM')
    print('=' * 70)

    x, y, z, is_ground, layer = synth_point_cloud()
    truth = ground_surface(x, y)
    density = len(x) / (AREA * AREA)
    print(f'\n[1] 合成点云 {len(x)} 点（{AREA:.0f}×{AREA:.0f} m），'
          f'密度 {density:.2f} 点/m²')
    print(f'  其中地面点 {is_ground.sum()}、建筑点 {(layer == 1).sum()}、'
          f'植被点 {(layer == 2).sum()}；单点噪声 {SIGMA * 100:.0f} cm（1σ）')
    print(f'  式 (7-21) 的密度判据：Δx ≲ 1/√d = {1 / math.sqrt(density):.2f} m，'
          f'故 {CELL:.0f} m 格网平均每格 {density * CELL * CELL:.2f} 点')
    print(f'  单点高程 RMSE（与真实地面比，仅地面点）: {rmse(z[is_ground], truth[is_ground]) * 100:.1f} cm')

    # ---------- 2. 窗口大小对滤波的影响 ----------
    print('\n[2] 形态学开运算的窗口大小（最大建筑 32×22 m）')
    print(f'  {"窗口":>4}{"地面点":>8}{"漏分率":>9}{"误分率":>9}'
          f'{"总体精度":>10}{"DEM RMSE":>11}')
    best = None
    stats = {}
    for w in (9, 15, 31, 45):
        pred, _ = ground_filter(x, y, z, w, tol=0.5)
        recall, omission, commission, overall = metrics(pred, is_ground)
        dem_w = fill_holes(bin_median(x[pred], y[pred], z[pred]), cells=3)
        err = rmse(dem_w, ground_surface(*np.meshgrid((np.arange(COLS) + 0.5) * CELL,
                                                       (np.arange(ROWS) + 0.5) * CELL)))
        stats[w] = (omission, commission, overall, err)
        print(f'  {w:>4}{int(pred.sum()):>8}{omission:>8.1%}{commission:>9.1%}'
              f'{overall:>10.1%}{err:>10.2f} m')
        if w == 31:
            best = (pred, dem_w, err)
    print('  窗口小于建筑尺度时，屋顶被"保留"为地面（误分率高），DEM 被整体抬高；')
    print('  窗口过大又会在陡坡处削平地形（漏分率上升）——这就是 7.5.2 的取舍。')
    pred, dem, dem_err = best
    recall, omission, commission, overall = metrics(pred, is_ground)
    print(f'  取 w=31：地面点 {int(pred.sum())} 个，漏分 {omission:.1%}，'
          f'误分 {commission:.1%}，DEM RMSE {dem_err:.2f} m')

    # ---------- 3. 三条成格网路径 ----------
    print('\n[3] 点云到格网的三条路径（均只用被判定为地面的点）')
    gg = ground_surface(*np.meshgrid((np.arange(COLS) + 0.5) * CELL,
                                     (np.arange(ROWS) + 0.5) * CELL))
    dem_min = bin_lowest(x[pred], y[pred], z[pred])
    dem_med = bin_median(x[pred], y[pred], z[pred])
    dem_idw = idw_grid(x[pred], y[pred], z[pred], k=8, power=2)
    for name, grid in (('格内最低点', dem_min), ('格内中值', dem_med), ('IDW(k=8)', dem_idw)):
        holes = int(np.isnan(grid).sum())
        print(f'  {name:<10}RMSE {rmse(grid, gg):5.2f} m   空洞 {holes:5d} 格'
              f'（{holes / grid.size:.1%}）   最大偏差 {np.nanmax(np.abs(grid - gg)):.2f} m')
    print('  最低点法受噪声低点影响系统性偏低；中值稳健；IDW 平滑但在稀疏处趋近邻域均值。')

    # ---------- 4. DSM 与 CHM，以及"点云误差 ≠ DEM 误差" ----------
    print('\n[4] DSM 与 CHM')
    dsm = fill_holes(bin_highest(x, y, z), cells=4)
    dem = fill_holes(dem_med, cells=8)   # 仅出图用：把漏分造成的细窄空洞补上
    chm = dsm - dem
    bld = layer == 1
    bld_mask = np.zeros((ROWS, COLS), dtype=bool)
    for cx, cy, bw, bh in BUILDINGS:
        bld_mask[int(cy - bh / 2):int(cy + bh / 2), int(cx - bw / 2):int(cx + bw / 2)] = True
    veg_mask = np.zeros((ROWS, COLS), dtype=bool)
    px, py = np.meshgrid((np.arange(COLS) + 0.5) * CELL, (np.arange(ROWS) + 0.5) * CELL)
    for cx, cy, r in TREES:
        veg_mask |= ((px - cx) ** 2 + (py - cy) ** 2) <= r * r
    print(f'  DSM 最高 {np.nanmax(dsm):.1f} m（建筑点最高 {np.nanmax(z[bld]):.1f} m）；'
          f'DEM 最高 {np.nanmax(dem):.1f} m（真实地面最高 {ground_surface(AREA, AREA):.1f} m）')
    print(f'  CHM 最大值 {np.nanmax(chm):.1f} m；建筑范围内 CHM 均值 '
          f'{np.nanmean(chm[bld_mask]):.1f} m（建筑实际高 8～13 m）；'
          f'植被范围内 {np.nanmean(chm[veg_mask]):.1f} m（树高 6～12 m）')
    dem_dev = dem - gg
    print(f'  DEM 相对真实地面：平均偏差 {np.nanmean(dem_dev):+.2f} m，'
          f'|偏差| 的 95% 分位 {np.nanpercentile(np.abs(dem_dev), 95):.2f} m'
          f'（残留的少量误分屋顶点会让个别格网偏高，需人工核查）')
    print(f'\n  误差分解（回答"点云 10 cm 精度，DEM 为什么不是 10 cm"）：')
    print(f'    单点高程 RMSE（纯随机项）        {rmse(z[is_ground], truth[is_ground]) * 100:6.1f} cm')
    print(f'    合适窗口 w=31 的 DEM RMSE       {stats[31][3] * 100:6.1f} cm')
    print(f'    窗口过小 w=9 的 DEM RMSE        {stats[9][3] * 100:6.1f} cm'
          f'（屋顶被当地面，残差全是系统性偏差）')
    print('    加密点云只能压低随机部分，压不掉"滤波判错"这一项，这正是 7.5.4 的结论。')
    print('    另注意：w=31 的 DEM 误差反而略小于单点误差，因为每格 1.67 点取中值时')
    print('    随机噪声被平均掉；但这种"变好"只作用于随机项，对系统性偏差无效。')

    # ---------- 5. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pointcloud_lidar.png')
    draw_figure(x, y, z, is_ground, pred, dem, dsm, chm, fig_path)
    print(f'\n[5] 图已保存: {fig_path}')
    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
