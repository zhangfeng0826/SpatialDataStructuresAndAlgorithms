"""
云原生栅格（COG）的"按需取块"演示
对应教材 4.11 节：从"文件"到"字节区间"，三项布局约定与一次读取的字节数

说明：
1. 教材 4.11 的结论是"决定能不能取小块的不是压缩算法，而是文件的物理布局"。
   本文件把同一幅栅格写成三种布局，在同一台机器上对照：
   (a) 条带式 GeoTIFF（stripped，最小可读单位是若干整行）；
   (b) 内部瓦片化 GeoTIFF（tiled 256×256，但目录在文件末尾、无概览层）；
   (c) COG（瓦片 + 概览层 + 目录前置）。
2. "传输量"不在本机可测（没有 HTTP 范围请求），因此分两条线给出：
   (a) 按块布局解析计算"取一个 34×34 窗口最少要读多少原始字节"；
   (b) 实测本地读取耗时，作为"解码边界 = 瓦片边界"的间接证据。
   两者都只是量级对照，教材表 4-4 的绝对数字是 5×10^4 幅面的推算值。
3. 另打印三项布局的实际参数（tiled、blockxsize/blockysize、概览层、
   首个 IFD 的文件偏移），并读 TIFF 头判断目录是否前置。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import math
import os
import shutil
import struct
import tempfile
import time

import numpy as np
import rasterio
import rasterio.shutil as rio_shutil
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

N = 4096          # 合成栅格边长（像元）
CELL = 30.0       # 像元大小（米），按 30 m DEM 设定
TILE = 256        # 内部瓦片边长
WIN = 34          # 待取窗口边长：30 m 分辨率下 1 km² 约 34×34
BYTES_PER_CELL = 2  # int16


def make_dem(rows=N, cols=N, seed=2024):
    """
    合成一幅平滑的 DEM 型栅格

    实现思路：以几个低频正弦面叠加出缓变地形，再叠加小振幅随机噪声，
             使压缩后仍有空间相关性（与真实 DEM 的压缩特性接近）。
    功能：生成 int16 的高程矩阵
    :param rows: 行数
    :param cols: 列数
    :param seed: 随机种子
    :return: (rows, cols) 的 int16 数组
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:cols]
    z = (600
         + 180 * np.sin(x / 700.0) * np.cos(y / 900.0)
         + 90 * np.sin((x + y) / 300.0)
         + 40 * np.cos((x - 2 * y) / 520.0)
         + rng.normal(0, 3.0, size=(rows, cols)))
    return z.astype(np.int16)


def write_variants(dem, workdir):
    """
    把同一幅栅格写成条带式、瓦片式与 COG 三种布局

    实现思路：三者共用相同的 transform、dtype 与 DEFLATE 压缩，只改变
             tiled / blockxsize / 概览层 / 写入驱动，从而把"布局"这一变量隔离出来。
    功能：在 workdir 下生成 strip.tif、tiled.tif、cog.tif
    :param dem: 高程矩阵
    :param workdir: 临时目录
    :return: 字典 {布局名: 文件路径}
    """
    rows, cols = dem.shape
    transform = from_origin(500000, 4000000, CELL, CELL)
    base = dict(width=cols, height=rows, count=1, dtype='int16',
                crs='EPSG:3857', transform=transform, compress='deflate')
    paths = {k: os.path.join(workdir, f'{k}.tif') for k in ('strip', 'tiled', 'cog')}

    # (a) 条带式：不设 tiled，GDAL 按 8 KB 左右一条带自动切分
    with rasterio.open(paths['strip'], 'w', driver='GTiff', tiled=False, **base) as dst:
        dst.write(dem, 1)

    # (b) 瓦片式：只有瓦片，不建概览层，目录仍写在文件末尾
    with rasterio.open(paths['tiled'], 'w', driver='GTiff', tiled=True,
                       blockxsize=TILE, blockysize=TILE, **base) as dst:
        dst.write(dem, 1)

    # (c) COG：瓦片 + 内嵌概览层 + 目录前置，由 COG 驱动一次写出
    try:
        rio_shutil.copy(paths['tiled'], paths['cog'], driver='COG',
                        compress='deflate', blocksize=TILE,
                        overview_resampling='average')
    except Exception as err:  # 驱动不可用时退化为"瓦片 + 概览层"
        print(f'  [提示] 本机 GDAL 无 COG 驱动（{err}），改用瓦片 + 概览层代替')
        shutil.copy(paths['tiled'], paths['cog'])
        with rasterio.open(paths['cog'], 'r+') as dst:
            dst.build_overviews([2, 4, 8], Resampling.average)
            dst.update_tags(ns='rio_overview', resampling='average')
    return paths


def pad(text, width, align='<'):
    """
    按显示宽度补齐字符串（中文占两个字符宽）

    实现思路：逐字符累计显示宽度，中文字符（East Asian Wide）计 2，其余计 1，
             再按差额补空格；否则含中文的表头在等宽终端里会错位。
    功能：返回补齐后的字符串
    :param text: 原始文本
    :param width: 目标显示宽度
    :param align: '<' 左对齐，'>' 右对齐
    :return: 补齐后的字符串
    """
    shown = sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)
    space = ' ' * max(0, width - shown)
    return text + space if align == '<' else space + text


def first_ifd_offset(path):
    """
    读取 TIFF 头中"首个 IFD 的字节偏移"，用于判断目录是否前置

    实现思路：TIFF 头为 8 字节：字节序（II/MM）、魔数 42、首个 IFD 偏移。
             COG 的目录前置，该偏移应远小于文件长度；条带式 GeoTIFF 的
             目录通常紧随数据之后，偏移接近文件末尾。
    功能：返回首个 IFD 的文件偏移
    :param path: TIFF 文件路径
    :return: 偏移（字节）
    """
    with open(path, 'rb') as f:
        head = f.read(8)
    endian = '<' if head[:2] == b'II' else '>'
    return struct.unpack(endian + 'I', head[4:8])[0]


def window_bytes_striped(src, win):
    """
    按条带布局解析计算读取一个窗口所需的最小原始字节数

    实现思路：条带式的解码边界是整条带，故窗口覆盖到的每条带都要整条解压；
             条带量 = 窗口行数跨越的条带数，字节 = 条带数 × 每带字节数。
    功能：估算条带式布局的最小可读字节
    :param src: 已打开的 rasterio 数据集
    :param win: rasterio.windows.Window
    :return: 字节数
    """
    band = src.block_shapes[0]          # (blockysize, blockxsize)
    rows_per_strip = band[0]
    strips = math.ceil((win.row_off + win.height) / rows_per_strip) - \
        math.floor(win.row_off / rows_per_strip)
    return strips * src.width * BYTES_PER_CELL


def window_bytes_tiled(src, win):
    """
    按瓦片布局解析计算读取一个窗口所需的最小原始字节数

    实现思路：瓦片式的解码边界是一个 256×256 瓦片，故只统计窗口覆盖到的
             瓦片个数，乘上单片字节数。
    功能：估算瓦片式布局的最小可读字节
    :param src: 已打开的 rasterio 数据集
    :param win: rasterio.windows.Window
    :return: 字节数
    """
    bh, bw = src.block_shapes[0]
    nx = math.ceil((win.col_off + win.width) / bw) - math.floor(win.col_off / bw)
    ny = math.ceil((win.row_off + win.height) / bh) - math.floor(win.row_off / bh)
    return nx * ny * bw * bh * BYTES_PER_CELL


def bench_window(path, windows, repeat=1):
    """
    实测若干窗口读取的耗时

    实现思路：先做一次预热读（填充页缓存），再对每个窗口调用 read(window=...)，
             记时取中位数，减少偶然抖动的影响。
    功能：给出单次窗口读取的耗时样本（毫秒）
    :param path: 栅格文件路径
    :param windows: Window 列表
    :param repeat: 每个窗口重复次数
    :return: 耗时列表（毫秒）
    """
    times = []
    with rasterio.open(path) as src:
        src.read(1, window=windows[0])  # 预热
        for w in windows:
            for _ in range(repeat):
                t0 = time.perf_counter()
                src.read(1, window=w)
                times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_overview(path, out_size=512, repeat=3):
    """
    实测"缩放到 1/8 显示"的读取耗时

    实现思路：以 out_shape 直接请求低分辨率结果，GDAL 会优先从概览层解码，
             只读 1/8 尺度的数据；无概览层时则必须读全分辨率再重采样。
    功能：给出一次缩略读取的耗时（毫秒）
    :param path: 栅格文件路径
    :param out_size: 输出边长
    :param repeat: 重复次数
    :return: 中位耗时（毫秒）
    """
    times = []
    with rasterio.open(path) as src:
        src.read(1, out_shape=(out_size, out_size), resampling=Resampling.average)
        for _ in range(repeat):
            t0 = time.perf_counter()
            src.read(1, out_shape=(out_size, out_size), resampling=Resampling.average)
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def draw_figure(analytic, measured, path):
    """
    绘制"取 1 km² 的传输量"与"本地实测耗时"两联图

    实现思路：左图用对数坐标对比全国幅面下三种分发方式的传输字节，
             右图用分组柱对比本地三种布局的窗口读与缩略读耗时。
    功能：输出对照图并保存为 png
    :param analytic: 字典 {分发方式: 字节数}
    :param measured: 字典 {(布局, 读法): 毫秒}
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    names = list(analytic.keys())
    vals = [analytic[k] for k in names]
    bars = axes[0].bar(names, vals, color=['#9e9e9e', '#ef8a62', '#2c7fb8'])
    axes[0].set_yscale('log')
    axes[0].set_ylim(top=max(vals) * 12)  # 留出柱顶标注的空间
    axes[0].set_ylabel('传输量（字节，对数坐标）')
    axes[0].set_title(f'全国 5 万×5 万幅面取 1 平方公里（{WIN}×{WIN}）的传输量')
    for b, v in zip(bars, vals):
        mb = v / 1048576
        txt = f'{mb:.2f} MB' if mb < 1024 else f'{mb / 1024:.2f} GB'
        axes[0].text(b.get_x() + b.get_width() / 2, v * 2.0,
                     txt, ha='center', fontsize=9)
    axes[0].tick_params(axis='x', labelsize=9)

    labels, colors = [], ['#ef8a62', '#2c7fb8', '#41ab5d']
    x = np.arange(3)
    width = 0.36
    for k, (layout, color) in enumerate(zip(('strip', 'tiled', 'cog'), colors)):
        w = measured[(layout, 'window')]
        o = measured[(layout, 'overview')]
        axes[1].bar(k - width / 2, w, width, color=color, label=None,
                    alpha=0.95)
        axes[1].bar(k + width / 2, o, width, color=color, alpha=0.45)
        axes[1].text(k - width / 2, w, f'{w:.1f}', ha='center', va='bottom', fontsize=8)
        axes[1].text(k + width / 2, o, f'{o:.1f}', ha='center', va='bottom', fontsize=8)
        labels.append(f'{layout}\n({measured[(layout, "blocks")]} 块)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel('单次读取耗时（ms，中位数）')
    axes[1].set_title(f'本地实测：深色=窗口读，浅色=缩放到 1/8', fontsize=10)
    axes[1].grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    t_start = time.perf_counter()
    print('=' * 68)
    print('4.11 云原生栅格（COG）：把二维坐标映射为字节偏移')
    print('=' * 68)

    dem = make_dem()
    workdir = tempfile.mkdtemp(prefix='cog_demo_')
    try:
        paths = write_variants(dem, workdir)

        # ---------- 1. 三种布局的实际参数 ----------
        print(f'\n[1] 三种布局的实际参数（像元 {N}×{N}，{CELL:.0f} m，int16）')
        print('  ' + pad('布局', 10) + pad('解码单位', 18) + pad('块数', 10, '>')
              + pad('  概览层', 18) + pad('首 IFD 偏移', 14, '>') + pad('文件大小', 12, '>'))
        info = {}
        for key, label in (('strip', '条带式'), ('tiled', '瓦片式'), ('cog', 'COG')):
            with rasterio.open(paths[key]) as src:
                bh, bw = src.block_shapes[0]
                nblocks = len(list(src.block_windows(1)))
                ovr = src.overviews(1)
                ifd = first_ifd_offset(paths[key])
                size = os.path.getsize(paths[key]) / 1048576
                info[key] = dict(block=(bh, bw), nblocks=nblocks, ovr=ovr,
                                 ifd=ifd, size=size)
            block_txt = f'整行（{bh} 行/带）' if bw == N else f'{bw}×{bh}'
            ovr_txt = str(ovr) if ovr else '无'
            print('  ' + pad(label, 10) + pad(block_txt, 18) + pad(str(nblocks), 10, '>')
                  + pad('  ' + ovr_txt, 18) + pad(str(ifd), 14, '>')
                  + pad(f'{size:.1f} MB', 12, '>'))
        print(f'  COG 目录前置判据：首 IFD 偏移 {info["cog"]["ifd"]} 字节 '
              f'{"< " if info["cog"]["ifd"] < 65536 else "> "}64 KB，'
              f'{"目录已前置" if info["cog"]["ifd"] < 65536 else "目录仍在数据之后"}')

        # ---------- 2. 取 1 km² 窗口的最小可读量 ----------
        print(f'\n[2] 取 {WIN}×{WIN}（约 1 km²）窗口的最小可读原始字节')
        rng = np.random.default_rng(11)
        windows = [Window(int(rng.integers(0, N - WIN)), int(rng.integers(0, N - WIN)),
                          WIN, WIN) for _ in range(40)]
        bytes_by_layout = {}
        for key, label in (('strip', '条带式'), ('cog', 'COG')):
            with rasterio.open(paths[key]) as src:
                if key == 'strip':
                    bs = [window_bytes_striped(src, w) for w in windows]
                else:
                    bs = [window_bytes_tiled(src, w) for w in windows]
            bytes_by_layout[key] = bs
            print(f'  {label:<6}平均 {np.mean(bs) / 1024:8.1f} KB   '
                  f'最少 {min(bs) / 1024:7.1f} KB   最多 {max(bs) / 1024:7.1f} KB')
        print(f'  本机幅面只有 {N} 宽，条带一条带仅 {N * BYTES_PER_CELL / 1024:.0f} KB，'
              f'瓦片却要 {TILE * TILE * BYTES_PER_CELL / 1024:.0f} KB，')
        print('  故此处瓦片并不省——瓦片化的收益取决于幅面宽度与瓦片边长之比，')
        print('  教材表 4-4 的 0.5 MB 对应的是 5×10⁴ 宽的真实幅面（见下）。')

        # ---------- 3. 全国幅面的解析对比 ----------
        big_n = 50000
        full = big_n * big_n * BYTES_PER_CELL
        strip_min = WIN * big_n * BYTES_PER_CELL          # 34 行即 34 条带
        tile_min = TILE * TILE * BYTES_PER_CELL           # 一个瓦片
        print(f'\n[3] 按教材 5×10⁴×5×10⁴、每像元 {BYTES_PER_CELL} 字节推算')
        print(f'  整幅下载        {full / 1073741824:8.2f} GB')
        print(f'  条带式最小读量  {strip_min / 1048576:8.2f} MB  （{WIN} 行，行行整解压）')
        print(f'  一个 COG 瓦片   {tile_min / 1048576:8.2f} MB  '
              f'（{TILE}×{TILE}×{BYTES_PER_CELL} 字节）')
        print(f'  两者之比        {strip_min / tile_min:8.1f} 倍；'
              f'与整幅之比 {(full / tile_min):,.0f} 倍')
        print(f'  注：窗口本身的像元数据只有 {WIN * WIN * BYTES_PER_CELL / 1024:.1f} KB，'
              f'多余的部分全是"取不到那么小的块"造成的浪费。')

        # ---------- 4. 实测耗时 ----------
        print(f'\n[4] 本地实测（40 个随机 {WIN}×{WIN} 窗口 + 缩放到 1/8）')
        measured = {}
        for key, label in (('strip', '条带式'), ('tiled', '瓦片式'), ('cog', 'COG')):
            w_t = bench_window(paths[key], windows)
            o_t = bench_overview(paths[key])
            measured[(key, 'window')] = float(np.median(w_t))
            measured[(key, 'overview')] = o_t
            measured[(key, 'blocks')] = info[key]['nblocks']
            print(f'  {label:<6}窗口读中位数 {np.median(w_t):6.2f} ms   '
                  f'缩略读中位数 {o_t:6.2f} ms   概览层 {info[key]["ovr"] or "无"}')
        print('  缩略读的差距来自概览层：COG 只解压 1/8 尺度的一张概览，')
        print('  无概览的瓦片式仍要读全分辨率再重采样。')

        # ---------- 5. 出图 ----------
        analytic = {'整幅下载': full, '条带式最小读量': strip_min, '一个 COG 瓦片': tile_min}
        fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cog_read.png')
        draw_figure(analytic, measured, fig_path)
        print(f'\n[5] 图已保存: {fig_path}')
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    print(f'\n全部完成，总耗时 {time.perf_counter() - t_start:.2f} s')
