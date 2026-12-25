"""
Mapbox 矢量瓦片（MVT）的几何编码与手写 protobuf 打包
对应教材 6.7 节：量化 + 增量 + 之字形，以及"瓦片网格即索引"

说明：
1. MVT 把瓦片内坐标量化到 0～extent-1（默认 4096）的整数，几何按"命令流"存储：
   MoveTo(1) 开新环、LineTo(2) 连线、ClosePath(7) 闭合，命令字为
   (count << 3) | command_id；参数是相对上一点的增量，并用之字形（zigzag）
   把有符号整数映射为非负整数，使小增量只占 1 字节。
2. 整块瓦片是 protobuf 消息：Tile.layers(3) → Layer{name(1), features(2),
   keys(3), values(4), extent(5), version(15)} → Feature{id(1), tags(2),
   type(3), geometry(4)}。本文件不依赖 mapbox_vector_tile，直接按 wire format
   写字节、再写一个最小解析器读回来，验证几何与属性无损。
3. 自验证：解码后的量化坐标应与编码前完全一致（量化本身已把误差吸收到
   不超过 0.5 个量化单位）；反量化后的位置与原始位置相差不超过半个格。
   同时给出"之字形 + 增量 + varint"相对"绝对坐标 fixed32"的字节节省。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import math
import os

import numpy as np

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

EXTENT = 4096                 # 瓦片内坐标范围 0～4095
Z = 14                        # 缩放级，用于估算量化误差的实际地面距离
EARTH_CIRCUM = 40075016.686   # 赤道周长（米），Web 墨卡托

MOVE_TO, LINE_TO, CLOSE_PATH = 1, 2, 7
GEOM_POINT, GEOM_LINE, GEOM_POLYGON = 1, 2, 3


# ---------------- protobuf 底层：varint 与字段写入 ----------------
def enc_varint(value):
    """
    无符号整数按 base-128 变长编码

    实现思路：每次取低 7 位，若还有高位则置最高位为 1 继续；
             小整数只占 1 字节，这是 MVT 体积小的第二个原因。
    功能：把非负整数编成 varint 字节串
    :param value: 非负整数
    :return: bytes
    """
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def field_varint(field_no, value):
    """
    写入 varint 字段（wire type 0）
    :param field_no: 字段号
    :param value: 非负整数
    :return: bytes
    """
    return enc_varint((field_no << 3) | 0) + enc_varint(value)


def field_bytes(field_no, payload):
    """
    写入长度前缀字段（wire type 2），用于字符串、嵌套消息与 packed 数组
    :param field_no: 字段号
    :param payload: 字节串
    :return: bytes
    """
    return enc_varint((field_no << 3) | 2) + enc_varint(len(payload)) + payload


def zigzag(n):
    """
    之字形编码：0,-1,1,-2,2,… ↦ 0,1,2,3,4,…
    :param n: 有符号整数
    :return: 非负整数
    """
    return (n << 1) ^ (n >> 31)


def unzigzag(z):
    """
    之字形解码
    :param z: 非负整数
    :return: 有符号整数
    """
    return (z >> 1) ^ -(z & 1)


def read_varint(buf, pos):
    """
    从字节串中读一个 varint
    :param buf: 字节串
    :param pos: 起始位置
    :return: (数值, 新位置)
    """
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def parse_message(buf):
    """
    最小 protobuf 解析器：把消息拆成 (字段号, wire type, 值) 序列

    实现思路：循环读 tag，按 wire type 取对应的值表示：0 为整数，
             2 为长度前缀字节串；其余类型本文件用不到，直接报错。
    功能：解析任意 protobuf 消息
    :param buf: 字节串
    :return: [(field_no, wire_type, value), ...]
    """
    fields, pos = [], 0
    while pos < len(buf):
        tag, pos = read_varint(buf, pos)
        field_no, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = read_varint(buf, pos)
        elif wire == 2:
            length, pos = read_varint(buf, pos)
            value, pos = buf[pos:pos + length], pos + length
        else:
            raise ValueError(f'未处理的 wire type {wire}')
        fields.append((field_no, wire, value))
    return fields


# ---------------- 量化与命令流 ----------------
def tile_width_meters(z=Z):
    """
    某缩放级下一个瓦片的地面宽度（赤道处，Web 墨卡托）
    :param z: 缩放级
    :return: 米
    """
    return EARTH_CIRCUM / (2 ** z)


def quantize(points, bbox):
    """
    把瓦片内坐标量化到 0～EXTENT-1 的整数

    实现思路：按 bbox 做线性映射并四舍五入，误差不超过 0.5 个量化单位；
             量化步长 = 瓦片地面宽度 / EXTENT，z=14 时约 0.6 m。
    功能：坐标量化
    :param points: [(x, y), ...]，与 bbox 同一坐标系
    :param bbox: (minx, miny, maxx, maxy)
    :return: [(qx, qy), ...]
    """
    minx, miny, maxx, maxy = bbox
    sx = (EXTENT - 1) / (maxx - minx)
    sy = (EXTENT - 1) / (maxy - miny)
    return [(int(round((x - minx) * sx)), int(round((y - miny) * sy)))
            for x, y in points]


def dequantize(qpoints, bbox):
    """
    量化坐标还原为原坐标系
    :param qpoints: [(qx, qy), ...]
    :param bbox: 量化时使用的 bbox
    :return: [(x, y), ...]
    """
    minx, miny, maxx, maxy = bbox
    sx = (maxx - minx) / (EXTENT - 1)
    sy = (maxy - miny) / (EXTENT - 1)
    return [(minx + qx * sx, miny + qy * sy) for qx, qy in qpoints]


def encode_geometry(rings, geom_type):
    """
    把一组环编码为 MVT 命令流

    实现思路：每个环先写 MoveTo(1) 与首点增量，再写 LineTo(n-1) 与其余增量，
             面要素末尾补 ClosePath(7)；所有参数是相对上一点的增量且经 zigzag。
    功能：生成 packed uint32 列表
    :param rings: [[(qx, qy), ...], ...]
    :param geom_type: GEOM_POINT / GEOM_LINE / GEOM_POLYGON
    :return: 整数列表
    """
    out = []
    cx = cy = 0  # 上一点
    if geom_type == GEOM_POINT:
        # 点图层：一条 MoveTo 命令带 count 个点，参数是点间增量
        flat = [p for ring in rings for p in ring]
        out.append((len(flat) << 3) | MOVE_TO)
        for x, y in flat:
            out.append(zigzag(x - cx))
            out.append(zigzag(y - cy))
            cx, cy = x, y
        return out
    for ring in rings:
        if not ring:
            continue
        out.append((1 << 3) | MOVE_TO)
        x, y = ring[0]
        out.append(zigzag(x - cx))
        out.append(zigzag(y - cy))
        cx, cy = x, y
        if len(ring) > 1:
            out.append(((len(ring) - 1) << 3) | LINE_TO)
            for x, y in ring[1:]:
                out.append(zigzag(x - cx))
                out.append(zigzag(y - cy))
                cx, cy = x, y
        if geom_type == GEOM_POLYGON:
            out.append((1 << 3) | CLOSE_PATH)  # ClosePath 无参数
    return out


def decode_geometry(codes):
    """
    把命令流还原为环列表

    实现思路：按命令字拆分 count 与 command，逐个累加增量得到绝对量化坐标；
             MoveTo 开新环，LineTo 续环，ClosePath 结环。
    功能：命令流解码
    :param codes: packed uint32 列表
    :return: [[(qx, qy), ...], ...]
    """
    rings, cur = [], []
    x = y = 0
    i = 0
    while i < len(codes):
        cmd_int = codes[i]
        i += 1
        cmd, count = cmd_int & 0x7, cmd_int >> 3
        if cmd == MOVE_TO:
            if cur:
                rings.append(cur)
                cur = []
            for _ in range(count):
                x += unzigzag(codes[i])
                y += unzigzag(codes[i + 1])
                i += 2
                cur.append((x, y))
        elif cmd == LINE_TO:
            for _ in range(count):
                x += unzigzag(codes[i])
                y += unzigzag(codes[i + 1])
                i += 2
                cur.append((x, y))
        elif cmd == CLOSE_PATH:
            if cur:
                rings.append(cur)
                cur = []
        else:
            raise ValueError(f'未知命令 {cmd}')
    if cur:
        rings.append(cur)
    return rings


# ---------------- 图层与瓦片打包 ----------------
class Feature:
    """
    要素：几何 + 属性

    实现思路：几何先量化再编码为命令流；属性保存为键值对，打包时统一进
             Layer 的 keys/values 池，要素里只留索引，从而同一属性值只存一次。
    """

    def __init__(self, oid, geom_type, rings, attrs=None):
        self.oid = oid
        self.geom_type = geom_type
        self.rings = rings
        self.attrs = attrs or {}

    def geometry_codes(self):
        """
        返回该要素的命令流
        :return: 整数列表
        """
        return encode_geometry(self.rings, self.geom_type)


def encode_layer(name, features, extent=EXTENT, version=2):
    """
    打包一个图层

    实现思路：先建 keys/values 去重池，再逐个要素写 id、tags、type、geometry，
             最后按 Layer 的字段号拼装。tags 是 packed 的键值索引对。
    功能：生成 Layer 的 protobuf 字节
    :param name: 图层名
    :param features: Feature 列表
    :param extent: 量化范围
    :param version: MVT 版本（2 为现行）
    :return: bytes
    """
    keys, values = [], []
    key_idx, val_idx = {}, {}
    body = bytearray()
    for idx, f in enumerate(features):
        tags = []
        for k, v in f.attrs.items():
            if k not in key_idx:
                key_idx[k] = len(keys)
                keys.append(k)
            if v not in val_idx:
                val_idx[v] = len(values)
                values.append(v)
            tags.append(key_idx[k])
            tags.append(val_idx[v])
        feat = bytearray()
        feat += field_varint(1, f.oid)
        if tags:
            feat += field_bytes(2, b''.join(enc_varint(t) for t in tags))
        feat += field_varint(3, f.geom_type)
        feat += field_bytes(4, b''.join(enc_varint(c) for c in f.geometry_codes()))
        body += field_bytes(2, bytes(feat))

    body += field_bytes(1, name.encode('utf-8'))
    for k in keys:
        body += field_bytes(3, k.encode('utf-8'))
    for v in values:
        # Value 消息只有 string_value = 1，这里统一按字符串存
        body += field_bytes(4, field_bytes(1, str(v).encode('utf-8')))
    body += field_varint(5, extent)
    body += field_varint(15, version)
    return bytes(body)


def encode_tile(layers):
    """
    把若干图层打包成一块瓦片（Tile.layers = 3）
    :param layers: [(图层名, Feature 列表), ...]
    :return: bytes
    """
    body = bytearray()
    for name, feats in layers:
        body += field_bytes(3, encode_layer(name, feats))
    return bytes(body)


def decode_tile(buf):
    """
    解码整块瓦片

    实现思路：按 Tile → Layer → Feature 三层递归解析，把 tags 还原成属性字典，
             几何还原为量化坐标环，便于与编码前的数据逐项比对。
    功能：瓦片解码
    :param buf: 瓦片字节
    :return: [{name, extent, version, features: [{id, type, rings, attrs}]}]
    """
    layers = []
    for field_no, _, payload in parse_message(buf):
        if field_no != 3:
            continue
        name, extent, version, keys, values = '', EXTENT, 2, [], []
        feats = []
        for fno, _, val in parse_message(payload):
            if fno == 1:
                name = val.decode('utf-8')
            elif fno == 2:
                fid, ftype, tags, codes = 0, GEOM_LINE, [], []
                for f2, _, v2 in parse_message(val):
                    if f2 == 1:
                        fid = v2
                    elif f2 == 2:
                        pos = 0
                        while pos < len(v2):
                            t, pos = read_varint(v2, pos)
                            tags.append(t)
                    elif f2 == 3:
                        ftype = v2
                    elif f2 == 4:
                        pos = 0
                        while pos < len(v2):
                            c, pos = read_varint(v2, pos)
                            codes.append(c)
                feats.append((fid, ftype, tags, codes))
            elif fno == 3:
                keys.append(val.decode('utf-8'))
            elif fno == 4:
                inner = parse_message(val)
                values.append(inner[0][2].decode('utf-8') if inner else '')
            elif fno == 5:
                extent = val
            elif fno == 15:
                version = val
        out_feats = []
        for fid, ftype, tags, codes in feats:
            attrs = {keys[tags[i]]: values[tags[i + 1]] for i in range(0, len(tags), 2)}
            out_feats.append(dict(id=fid, type=ftype, attrs=attrs,
                                  rings=decode_geometry(codes), codes=codes))
        layers.append(dict(name=name, extent=extent, version=version, features=out_feats))
    return layers


def naive_bytes(rings):
    """
    "朴素"编码的字节数：绝对量化坐标按固定 4 字节整数逐个写，无命令词

    实现思路：只作为对照基线——MVT 省下的字节正来自增量、zigzag 与 varint。
    功能：统计固定宽度编码的体积
    :param rings: 环列表
    :return: 字节数
    """
    n = sum(len(r) for r in rings)
    return n * 2 * 4


def build_data(bbox):
    """
    合成一块瓦片内的三类要素（道路、建筑、POI）

    实现思路：道路为带轻微弯曲的折线（顶点多、增量小，最能体现增量编码优势），
             建筑为闭合矩形环，POI 为点；坐标落在瓦片 bbox 内。
    功能：构造演示数据并量化
    :param bbox: 瓦片范围（米）
    :return: (按类型分组的 Feature 列表字典, 量化前的几何)
    """
    minx, miny, maxx, maxy = bbox
    w, h = maxx - minx, maxy - miny
    # 道路：一条自西向东的折线，带正弦起伏，模拟真实路网的密集顶点
    road = []
    for k in range(120):
        t = k / 119
        x = minx + t * w * 0.96 + w * 0.02
        y = miny + h * (0.45 + 0.18 * math.sin(t * 7.5))
        road.append((x, y))
    # 建筑：两个矩形环
    def rect(cx, cy, rw, rh):
        return [(cx - rw / 2, cy - rh / 2), (cx + rw / 2, cy - rh / 2),
                (cx + rw / 2, cy + rh / 2), (cx - rw / 2, cy + rh / 2),
                (cx - rw / 2, cy - rh / 2)]

    buildings = [rect(minx + w * 0.30, miny + h * 0.70, w * 0.10, h * 0.12),
                 rect(minx + w * 0.70, miny + h * 0.25, w * 0.08, h * 0.10)]
    # POI：5 个点
    pois = [(minx + w * f, miny + h * g)
            for f, g in ((0.15, 0.30), (0.42, 0.58), (0.63, 0.80),
                         (0.80, 0.42), (0.25, 0.88))]

    feats = {
        'road': [Feature(1, GEOM_LINE, [quantize(road, bbox)], {'kind': 'primary', 'name': 'S1'})],
        'building': [Feature(2 + i, GEOM_POLYGON, [quantize(r, bbox)], {'kind': 'building'})
                     for i, r in enumerate(buildings)],
        'poi': [Feature(10 + i, GEOM_POINT, [[quantize([p], bbox)[0]]],
                        {'kind': 'poi', 'name': f'P{i + 1}'})
                for i, p in enumerate(pois)],
    }
    raw = {'road': road, 'building': buildings, 'poi': pois}
    return feats, raw


def draw_figure(bbox, raw, decoded, sizes, path):
    """
    绘制量化误差与字节数对比

    实现思路：左图把"原坐标—反量化坐标"叠在一起并放大建筑的一角，同时标注
             量化步长；右图用分组柱对比 MVT 增量编码与固定宽度绝对坐标的字节数。
    功能：输出两联图并保存 png
    :param bbox: 瓦片范围
    :param raw: 原始几何
    :param decoded: 解码后反量化的几何
    :param sizes: {类别: (mvt 字节, 朴素字节)}
    :param path: 图片保存路径
    :return: 无
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot([p[0] for p in raw['road']], [p[1] for p in raw['road']],
            color='#2c7fb8', lw=1.4, label='道路（原坐标）')
    ax.plot([p[0] for p in decoded['road']], [p[1] for p in decoded['road']],
            color='#ef8a62', lw=0.8, ls='--', label='反量化后')
    for pts, pts_q in zip(raw['building'], decoded['building']):
        ax.fill([p[0] for p in pts], [p[1] for p in pts], fc='#41ab5d', alpha=0.25, ec='#238b45')
        ax.plot([p[0] for p in pts_q], [p[1] for p in pts_q], color='#d7301f', lw=1.0)
    for p, p_q in zip(raw['poi'], decoded['poi']):
        ax.plot(p[0], p[1], 'o', color='#2c7fb8', ms=5)
        ax.plot(p_q[0], p_q[1], 'x', color='#d7301f', ms=7)
    step = tile_width_meters() / EXTENT
    ax.set_title(f'量化到 extent={EXTENT}：步长约 {step:.2f} m（z={Z}）', fontsize=10)
    ax.set_xlabel('x（米）')
    ax.set_ylabel('y（米）')
    ax.legend(fontsize=8, loc='lower right')

    ax = axes[1]
    names = list(sizes.keys())
    mvt = [sizes[k][0] for k in names]
    naive = [sizes[k][1] for k in names]
    x = np.arange(len(names))
    ax.bar(x - 0.2, naive, 0.4, color='#bdbdbd', label='绝对坐标 fixed32')
    ax.bar(x + 0.2, mvt, 0.4, color='#2c7fb8', label='MVT 增量+zigzag+varint')
    for i, (m, n) in enumerate(zip(mvt, naive)):
        ax.text(i - 0.2, n, f'{n}', ha='center', va='bottom', fontsize=8)
        ax.text(i + 0.2, m, f'{m}', ha='center', va='bottom', fontsize=8)
        ax.text(i, max(m, n) * 1.03, f'省 {1 - m / n:.0%}', ha='center', fontsize=8)
    ax.set_ylim(top=max(naive) * 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('几何字节数')
    ax.set_title('几何编码的字节数对比', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    print('=' * 70)
    print('6.7 矢量瓦片（MVT）：量化 + 增量 + 之字形 + protobuf')
    print('=' * 70)

    # ---------- 1. 瓦片与量化步长 ----------
    tile_w = tile_width_meters()
    bbox = (0.0, 0.0, tile_w, tile_w)
    step = tile_w / EXTENT
    print(f'\n[1] z={Z} 的瓦片（赤道处 {tile_w:.0f} m 见方）')
    print(f'  extent={EXTENT} → 量化步长 {step:.3f} m，即教材 6.7.3 所说的"约 0.6 m 精度上限"')
    print(f'  同一块瓦片内再放大也不会变细（只是把 {step:.2f} m 的格画得更大）；'
          f'要更细必须换 z={Z + 1} 的另一套瓦片，步长 {tile_width_meters(Z + 1) / EXTENT:.2f} m')

    # ---------- 2. 编码 ----------
    feats, raw = build_data(bbox)
    layers = [('road', feats['road']), ('building', feats['building']), ('poi', feats['poi'])]
    tile = encode_tile(layers)
    print(f'\n[2] 打包结果：{len(tile)} 字节（3 个图层，'
          f'{sum(len(v) for v in feats.values())} 个要素）')
    for name, fs in layers:
        one = encode_tile([(name, fs)])
        rings = [r for f in fs for r in f.rings]
        print(f'  图层 {name:<9}要素 {len(fs)}  瓦片 {len(one):5d} 字节  '
              f'几何 {sum(len(f.geometry_codes()) for f in fs):4d} 个整数  '
              f'朴素 {naive_bytes(rings):5d} 字节')

    # ---------- 3. 解码并与原数据比对 ----------
    print('\n[3] 自写解码器回读并与编码前的量化坐标逐项比对')
    decoded_layers = decode_tile(tile)
    print(f'  解出 {len(decoded_layers)} 个图层：'
          f'{[(d["name"], len(d["features"]), d["extent"], d["version"]) for d in decoded_layers]}')
    ok_geom = ok_attr = True
    max_dev = 0.0
    for d in decoded_layers:
        src = dict(layers)[d['name']]
        for f_src, f_dec in zip(src, d['features']):
            if [tuple(r) for r in f_src.rings] != [tuple(r) for r in f_dec['rings']]:
                ok_geom = False
            if f_src.attrs != f_dec['attrs']:
                ok_attr = False
    print(f'  几何（命令流 → 绝对量化坐标）完全一致: {ok_geom}')
    print(f'  属性（keys/values 池索引）完全一致: {ok_attr}')

    # 反量化后与原始地理坐标的偏差（应不超过半个量化步长）
    dec = {d['name']: d for d in decoded_layers}
    dec_raw = {
        'road': dequantize(dec['road']['features'][0]['rings'][0], bbox),
        'building': [dequantize(f['rings'][0], bbox) for f in dec['building']['features']],
        'poi': [dequantize(f['rings'][0], bbox)[0] for f in dec['poi']['features']],
    }
    dev = [math.hypot(a[0] - b[0], a[1] - b[1])
           for a, b in zip(raw['road'], dec_raw['road'])]
    for pts, pts_q in zip(raw['building'], dec_raw['building']):
        dev += [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pts, pts_q)]
    for p, p_q in zip(raw['poi'], dec_raw['poi']):
        dev.append(math.hypot(p[0] - p_q[0], p[1] - p_q[1]))
    max_dev = max(dev)
    # 每个坐标轴的量化误差不超过半个格，平面上最大距离因此不超过 √2/2 个格
    print(f'  反量化位置与原始位置的最大偏差 {max_dev:.3f} m；'
          f'单轴误差上限 {step / 2:.3f} m，平面误差上限 {step * math.sqrt(2) / 2:.3f} m，'
          f'不超过 1 个量化单位（{step:.3f} m）: {max_dev <= step}')

    # ---------- 4. 编码体积与命令流示例 ----------
    print('\n[4] 命令流示例（教材 6.7.3 的三角形 (0,0)→(1000,0)→(1000,1000)）')
    tri = encode_geometry([[(0, 0), (1000, 0), (1000, 1000)]], GEOM_POLYGON)
    print(f'  命令流整数: {tri}')
    print(f'  对应教材: [9, 0, 0, 18, 2000, 0, 0, 2000, 15]  '
          f'{"一致" if tri == [9, 0, 0, 18, 2000, 0, 0, 2000, 15] else "不一致"}')

    sizes = {}
    for name, fs in layers:
        rings = [r for f in fs for r in f.rings]
        mvt = sum(len(f.geometry_codes()) for f in fs)
        # varint 后几何字节数按实际编码测量
        mvt_bytes = sum(len(b''.join(enc_varint(c) for c in f.geometry_codes())) for f in fs)
        sizes[name] = (mvt_bytes, naive_bytes(rings))

    # ---------- 5. 出图 ----------
    fig_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mvt_tile.png')
    draw_figure(bbox, raw, dec_raw, sizes, fig_path)
    print(f'\n[5] 图已保存: {fig_path}')
    print('\n结论：一块瓦片之所以小，是三层结构叠加的结果——瓦片网格把全球切成'
          '可直接寻址的块（不需要树），图层与 extent 让样式与量化彼此独立，'
          '增量 + zigzag + varint 让小位移只占 1 字节。')
