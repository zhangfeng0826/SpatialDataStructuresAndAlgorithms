"""
多边形拓扑运算基础参考实现（教学用）

对应讲义《第3章 矢量数据结构与算法》3.3 节：
    - 点在多边形内判定（射线法）
    - 多边形面积与方向
    - 凸多边形求交（Sutherland-Hodgman 裁剪）
    - 凸多边形叠加（交集 / 差集 / 并集）
    - 凸多边形缓冲区生成（外法线偏移 + 圆角）

说明：本文件用于说明“交点求解 + 拓扑追踪”的基本思路，仅保证凸多边形情形的正确性。
一般非凸多边形、带洞多边形及退化情形（重合边、自相交）应使用 GEOS / JTS / Shapely 等成熟引擎。
所有多边形均以 [(x, y), ...] 表示，首尾不重复（若传入闭合环会自动去掉重复末点）。
"""

import math

EPS = 1e-9


def _clean_ring(ring):
    pts = [(float(x), float(y)) for x, y in ring]
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < EPS:
        pts.pop()
    if len(pts) < 3:
        raise ValueError("多边形至少需要 3 个不重复顶点")
    return pts


def signed_area(ring):
    """带符号面积：逆时针为正，顺时针为负。"""
    pts = _clean_ring(ring)
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def polygon_area(ring):
    return abs(signed_area(ring))


def ensure_ccw(ring):
    """将多边形统一为逆时针方向（内部在边的左侧）。"""
    pts = _clean_ring(ring)
    return pts if signed_area(pts) > 0 else list(reversed(pts))


def point_in_polygon(point, ring):
    """射线法判断点是否在多边形内部；位于边界上返回 'boundary'。"""
    pts = _clean_ring(ring)
    px, py = float(point[0]), float(point[1])
    inside = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        # 先判边界：点到线段距离近似为 0 且投影落在线段范围内
        dx, dy = x2 - x1, y2 - y1
        seg_len2 = dx * dx + dy * dy
        if seg_len2 > EPS:
            t = ((px - x1) * dx + (py - y1) * dy) / seg_len2
            if -EPS <= t <= 1.0 + EPS:
                cx, cy = x1 + t * dx, y1 + t * dy
                if math.hypot(px - cx, py - cy) < EPS:
                    return 'boundary'
        # 射线法：半开区间避免顶点重复计数
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if x_int > px:
                inside = not inside
    return inside


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _line_intersection(p1, p2, q1, q2):
    """两条无限直线的交点；平行返回 None。"""
    r = (p2[0] - p1[0], p2[1] - p1[1])
    s = (q2[0] - q1[0], q2[1] - q1[1])
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < EPS:
        return None
    t = ((q1[0] - p1[0]) * s[1] - (q1[1] - p1[1]) * s[0]) / denom
    return (p1[0] + t * r[0], p1[1] + t * r[1])


def _clip_halfplane(poly, a, b):
    """用有向边 a->b 的左侧半平面裁剪多边形（Sutherland-Hodgman 单步）。"""
    out = []
    n = len(poly)
    if n == 0:
        return out
    for i in range(n):
        cur, prev = poly[i], poly[i - 1]
        cur_in = _cross(a, b, cur) >= -EPS
        prev_in = _cross(a, b, prev) >= -EPS
        if cur_in:
            if not prev_in:
                inter = _line_intersection(prev, cur, a, b)
                if inter is not None:
                    out.append(inter)
            out.append(cur)
        elif prev_in:
            inter = _line_intersection(prev, cur, a, b)
            if inter is not None:
                out.append(inter)
    return out


def convex_polygon_intersection(subject, clip):
    """两个逆时针凸多边形的交集，返回凸多边形（无交集时返回 []）。"""
    output = ensure_ccw(subject)
    clip = ensure_ccw(clip)
    for i in range(len(clip)):
        output = _clip_halfplane(output, clip[i], clip[(i + 1) % len(clip)])
        if not output:
            return []
    return output


def convex_polygon_difference(subject, clip):
    """
    凸多边形差集 subject - clip，返回一个或多个凸多边形片段。
    思路：对 clip 的每条边，用其外侧半平面裁剪 subject 的一部分，
    并按 clip 边依次剥离，剩余部分为未被覆盖的凸片。
    """
    subject = ensure_ccw(subject)
    clip = ensure_ccw(clip)
    pieces = []
    remainder = subject
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        # 位于 a->b 右侧（外侧）的部分属于差集
        outside = _clip_halfplane(remainder, b, a)
        if len(outside) >= 3:
            pieces.append(outside)
        # 留在内侧的部分继续被后续边剥离
        remainder = _clip_halfplane(remainder, a, b)
        if not remainder:
            break
    return pieces


def polygon_overlay(subject, clip, op='intersection'):
    """
    凸多边形叠加分析入口。
    op: 'intersection' 返回单个凸多边形（或 []）；
        'difference' / 'union' 返回凸多边形列表。
    """
    if op == 'intersection':
        return convex_polygon_intersection(subject, clip)
    if op == 'difference':
        return convex_polygon_difference(subject, clip)
    if op == 'union':
        return [ensure_ccw(subject)] + convex_polygon_difference(clip, subject)
    raise ValueError("op 必须是 intersection / difference / union")


def _outward_normal(a, b):
    """逆时针多边形边 a->b 的外法线单位向量（内部在左、外侧在右）。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < EPS:
        raise ValueError("存在零长度边")
    return (dy / length, -dx / length)


def convex_buffer(ring, distance, arc_steps=8):
    """
    凸多边形的外缓冲区（Minkowski 和近似）：直线段外移 distance，
    顶点处以 distance 为半径生成圆角，arc_steps 控制每个圆角的采样段数。
    """
    pts = ensure_ccw(ring)
    distance = float(distance)
    if distance < 0:
        raise ValueError("外缓冲距离须为非负数")
    if distance == 0:
        return pts
    n = len(pts)
    normals = [_outward_normal(pts[i], pts[(i + 1) % n]) for i in range(n)]
    buffer = []
    for i in range(n):
        v = pts[i]
        n_prev = normals[(i - 1) % n]
        n_curr = normals[i]
        a0 = math.atan2(n_prev[1], n_prev[0])
        a1 = math.atan2(n_curr[1], n_curr[0])
        sweep = (a1 - a0) % (2 * math.pi)  # 逆时针凸多边形的外转角
        for k in range(arc_steps + 1):
            ang = a0 + sweep * k / arc_steps
            buffer.append((v[0] + distance * math.cos(ang),
                           v[1] + distance * math.sin(ang)))
    return buffer


if __name__ == '__main__':
    square_a = [(0, 0), (2, 0), (2, 2), (0, 2)]
    square_b = [(1, 1), (3, 1), (3, 3), (1, 3)]

    inter = polygon_overlay(square_a, square_b, 'intersection')
    diff = polygon_overlay(square_a, square_b, 'difference')
    union = polygon_overlay(square_a, square_b, 'union')
    buf = convex_buffer(square_a, 0.5, arc_steps=4)

    print("A 面积 =", polygon_area(square_a))
    print("A∩B =", [(round(x, 3), round(y, 3)) for x, y in inter],
          "面积 =", round(polygon_area(inter), 3))
    print("A-B 片段数 =", len(diff),
          "面积 =", round(sum(polygon_area(p) for p in diff), 3))
    print("A∪B 片段数 =", len(union),
          "面积 =", round(sum(polygon_area(p) for p in union), 3))
    print("A 的 0.5 缓冲区顶点数 =", len(buf),
          "面积 =", round(polygon_area(buf), 3))
    print("点 (1.5, 1.5) 是否在 A∩B 内 =", point_in_polygon((1.5, 1.5), inter))
