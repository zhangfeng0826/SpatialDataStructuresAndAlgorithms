import matplotlib.pyplot as plt

import numpy as np
from math import sqrt


def perpendicular_distance(point, line_start, line_end):
    # 计算点到线段的垂直距离
    if np.allclose(line_start, line_end):
        return sqrt((point[0] - line_start[0]) ** 2 + (point[1] - line_start[1]) ** 2)

    # 线段长度
    length_sq = (line_end[0] - line_start[0]) ** 2 + (line_end[1] - line_start[1]) ** 2

    # 计算投影比例
    t = max(0, min(1, ((point[0] - line_start[0]) * (line_end[0] - line_start[0]) +
                       (point[1] - line_start[1]) * (line_end[1] - line_start[1])) / length_sq))

    # 投影点
    projection = (line_start[0] + t * (line_end[0] - line_start[0]),
                  line_start[1] + t * (line_end[1] - line_start[1]))

    # 返回点到投影点的距离
    return sqrt((point[0] - projection[0]) ** 2 + (point[1] - projection[1]) ** 2)


def douglas_peucker(points, epsilon):
    """Douglas-Peucker算法实现"""
    if len(points) <= 2:
        return points

    # 找到离首尾连线最远的点
    max_distance = 0
    index = 0
    end = len(points) - 1

    for i in range(1, end):
        distance = perpendicular_distance(points[i], points[0], points[end])
        if distance > max_distance:
            index = i
            max_distance = distance

    # 如果最大距离大于阈值epsilon，则递归处理
    if max_distance > epsilon:
        # 递归算法
        left = douglas_peucker(points[:index + 1], epsilon)
        right = douglas_peucker(points[index:], epsilon)
        return left[:-1] + right
    else:
        return [points[0], points[end]]


def visvalingam_whyatt(points, num_points):
    """Visvalingam-Whyatt算法实现"""
    if len(points) <= num_points:
        return points

    # 计算每个点的有效面积(与相邻点形成的三角形的面积)
    areas = []
    for i in range(1, len(points) - 1):
        x1, y1 = points[i - 1]
        x2, y2 = points[i]
        x3, y3 = points[i + 1]
        area = abs(0.5 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)))
        areas.append((i, area))

    # 按照面积排序
    areas.sort(key=lambda x: x[1])

    # 需要移除的点的索引
    to_remove = set()
    while len(points) - len(to_remove) > num_points and areas:
        # 移除最小面积的点(i, area)
        index, _ = areas.pop(0)
        to_remove.add(index)

        prev_index = index - 1
        while prev_index in to_remove and prev_index >= 0:
            prev_index -= 1
        next_index = index + 1
        while next_index in to_remove and next_index < len(points):
            next_index += 1
        # 更新相邻点的面积
        for i, (idx, _) in enumerate(areas):
            if idx in {prev_index, next_index}:
                new_prev = idx - 1
                while new_prev >= 0 and new_prev in to_remove:
                    new_prev -= 1

                # 找到 idx 的有效后继（跳过已删除的点）
                new_next = idx + 1
                while new_next < len(points) and new_next in to_remove:
                    new_next += 1

                # 只有当 idx 有有效的前驱和后继时才计算面积
                if new_prev >= 0 and new_next < len(points):
                    x1, y1 = points[new_prev]
                    x2, y2 = points[idx]
                    x3, y3 = points[new_next]
                    new_area = abs(0.5 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)))
                    areas[i] = (idx, new_area)

        # 重新排序
        areas.sort(key=lambda x: x[1])

    # 构建结果，跳过被移除的点
    result = [point for i, point in enumerate(points) if i not in to_remove]
    return result



def vertical_distance(points, tolerance):
    """垂距限值法实现"""
    if len(points) <= 2:
        return points

    result = [points[0]]
    key = 0
    i = 1

    while i < len(points) - 1:
        # 计算当前点到key点与i+1点连线的垂直距离
        distance = perpendicular_distance(points[i], points[key], points[i + 1])

        if distance > tolerance:
            result.append(points[i])
            key = i
        i += 1

    result.append(points[-1])
    return result


def angle_based_simplification(points, angle_threshold):
    """基于角度的压缩算法"""
    if len(points) <= 2:
        return points

    result = [points[0]]

    for i in range(1, len(points) - 1):
        # 计算三个连续点形成的角度
        a = np.array(points[i - 1])
        b = np.array(points[i])
        c = np.array(points[i + 1])

        ba = a - b
        bc = c - b

        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(cosine_angle)

        # 如果角度小于阈值，则保留该点
        if angle < angle_threshold:
            result.append(points[i])

    result.append(points[-1])
    return result


if __name__ == "__main__":
    # 示例数据 - 一条简单的曲线
    points = [(0, 0), (1, 1), (2, 1.5), (3, 1.8), (4, 1.9),
              (5, 2), (6, 1.9), (7, 1.7), (8, 1.5), (9, 1), (10, 0)]

    print("原始点数:", len(points))

    # Douglas-Peucker算法
    dp_result = douglas_peucker(points, 0.5)
    print("Douglas-Peucker压缩后点数:", len(dp_result))

    # Visvalingam-Whyatt算法
    vw_result = visvalingam_whyatt(points, 5)
    print("Visvalingam-Whyatt压缩后点数:", len(vw_result))

    # 垂距限值法
    vd_result = vertical_distance(points, 0.5)
    print("垂距限值法压缩后点数:", len(vd_result))

    # 基于角度的压缩算法
    angle_result = angle_based_simplification(points, np.pi / 4)  # 45度阈值
    print("基于角度的压缩后点数:", len(angle_result))

# plt.rcParams['font.family'] = 'SimHei'  # 替换为你选择的字体
#
# A = (0, 0)
# B = (3, 0)
# P = (1, 2)
# C = (1, 0)
#
# plt.plot([A[0], B[0]], [A[1], B[1]], 'b-', label='线段 AB')
# plt.plot(P[0], P[1], 'ro', label='点 P')
# plt.plot([P[0], C[0]], [P[1], C[1]], 'r--', label='垂直距离')
# plt.plot(C[0], C[1], 'go', label='投影点 C')
# plt.axis('equal')
# plt.legend()
# plt.grid()
#
# plt.show()