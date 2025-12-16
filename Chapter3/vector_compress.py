import numpy as np

def project_distance(point0, point1, point2):
    x0, y0 = point0[0], point0[1]
    x1, y1 = point1[0], point1[1]
    x2, y2 = point2[0], point2[1]

    length_square = (x2 - x1) ** 2 + (y2 - y1) ** 2 #原有计算错误，将x1写成了x0，y1写成了y0，改过来就对了。

    t = ((x0-x1)*(x2-x1) + (y0-y1)*(y2-y1))/length_square
    t = max(0, min(1,t))

    xc = x1+t*(x2-x1)
    yc = y1+t*(y2-y1)

    d = np.sqrt((x0-xc)**2 + (y0-yc)**2)
    return d

def douglas_peucker(points: list, threshold: float):

    if len(points) <= 2:
        return points

    max_distance = 0
    max_index = 0
    last_index = len(points) - 1

    for i in range(1, last_index):
        distance = project_distance(points[i], points[0], points[last_index])
        if distance > max_distance:
            max_distance = distance
            max_index = i

    if max_distance > threshold:
        left = douglas_peucker(points[:max_index+1], threshold)
        right = douglas_peucker(points[max_index:], threshold)
        return left[:-1] + right
    else:
        return [points[0], points[last_index]]

def visvalingam_whyatt_ver1(points:list, threshold2:int):
    """
    Visvalingam Whyatt矢量数据压缩算法,。。。。。。。。。。
    :param points: 待压缩线的点
    :param threshold2:压缩要求的压缩后的点数
    :return: result_points:points压缩后保留的点
    """
    if len(points) <= 2:
        return points

    last_index = len(points) - 1
    areas = []
    for i in range(1, last_index):
        area = 0.5 * abs(points[i-1][0] * (points[i][1] - points[i+1][1]) + points[i][0] * (points[i+1][1] - points[i-1][1]) + points[i+1][0] * (points[i-1][1] - points[i][1]))
        areas.append((i, area))

    areas.sort(key = lambda x: x[1])
    while len(areas) > threshold2 - 2:
        deleted_area = areas.pop(0)
        points.pop(deleted_area[0])
        for area_element in areas:
            i = area_element[0]
            new_area = 0.5 * abs(points[i - 1][0] * (points[i][1] - points[i + 1][1]) + points[i][0] * (
                        points[i + 1][1] - points[i - 1][1]) + points[i + 1][0] * (points[i - 1][1] - points[i][1]))
            area_element = (i,new_area)

        areas.sort(key=lambda x: x[1])

    result_points = [points[0]]
    for area_element in areas:
        result_points.append(points[area_element[0]])
    result_points.append(points[last_index])
    return result_points

def visvalingam_whyatt(points: list, threshold2: int):
    """
    Visvalingam-Whyatt 矢量数据压缩算法优化版。
    :param points: 待压缩线的点
    :param threshold2: 压缩后保留的点数
    :return: result_points: 压缩后保留的点
    """
    if len(points) <= 2 or threshold2 >= len(points):
        return points

    # 计算初始三角形面积
    areas = [
        (i, 0.5 * abs(
            points[i - 1][0] * (points[i][1] - points[i + 1][1]) +
            points[i][0] * (points[i + 1][1] - points[i - 1][1]) +
            points[i + 1][0] * (points[i - 1][1] - points[i][1])
        ))
        for i in range(1, len(points) - 1)
    ]

    # 按面积从小到大排序
    areas.sort(key=lambda x: x[1])

    # 使用集合跟踪被删除的点索引，避免直接修改列表
    removed_indices = set()

    while len(points) - len(removed_indices) > threshold2:
        # 删除面积最小的点
        index, _ = areas.pop(0)
        removed_indices.add(index)

        # 更新相邻点的面积
        for j in range(len(areas)):
            i, _ = areas[j]
            if i in removed_indices:
                continue

            # 找到有效的相邻点
            prev_index = i - 1
            next_index = i + 1
            while prev_index in removed_indices and prev_index > 0:
                prev_index -= 1
            while next_index in removed_indices and next_index < len(points) - 1:
                next_index += 1

            # 如果有效相邻点存在，则更新面积
            if prev_index >= 0 and next_index < len(points):
                new_area = 0.5 * abs(
                    points[prev_index][0] * (points[i][1] - points[next_index][1]) +
                    points[i][0] * (points[next_index][1] - points[prev_index][1]) +
                    points[next_index][0] * (points[prev_index][1] - points[i][1])
                )
                areas[j] = (i, new_area)

        # 重新排序
        areas.sort(key=lambda x: x[1])

    # 构建结果点集
    result_points = [points[i] for i in range(len(points)) if i not in removed_indices]
    return result_points


def vertical_distance_ver1(points, threshold):
    """
    矢量数据压缩——垂距限值法
    :param points: 待压缩线的点集合list
    :param threshold: 点到线的距离阈值，大于该阈值，则点保留，小于则点舍弃
    :return: 压缩后的点集合list
    """
    if len(points) <= 2:
        return points

    key_index = 0
    last_index = len(points) - 1
    result_points = [points[0]]
    for i in range(1, last_index):
        distance = project_distance(points[i], points[key_index], points[i+1])
        if distance > threshold:
            key_index = i
            result_points.append(points[i])
    result_points.append(points[last_index])
    return result_points

def vertical_distance(points, threshold):
    """
    矢量数据压缩——垂距限值法
    :param points: 待压缩线的点集合list
    :param threshold: 点到线的距离阈值，大于该阈值，则点保留，小于则点舍弃
    :return: 压缩后的点集合list
    """
    if len(points) <= 2:
        return points

    result_points = [points[0]]  # 保留第一个点
    key_index = 0  # 当前参考点的索引

    for i in range(1, len(points) - 1):
        # 计算点到线的垂直距离
        distance = project_distance(points[i], points[key_index], points[-1])
        if distance > threshold:
            result_points.append(points[i])  # 保留当前点
            key_index = i  # 更新参考点索引

    result_points.append(points[-1])  # 保留最后一个点
    return result_points


def angle_based_ver1(points, threshold):
    """
    基于角度的矢量压缩算法
    :param points:
    :param threshold:
    :return:
    """
    if len(points) <= 2:
        return points

    last_index = len(points) - 1
    result_points = [points[0]]
    for i in range(1, last_index):
        u = np.array(points[i-1]) - np.array(points[i])
        v = np.array(points[i+1]) - np.array(points[i])
        cos_theta = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        cos_theta = max(-1, min(1,cos_theta))
        theta = np.arccos(cos_theta)
        if theta < threshold:
            result_points.append(points[i])
    result_points.append(points[last_index])
    return result_points

def angle_based(points, threshold):
    """
    基于角度的矢量压缩算法
    :param points: 待压缩线的点集合 list
    :param threshold: 角度阈值（弧度），小于该阈值的点将被保留
    :return: 压缩后的点集合 list
    """
    if len(points) <= 2:
        return points

    result_points = [points[0]]  # 保留第一个点
    threshold_cos = np.cos(threshold)  # 预计算阈值的余弦值，避免重复计算

    for i in range(1, len(points) - 1):
        # 计算向量 u 和 v
        u = np.array(points[i - 1]) - np.array(points[i])
        v = np.array(points[i + 1]) - np.array(points[i])

        # 计算余弦值
        cos_theta = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        cos_theta = max(-1, min(1, cos_theta))  # 限制 cos_theta 在 [-1, 1] 范围内

        # 判断角度是否小于阈值
        if cos_theta < threshold_cos:
            result_points.append(points[i])

    result_points.append(points[-1])  # 保留最后一个点
    return result_points


if __name__ == '__main__':
    points = [(0, 0), (1, 1), (2, 1.5), (3, 1.8), (4, 1.9), (5, 2), (6, 1.9), (7, 1.7), (8, 1.5), (9, 1), (10, 0)]
    threshold = 0.5
    print('初始点数：',len(points))
    result_dp = douglas_peucker(points, threshold)
    print(len(result_dp))
    result_vw = visvalingam_whyatt(points, 3)
    print(len(result_vw))
    result_vt = vertical_distance(points, threshold)
    print(len(result_vt))
    result_angle = angle_based(points, np.pi / 2)
    print(len(result_angle))
