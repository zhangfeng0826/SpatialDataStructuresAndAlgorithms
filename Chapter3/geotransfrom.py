import math

class GeometryTransformer:
    def __init__(self):
        pass

    def translate(self, points, tx, ty):
        """
        平移变换
        :param points: 点的列表，格式为 [(x1, y1), (x2, y2), ...]
        :param tx: x方向的平移距离
        :param ty: y方向的平移距离
        :return: 平移后的点列表
        """
        return [(x + tx, y + ty) for x, y in points]

    def scale(self, points, sx, sy):
        """
        缩放变换
        :param points: 点的列表，格式为 [(x1, y1), (x2, y2), ...]
        :param sx: x方向的缩放比例
        :param sy: y方向的缩放比例
        :return: 缩放后的点列表
        """
        return [(x * sx, y * sy) for x, y in points]

    def rotate(self, points, angle, center=(0, 0)):
        """
        旋转变换
        :param points: 点的列表，格式为 [(x1, y1), (x2, y2), ...]
        :param angle: 旋转角度（弧度制）
        :param center: 旋转中心，默认为原点 (0, 0)
        :return: 旋转后的点列表
        """
        cx, cy = center
        cos_theta = math.cos(angle)
        sin_theta = math.sin(angle)
        rotated_points = []
        for x, y in points:
            x_translated = x - cx
            y_translated = y - cy
            x_rotated = x_translated * cos_theta - y_translated * sin_theta
            y_rotated = x_translated * sin_theta + y_translated * cos_theta
            rotated_points.append((x_rotated + cx, y_rotated + cy))
        return rotated_points

    def affine_transform(self, points, matrix):
        """
        仿射变换
        :param points: 点的列表，格式为 [(x1, y1), (x2, y2), ...]
        :param matrix: 3x3 仿射变换矩阵
        :return: 变换后的点列表
        """
        transformed_points = []
        for x, y in points:
            x_new = matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]
            y_new = matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]
            transformed_points.append((x_new, y_new))
        return transformed_points

    def reflect(self, points, a, b, c):
        """
        镜像变换
        :param points: 点的列表，格式为 [(x1, y1), (x2, y2), ...]
        :param a: 直线方程 ax + by + c = 0 的系数 a
        :param b: 直线方程 ax + by + c = 0 的系数 b
        :param c: 直线方程 ax + by + c = 0 的系数 c
        :return: 镜像变换后的点列表
        """
        reflected_points = []
        for x, y in points:
            denom = a**2 + b**2
            x_ref = ((b**2 - a**2) * x - 2 * a * b * y - 2 * a * c) / denom
            y_ref = (-2 * a * b * x + (a**2 - b**2) * y - 2 * b * c) / denom
            reflected_points.append((x_ref, y_ref))
        return reflected_points

    def shear(self, points, shx, shy):
        """
        剪切变换
        :param points: 点的列表，格式为 [(x1, y1), (x2, y2), ...]
        :param shx: x方向的剪切因子
        :param shy: y方向的剪切因子
        :return: 剪切变换后的点列表
        """
        return [(x + shx * y, y + shy * x) for x, y in points]


# 示例用法
if __name__ == "__main__":
    transformer = GeometryTransformer()

    points = [(1, 2), (3, 4), (5, 6)]

    # 平移
    translated_points = transformer.translate(points, 2, 3)
    print("平移后的点:", translated_points)

    # 缩放
    scaled_points = transformer.scale(points, 2, 0.5)
    print("缩放后的点:", scaled_points)

    # 旋转
    rotated_points = transformer.rotate(points, math.radians(90))
    print("旋转后的点:", rotated_points)

    # 仿射变换
    matrix = [
        [2, 0, 1],
        [0, 0.5, 2],
        [0, 0, 1]
    ]
    affine_points = transformer.affine_transform(points, matrix)
    print("仿射变换后的点:", affine_points)

    # 镜像变换
    reflected_points = transformer.reflect(points, 1, -1, 0)
    print("镜像变换后的点:", reflected_points)

    # 剪切变换
    sheared_points = transformer.shear(points, 0.5, 0)
    print("剪切变换后的点:", sheared_points)

    """
    输出结果：
    平移后的点: [(3, 5), (5, 7), (7, 9)]
    缩放后的点: [(2, 1.0), (6, 2.0), (10, 3.0)]
    旋转后的点: [(-2.0, 1.0), (-4.0, 3.0), (-6.0, 5.0)]
    仿射变换后的点: [(3.0, 3.0), (7.0, 4.0), (11.0, 5.0)]
    镜像变换后的点: [(2.0, 1.0), (4.0, 3.0), (6.0, 5.0)]
    剪切变换后的点: [(2.0, 2), (5.0, 4), (8.0, 6)]
    """