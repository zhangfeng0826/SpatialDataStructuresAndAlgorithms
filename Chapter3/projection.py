import math

class ProjectionTransformer:
    def __init__(self):
        pass

    def orthographic_projection(self, points):
        """
        正交投影：将三维点投影到二维平面 (x, y)
        :param points: 三维点的列表，格式为 [(x1, y1, z1), (x2, y2, z2), ...]
        :return: 投影后的二维点列表 [(x1, y1), (x2, y2), ...]
        """
        return [(x, y) for x, y, z in points]

    def perspective_projection(self, points, d):
        """
        透视投影：将三维点投影到二维平面 (x, y)
        :param points: 三维点的列表，格式为 [(x1, y1, z1), (x2, y2, z2), ...]
        :param d: 投影平面的距离（视点到投影平面的距离）
        :return: 投影后的二维点列表 [(x1, y1), (x2, y2), ...]
        """
        projected_points = []
        for x, y, z in points:
            if z == 0:  # 避免除以零
                z = 1e-10
            x_proj = (x * d) / z
            y_proj = (y * d) / z
            projected_points.append((x_proj, y_proj))
        return projected_points


    def mercator_projection(self, points):
        """
        墨卡托投影：将经纬度坐标投影到二维平面 (x, y)
        :param points: 经纬度点的列表，格式为 [(lon1, lat1), (lon2, lat2), ...]
        :return: 投影后的二维点列表 [(x1, y1), (x2, y2), ...]
        """
        projected_points = []
        for lon, lat in points:
            # 将经纬度转换为弧度
            lon_rad = math.radians(lon)
            lat_rad = math.radians(lat)

            # 墨卡托投影公式
            x = lon_rad
            y = math.log(math.tan(math.pi / 4 + lat_rad / 2))

            projected_points.append((x, y))
        return projected_points

    import math

    def lambert_projection(self, points, lat0, lon0, lat1, lat2):
        """
        兰伯特投影：将经纬度坐标投影到二维平面 (x, y)
        :param points: 经纬度点的列表，格式为 [(lon1, lat1), (lon2, lat2), ...]
        :param lat0: 参考纬度
        :param lon0: 参考经度
        :param lat1: 第一标准纬度
        :param lat2: 第二标准纬度
        :return: 投影后的二维点列表 [(x1, y1), (x2, y2), ...]
        """
        projected_points = []
        for lon, lat in points:
            # 将经纬度转换为弧度
            lon_rad = math.radians(lon)
            lat_rad = math.radians(lat)
            lat0_rad = math.radians(lat0)
            lon0_rad = math.radians(lon0)
            lat1_rad = math.radians(lat1)
            lat2_rad = math.radians(lat2)

            # 计算兰伯特投影参数
            n = math.log(math.cos(lat1_rad) / math.cos(lat2_rad)) / \
                math.log(math.tan(math.pi / 4 + lat2_rad / 2) / math.tan(math.pi / 4 + lat1_rad / 2))
            F = math.cos(lat1_rad) * (math.tan(math.pi / 4 + lat1_rad / 2) ** n) / n
            rho = F * (math.tan(math.pi / 4 + lat_rad / 2)) ** (-n)
            rho0 = F * (math.tan(math.pi / 4 + lat0_rad / 2)) ** (-n)

            # 计算投影坐标
            x = rho * math.sin(n * (lon_rad - lon0_rad))
            y = rho0 - rho * math.cos(n * (lon_rad - lon0_rad))

            projected_points.append((x, y))
        return projected_points