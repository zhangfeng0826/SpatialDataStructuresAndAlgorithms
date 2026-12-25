import math
from datetime import datetime

from point import Point

class Polygon:
    def __init__(self, points):
        self.points = points
        self.num_points = len(points)
        self.max_x = max(p[0] for p in points)
        self.min_x = min(p[0] for p in points)
        self.max_y = max(p[1] for p in points)
        self.min_y = min(p[1] for p in points)


    def perimeter(self):
        p_length = 0
        for i in range(self.num_points-1):
            p1 = Point(self.points[i][0], self.points[i][1])
            p2 = Point(self.points[i+1][0], self.points[i+1][1])
            p_length = p_length + p1.euclidean_distance(p2)
        return p_length
    pointLength = 0

    def centroid_and_area(self):
        area = 0.0
        centroid_x = 0.0
        centroid_y = 0.0
        for i in range(self.num_points-1):
            p1 = Point(self.points[i][0], self.points[i][1])
            p2 = Point(self.points[i+1][0], self.points[i+1][1])
            area = area + (p2.x * p1.y)-(p1.x*p2.y)
            centroid_x = centroid_x + (p1.x+p2.x)*[(p2.x * p1.y)-(p1.x*p2.y)]
            centroid_y = centroid_y + (p1.y+p2.y)*[(p2.x * p1.y)-(p1.x*p2.y)]
        area = area/2.0
        centroid_x = centroid_x/6*area
        centroid_y = centroid_y/6*area
        return abs(area), (centroid_x, centroid_y)

    # 判断点是否在多边形内
    def contains_point(self, point):
        cross_number = 0
        is_inside = False

        for i in range(self.num_points):
            p1 = Point(self.points[i][0], self.points[i][1])
            # 取下一个顶点；最后一个顶点要回绕到首点，否则闭合边会被漏掉并越界
            p2 = Point(self.points[(i + 1) % self.num_points][0],
                       self.points[(i + 1) % self.num_points][1])
            flag_y1 = (p1.y >= point.y)
            flag_y2 = (p2.y >= point.y)
            if flag_y1 != flag_y2:
                flag_x1 = (p1.x >= point.x)
                flag_x2 = (p2.x >= point.x)
                if flag_x1 == flag_x2:
                    if flag_x1:
                        cross_number = cross_number + 1
                        is_inside = not is_inside
                else:
                    intersect_x = p2.x - (p2.y - point.y)*(p2.x - p1.x)/(p2.y - p1.y)
                    # 判据是交点是否在待判点的右侧，而不是交点是否为正
                    if intersect_x > point.x:
                        cross_number = cross_number + 1
                        is_inside = not is_inside
            # 每轮循环开头都会重新取 p1、p2 与 flag_y1，这里不必再手工推进
        return is_inside, cross_number

if __name__ == '__main__':
    points = [[1,2],[1,5],[3,4],[3,1],[2,1],[1,2]]
    polygon = Polygon(points)
    print(polygon.contains_point(Point(2,3)))

