"""
姓名：张三
学号：20230010010
班级：地信2301
时间：2025年3月10日
实验题目：多边形polygon的几何特性算法
"""

from point import Point

class Polygon:

    def __init__(self, points):
        if points[0].x != points[len(points) - 1].x and points[0].y != points[len(points) - 1].y:
            print("多边形的点不闭合！")
        self.points = points
        self.num_vert = len(points)
        self.max_x = max(p.x for p in self.points)
        self.max_y = max(p.y for p in self.points)
        self.min_x = min(p.x for p in self.points)
        self.min_y = min(p.y for p in self.points)

    def perimeter(self):
        perimeter = 0
        for i in range(self.num_vert - 1):
            perimeter += self.points[i].euclidean_distance(self.points[i + 1])
        return perimeter

    def area_centroid(self):
        mean_x = 0
        ymean = 0
        A = 0
        for i in range(self.num_vert - 1):
            area_i = (self.points[i+1].x * self.points[i].y - self.points[i].x * self.points[i+1].y)/2
            A += area_i
            mean_x += (self.points[i + 1].x + self.points[i].x) * area_i * 2
            ymean += (self.points[i+1].y + self.points[i].y) * area_i*2
        C = Point(mean_x / (6 * A), ymean / (6 * A))
        return abs(A),C

    def contains_point(self, point):
        tx = point.x
        ty = point.y
        crossing = 0
        inside_flag = 0
        for i in range(self.num_vert - 1):
            p1 = self.points[i]
            p2 = self.points[i+1]
            flag_y1 = (p1.y >= ty)  # p1 on or above point
            yflag2 = (p2.y >= ty)  # p2 on or above point
            if flag_y1 != yflag2:  # both sides of half-line
                xflag1 = (p1.x >= tx)  # left-right side of p1
                xflag2 = (p2.x >= tx)  # left-right side of p2
                if xflag1 == xflag2:  # both points on the same side
                    if xflag1:        # right side
                        crossing += 1
                        inside_flag = not inside_flag
                else:
                    m = p2.x - float((p2.y - ty)) * \
                        (p1.x - p2.x) / (p1.y - p2.y)
                    if m >= tx:
                        crossing += 1
                        inside_flag = not inside_flag

        return inside_flag, crossing

    def shoelace_formula(self):
        """
        使用鞋带公式计算多边形面积
        返回：面积值
        """
        n = len(self.points)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += self.points[i].x * self.points[j].y
            area -= self.points[j].x * self.points[i].y
        area = abs(area) / 2.0
        return area

    @staticmethod
    def shoelace_formula_static(points):
        """
        静态方法的鞋带公式计算面积
        参数：points - 点列表
        返回：面积值
        """
        n = len(points)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += points[i].x * points[j].y
            area -= points[j].x * points[i].y
        area = abs(area) / 2.0
        return area
