"""
作者：
日期：
功能：点实体数据结构
算法：
"""

import math

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y
# 返回x值
    def getX(self):
        return self.x

    def getY(self):
        return self.y

    def __str__(self):
        return f'({self.x}, {self.y})'

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

    def __ne__(self, other):
        return self.x != other.x or self.y != other.y

    def __repr__(self):
        return f'Point({self.x}, {self.y})'

    def __getitem__(self, item):
        if item == 0:
            return self.x
        elif item == 1:
            return self.y
        else:
            return None

    def euclidean_distance(self, other):
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)

    def manhattan_distance(self, other):
        return abs(self.x - other.x) + abs(self.y - other.y)

    def spherical_distance(self, other):
        R = 6371
        lon1 = math.radians(other.x)
        lat1 = math.radians(other.y)
        lon2 = math.radians(self.x)
        lat2 = math.radians(self.y)
        dlat = lon2 - lon1
        dlon = lat2 - lat1
        a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
        c = 2 * math.asin(min(1.0, math.sqrt(a)))
        distance = R * c
        return distance

    def point2line(self, other1, other2):
        dy = other2.y - other1.y
        dx = other2.x - other1.x

        a = dy
        b = -dx
        c = dx * other1.y - dy * other1.x

        if a == 0 and b == 0:
            distance = self.euclidean_distance(other1)
            return distance

        distance = abs(a*self.x +b*self.y+c)/math.sqrt(a**2 + b**2)
        return distance

    def sideplr(self, other_b, other_c):
        flag = (self.x - other_b.x)*(other_c.y - other_b.y)-(other_c.x - other_b.x)*(self.y - other_b.y)
        return flag
        # if flag == 0:
        #     return f'point is on the line b to c'
        # elif flag > 0:
        #     return f'point is on the right side of line b to c'
        # else:
        #     return f'point is on the left side of line b to c'




if __name__ == '__main__':
    pb = Point(20,30)
    pc = Point(10,20)
    pa = Point(40,150)
    print(pa.sideplr(pb, pc))

