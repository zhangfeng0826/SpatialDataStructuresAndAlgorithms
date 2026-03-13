from point import Point

import numpy as np


class Segment:
    def __init__(self, start, end):
        self.start = start
        self.end = end
        self.xmax = max(self.start.x, self.end.x)
        self.ymax = max(self.start.y, self.end.y)
        self.xmin = min(self.start.x, self.end.x)
        self.ymin = min(self.start.y, self.end.y)

    def __eq__(self, other):
        if isinstance(other, Segment):
            return (self.start == other.start and self.end == other.end) \
                or (self.start == other.end and self.end == other.start)
        return NotImplemented

    def test_intesection(self, other):
        if other is None:
            return False
        if self == other:
            return False
        left_flag = self.start.sideplr(other.start, other.end)
        right_flag = self.end.sideplr(other.start, other.end)
        if left_flag * right_flag >= 0:
            return False
        return True


    def get_intersection(self, other):
        if not self.test_intesection(other):
            return None
        x1 = float(self.start.x)
        y1 = float(self.start.y)
        x2 = float(self.end.x)
        y2 = float(self.end.y)
        x3 = float(other.start.x)
        y3 = float(other.start.y)
        x4 = float(other.end.x)
        y4 = float(other.end.y)

        if x1 != x2:
            alpha1 = (y2 - y1) / (x2 - x1)
        if x3 != x4:
            alpha2 = (y4 - y3) / (x4 - x3)
        if alpha1 == alpha2:
            return None
        if x1 == x2:
            y = alpha2 * (x1 - x3) + y3
            return Point(x1, y)
        if x3 == x4:
            y = alpha1 * (x3 - x1) + y1
            return Point(x3, y)
        x = (alpha1 * x1 - alpha2 * x3 + y3 - y1) / (alpha1 - alpha2)
        y = alpha1 * (x - x1) + y1
        return Point(x, y)

    def jude_cross(self, other):
        if self.start.sideplr(other.start, other.end) * self.end.sideplr(other.start, other.end) >= 0:
            return False
        if other.start.sideplr(self.start, self.end) * other.end.sideplr(self.start, self.end) >= 0:
            return False
        return True

    def get_cross(self, other):
        if not self.jude_cross(other):
            return None
        if self.start.x == self.end.x:
            x1 = float(self.start.x)
            y1 = float(self.start.y)
            x2 = float(self.end.x)
            y2 = float(self.end.y)
            x3 = float(other.start.x)
            y3 = float(other.start.y)
            x4 = float(other.end.x)
            y4 = float(other.end.y)

            if x3 != x4:
                alpha2 = (y4 - y3) / (x4 - x3)
                x = x1
                y = alpha2 * (x - x3) + y3
                return Point(x, y)
            else:
                return None
        if other.start.x == other.end.x:
            x1 = float(self.start.x)
            y1 = float(self.start.y)
            x2 = float(self.end.x)
            y2 = float(self.end.y)
            x3 = float(other.start.x)
            y3 = float(other.start.y)
            x4 = float(other.end.x)
            y4 = float(other.end.y)

            if x1 != x2:
                alpha1 = (y2 - y1) / (x2 - x1)
                x = x3
                y = alpha1 * (x - x1) + y1
                return Point(x, y)
            else:
                return None
        return self.get_intersection(other)

    def point_side(self, point):
        xa,ya = self.start.x,self.start.y
        xb,yb = self.end.x,self.end.y
        xp,yp = point.x,point.y

        ab = np.array([xb,yb])-np.array([xa, ya])
        ap = np.array([xp,yp])-np.array([xa, ya])

        cross = np.cross(ab,ap)
        if cross > 0:
            return '左侧'
        elif cross < 0:
            return '右侧'
        else:
            return '线上'



