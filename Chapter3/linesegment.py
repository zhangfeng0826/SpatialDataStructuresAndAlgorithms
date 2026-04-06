
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def sideplr(self, p1, p2):
        result = (self.x-p1.x)*(p2.y - p1.y)-(p2.x - p1.x)*(self.y - p1.y)
        return result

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

        if (self.xmax < other.xmin or self.xmin > other.xmax or
                self.ymax < other.ymin or self.ymin > other.ymax):
            return False

        left_flag = self.start.sideplr(other.start, other.end)
        right_flag = self.end.sideplr(other.start, other.end)

        left_flag2 = other.start.sideplr(self.start, self.end)
        right_flag2 = other.end.sideplr(self.start, self.end)

        if left_flag * right_flag > 0 and left_flag2 * right_flag2 > 0:
            return True

        return False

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

        if x2 == x1 and x4 == x3:
            return None

        if x2 == x1:
            k2 = (y4 - y3) / (x4 - x3)
            b2 = y3 - k2 * x3
            x = x1
            y = k2 * x + b2
            return Point(x, y)

        if x4 == x3:
            k1 = (y2 - y1) / (x2 - x1)
            b1 = y1 - k1 * x1
            x = x3
            y = k1 * x + b1
            return Point(x, y)

        k1 = (y2 - y1) / (x2 - x1)
        b1 = y1 - k1 * x1

        k2 = (y4 - y3) / (x4 - x3)
        b2 = y3 - k2 * x3

        if k1 == k2:
            return None

        x = (b2 - b1) / (k1 - k2)
        y = k1 * x + b1

        return Point(x, y)

    def get_intersection_vector(self, other):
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

        dx1 = x2 - x1
        dy1 = y2 - y1
        dx2 = x4 - x3
        dy2 = y4 - y3

        denom = dx1 * dy2 - dy1 * dx2
        if denom == 0:
            return None

        t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom

        x = x1 + t * dx1
        y = y1 + t * dy1

        return Point(x, y)

