from point import Point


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
