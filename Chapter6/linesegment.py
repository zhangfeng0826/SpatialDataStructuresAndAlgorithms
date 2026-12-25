from point import Point
"""
作者：
日期：
作用：线段数据结构
"""

class Segment:
    def __init__(self, id, left_point, right_point):
        if not isinstance(left_point, Point):
            print("输入的参数不符合要求。")
        if not isinstance(right_point, Point):
            print("输入的参数不符合要求。")
        self.max_x = max(right_point.x,left_point.x)
        self.max_y = max(right_point.y,left_point.y)
        self.min_x = min(left_point.x,right_point.x)
        self.min_y = min(left_point.y,right_point.y)

        self.id = id
        self.left_point = left_point
        self.right_point = right_point

    def intersection(self, other):
        flag_left1 = self.left_point.sideplr(other.left_point, other.right_point)
        flag_right1 = self.right_point.sideplr(other.left_point, other.right_point)
        if flag_left1 == 0 and flag_right1 != 0:
            return self.left_point
        if flag_left1 != 0 and flag_right1 == 0:
            return self.right_point
        if flag_left1 == 0 and flag_right1 == 0:
            return False
        if flag_left1 * flag_right1 > 0:
            return False
        return True

    def get_intersect_point(self, other):
        x1 = self.left_point.x
        x2 = self.right_point.x
        y1 = self.left_point.y
        y2 = self.right_point.y
        x3 = other.left_point.x
        y3 = other.right_point.y
        x4 = other.left_point.x
        y4 = other.right_point.y

        flag_left1 = self.left_point.sideplr(other.left_point, other.right_point)
        flag_right1 = self.right_point.sideplr(other.left_point, other.right_point)
        if flag_left1 == 0 and flag_right1 != 0:
            return self.left_point
        if flag_left1 !=0 and flag_right1 == 0:
            return self.right_point
        if flag_left1 == 0 and flag_right1 == 0:
            return None
        if flag_left1 * flag_right1 > 0:
            return None

        flag_left2 = other.left_point.sideplr(self.left_point, self.right_point)
        flag_right2 = other.right_point.sideplr(self.left_point, self.right_point)
        if flag_left2 == 0 and flag_right2 != 0:
            return other.left_point
        if flag_left2 !=0 and flag_right2 == 0:
            return other.right_point
        if flag_left2 == 0 and flag_right2 == 0:
            return False
        if flag_left2 * flag_right2 > 0:
            return False

        if x1 == x2:
            alpha2 = (y4-y3)/(x4-x3)
            x = x1
            y = alpha2*(x -x3)+y3
            return Point(x,y)
        if x3 == x4:
            alpha1 = (y2-y1)/(x2-x1)
            x = x3
            y = alpha1*(x -x1)+y1
            return Point(x,y)

if __name__ == "__main__":
    s1 = Segment(1, Point(10,20), Point(20,32))
    s2 = Segment(2, Point(20,30), Point(10,50))
    p = s1.get_intersect_point(s2)
    print(p)
