import math
from math import sqrt

# Point类继承于Object类
# object提供基本的对象行为作为所有对象的基类，object提供了一些基础方法，例如：
# str()：返回对象的字符串表示（默认为对象的内存地址）。
# repr()：返回对象的正式字符串表示。
# eq(other)：判断两个对象是否相等。
# ne(other)：判断两个对象是否不相等。
# hash()：返回对象的哈希值，使对象可以用作字典的键。

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def getitem(self, item):
        if item == 0:
            return self.x
        if item == 1:
            return self.y
        return None

    def get_x(self):
        return self.x

    def get_y(self):
        return self.y

    def __eq__(self, other):
        if isinstance(other, Point):  #判断一个对象是否是一个已知的类型
            return self.x == other.x and self.y == other.y
        return NotImplemented

    # NotImplemented
    # 对象向运行时环境发出一个信号，告诉运行环境如果当前操作失败，它应该再检查一下其他可行方法。例如在 a == b 表达式，如果
    # a.__eq__(b)  返回  NotImplemented，那么 Python  会尝试  b.__eq__(a)。如果调用  b  的 __eq__() 方法可以返回
    # True 或者 False，那么该表达式就成功了。如果 b.__eq__(a) 也不能得出结果，那么 Python 会继续尝试其他方法，例如使用 != 来比较。　

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented: return result
        return not result

    def __str__(self):
        if type(self.x) == int and type(self.y) == int:
            return "({0},{1})".format(self.x, self.y)
        else:
            return "({0: .1f},{1: .1f})".format(self.x, self.y)
    # 自定义类的实例化对象输出
    def __repr__(self):
        if type(self.x) == int and type(self.y) == int:
            return "({0},{1})".format(self.x, self.y)

        else:
            return "({0: .1f},{1: .1f})".format(self.x, self.y)

    # 欧几里得距离
    def euclidean_distance(self, other):
        return sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)
    #曼哈顿距离
    def manhattan_distance(self, other):
        return abs(self.x - other.x) + abs(self.y - other.y)
    # 球面距离，通过弧度计算
    def spherical_distance(self, other):
        # 定义点时，x为经度，y为纬度
        D=6371    #地球半径
        lat1=math.radians(self.y)
        lon1=math.radians(self.x)
        lat2=math.radians(other.y)
        lon2=math.radians(other.x)
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        sinlat = math.sin(dlat/2.0)
        sinlon = math.sin(dlon/2.0)
        alpha = (sinlat ** 2) + math.cos(lat1) * math.cos(lat2) * (sinlon ** 2)
        c = 2*math.asin(min(1.0, math.sqrt(alpha)))
        d=D*c
        return d
    #点到线的距离
    def distance_to_line(self, other1, other2):
        x0 = float(self.x)
        y0 = float(self.y)
        x1 = float(other1.x)
        y1 = float(other1.y)
        x2 = float(other2.x)
        y2 = float(other2.y)
        dy = y1 - y2
        dx = x1 - x2
        a = dy
        b = -dx
        c = y1*dx - x1*dy
        if a==0 and b==0:    #other1和other2是同一个点
            d = math.sqrt((x1-x0)**2+(y1-y0)**2) #则距离就是两点之间的距离
        else:
            d = abs(a*x0+b*y0+c)/math.sqrt(a*a+b*b)
        return d

    def sideplr(self, p1, p2):
        result = (self.x-p1.x)*(p2.y - p1.y)-(p2.x - p1.x)*(self.y - p1.y)
        return result


if __name__ == '__main__':
    p1 = Point(1,2)
    p1.getitem(0)
    p1.getitem(1)
