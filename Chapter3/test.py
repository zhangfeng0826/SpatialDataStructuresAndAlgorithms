# 本文件为章节调试草稿，不属于教材程序清单
from point import Point
import polygon
import matplotlib.pyplot as plt

# 点到线的距离测试
# p0 = point.Point(10,0)
# p1 = point.Point(-83,40)
# p2 = point.Point(116.56,39.91)
# print(p0.distance_to_line(p1,p2))

# 多边形质心和面积、周长测试
# points = [ [0,10], [5,0], [10,10], [15,0], [20,10],
# [25,0], [30,20], [40,20], [45,0], [50,50],
# [40,40], [30,50], [25,20], [20,50], [15,10],
# [10,50], [8, 8], [4,50], [0,10] ]
#
# polygon = polygon.Polygon([point.Point(p[0],p[1]) for p in points])
# print(polygon.area_centroid())
# print(polygon.perimeter())

# 判断一个点在线的左侧或右侧或线上
# p=point.Point(1,1)
# p1=point.Point(0,0)
# p2=point.Point(1,0)
# print("点%s在线%s->%s的：%s"%(p,p1,p2, '左侧' if p.sideplr(p1,p2)>0 else ('右侧' if p.sideplr(p1,p2)<0 else '线上') ))

# 求两条线的交点
# p1 = Point(1, 2)
# p2 = Point(3, 4)
# p3 = Point(2, 1)
# p4 = Point(1, 4)
# s1 = linesegment.Segment(p1, p2)
# s2 = linesegment.Segment(p3, p4)
# s3 = linesegment.Segment(p1, p2)
# print(s1.get_intersection(s2))
# print(s1.get_intersection(s3))
# print(s1==s2)
# print(s1==s3)

# 判断点是否在多边形内
points = [ [0,10], [5,0], [10,10], [15,0], [20,10],
[25,0], [30,20], [40,20], [45,0], [50,50],
[40,40], [30,50], [25,20], [20,50], [15,10],
[10,50], [8, 8], [4,50], [0,10] ]
ppgon = polygon.Polygon([Point(p[0], p[1]) for p in points])
inout = lambda pip: "IN" if pip is True else "OUT"
p = Point(10, 30)
print ("Point %s is %s"%(p, inout(ppgon.contains_point(p)[0])))
p = Point(10, 20)
print ("Point %s is %s"%(p, inout(ppgon.contains_point(p)[0])))
p = Point(20, 40)
print ("Point %s is %s"%(p, inout(ppgon.contains_point(p)[0])))
p = Point(5, 40)
print("Point %s is %s"%(p, inout(ppgon.contains_point(p)[0])))

xarr = []
yarr = []
for p in points:
    xarr.append(p[0])
    yarr.append(p[1])
plt.plot(xarr, yarr)
plt.plot(10,30, marker = 'o')
# plt.plot(10,20, marker = 'o')
# plt.plot(20,40, marker = 'o')
# plt.plot(5,40, marker = '.')
plt.show()