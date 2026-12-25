"""
Line segment intersections using the Bentley-Ottmann Algorithm.

Contact:
Ningchuan Xiao
The Ohio State University
Columbus, OH
"""

__author__ = "Ningchuan Xiao <ncxiao@gmail.com>"

import sys
# sys.path.append("..")
try:
    from bintrees import AVLTree   # 若读者环境里已装 bintrees，则优先使用官方实现
except ImportError:
    from avl_tree import AVLTree   # bintrees 已停止维护，且在 Python 3.12 上装不上，故回退到本目录自带的兼容实现

from intersection import *
from line_seg_eventqueue import *

def get_edges(t, p):
    """
    Gets the edges (segments) that contain point p as their right
    endpoint or in the interior
    获取将点 p 作为右端点或交点的线段
    输入： T和点p
    输出：lr，将点p作为右端点的线段集合，lc，将点p作为交点的线段集合。
    注意，此处的l代表线段，应该是line的首字母。原算法作者对变量的命名较为混乱，不要与代表left的l混淆。
    """
    lr = []
    lc = []
    for s in AVLTree(t): #遍历树中的每个节点，每个节点是一个线段segment
        if s.rp == p:    #如果当前线段的右端点是当前输入点
            lr.append(s) #将该线段增加到将点p作为右端点的线段集合中
        elif s.lp == p and s.status == INTERIOR: #如果当前线段的左端点是当前输入点，并且当前线段的状态是内部，不是端点
            lc.append(s) #将该线段增加到将点p作为交点的线段集合中
        elif sideplr(p, s.lp, s.rp) == 0:  #或者对当前输入点与线段的位置关系进行判断，如果该点在当前线段上
            lc.append(s) #那么也将该线段增加到将点p作为交点的线段集合中
    return lr, lc

def get_lr(T, s):
    """
    Returns the left and right neighbors (branches) of s in T.
    返回在 T 中的左右邻居，即线段 s 的分支
    """
    try:
        sl = T.floor_key(s)
    except KeyError:
        sl = None
    try:
        sr = T.ceiling_key(s)
    except KeyError:
        sr = None
    return sl, sr

def get_lrmost(T, segs):
    """
    Finds the leftmost and rightmost segments of segs in T
    获取在 T 中最左边或最右边的线段，该线段属于 segs 。
    """
    l = []
    for s in list(T):
        if s in segs:
            l.append(s)
    if len(l) < 1:
        return None, None
    return l[0], l[-1]

def find_new_event(s1, s2, p, q):
    """
    Tests if s1 intersects s2 at a point that is not in the event queue.
    When a new intersection point is found, a new event will be created
    and added to the event queue.
    检测线段s1 与s2的交点是否在event队列中。
    当发现一个新的交点时，会创建一个新的event，并将其增加到event队列中
    Input:
       s1: line segment
       s2: line segment
       p: the point of the current event
       q: event queue

    Output:
       True if a new point is found, False otherwise

    Change: the content in the queue (q) may change.
    """
    ip = intersectx(s1, s2)  #检测s1与s2是否相交
    if ip is None:   #如果不相交
        return False #返回false，不做任何处理
    if q.find(ip) != -1: #如果相交，则交点为ip，且在队列q中有交点ip
        return False  #返回false，不做任何处理
    if ip.x>p.x or (ip.x==p.x and ip.y >= p.y): #如果队列中没有ip，那么开始对比新交点与当前 event点p的x大小。当ip的x大于p的x时，或者两者x相等，但是ip的y大于等于p的y的时候。
        e0 = Event() #新建一个event
        e0.p = ip
        e0.edges = [s1, s2]
        q.add(e0) #将事件添加到event队列中
    return True

def intersectx(s1, s2):
    """
    Tests intersection of 2 input segments. If intersection is possible,
    the actual intersection point will be calculated and returned.
    检测两条线段是否相交。如果相交，就会计算并返回交点。
    """
    if not test_intersect(s1, s2):
        return None
    p = getIntersectionPoint(s1, s2)   # an intersection
    return p

def intersections(psegs):
    """
    Implementation of the Bentley-Ottmann algorithm.

    Input
      psegs: a list of segments

    Output
      intpoints: a list of intersection points
    """
    eq = EventQueue(psegs)   #新建 Event Queue，将所有左端点和其对应的线段、右端点放在队列中。
    intpoints = []  #新建数组，存放交点，此处变量名称为含int，会让人误解为该数组只存放数量。所以变量名称可以定义为intersectionpoints，以避免误会
    T = AVLTree() #定义一个平衡二叉树，存放Segment Sweep Status，L，即与扫描线相交的线段，在该树中，父节点为当前线段，左分支为在当前线段下方的线段，右分支则在当前线段的上方。
    L=[]
    while not eq.is_empty():               # for all events，如果event队列不为空
        e = eq.events.pop(0)               # remove the event， 取出第一个event，并将其在event队列中除去
        p = e.p                            # get event point，获取到该event的点
        L = e.edges                        # segments with p as left end，获取到该event的线段，当event的p不是左端点时，该event的edges为空，所以要进行下面的操作，即再找出将点p作为右端点或交点的线段。
        R,C = get_edges(T, p)              # p: right (R) and interior (C)，找到在平衡二叉树中获取将点 p 作为右端点的线段 R，和将点 p 作为交点的线段C
        if len(L+R+C) > 1:                 # Intersection at p among L+R+C，如有超过两条以p为端点的线段，那么必然这两条线段在p点相交。如果有在p点相交的线段 如果有将当前event的点p作为左端点、右端点和交点的线段。如果有两条线段上有p那么p点必定是交点。
            for s in L+R+C:                # 对这些在点p相交的线段进行遍历
                if not s.contains(p):      # if p is interior 如果点p在线段s的内部， 即点p是线段的交点。思考：如果交点在端点呢？
                    s.lp = p               # change lp and 将点p作为该线段的左端点
                    s.status = INTERIOR    # status #将该线段的状态更改为 INTERIOR
            intpoints.append(p)            # 将判为交点的点p添加到交点数组中
            R,C = get_edges(T, p)          # 将线段s的左端点更换后，重新查找将p作为右端点的线段 R，和将点 p 作为交点的线段C
        for s in R+C:                      # 如果找到，下面将p是右端点的线段删除掉，p如果是右端点的话，该线段与其它线段的相交事宜已经判断完毕，可以将其删除掉了。
            T.discard(s)                   # 在 T中将其去除
        for s in L+C:                      # 如果 p 仍是线段s的左端点或交点，则将其插入到 T 中
            T.insert(s, str(s))
        if len(L+C) == 0:
            s = R[0]
            if s is not None:
                sl, sr = get_lr(T, s)
                find_new_event(sl, sr, p, eq)
        else:
            sp, spp = get_lrmost(T, L+C)
            try:
                sl = T.prev_key(sp)
            except KeyError:               # only on last key
                sl = None
            try:
                sr = T.succ_key(spp)
            except KeyError:               # only on last key
                sr = None
            find_new_event(sl, sp, p, eq)
            find_new_event(sr, spp, p, eq)
    return intpoints
